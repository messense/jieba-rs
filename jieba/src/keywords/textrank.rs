use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ordered_float::OrderedFloat;

use super::{Keyword, KeywordExtract, KeywordExtractConfig, KeywordExtractConfigBuilder, hash_str, insert_top_small};
use crate::FxHashMap as HashMap;
use crate::Jieba;

type Weight = f64;

/// Initial capacity of the per-call tables keyed by distinct word.
const MAX_INITIAL_WORDS: usize = 1 << 10;

/// The co-occurrence graph, in compressed sparse row form.
struct StateDiagram {
    damping_factor: Weight,
    offsets: Vec<usize>,
    dst: Vec<usize>,
    share: Vec<Weight>,
}

impl StateDiagram {
    fn new<I: Iterator<Item = (usize, usize, Weight)>>(size: usize, edges: impl Fn() -> I) -> Self {
        let mut offsets = vec![0usize; size + 1];
        let mut outflow = vec![0.0; size];
        for (u, v, w) in edges() {
            offsets[u + 1] += 1;
            offsets[v + 1] += 1;
            outflow[u] += w;
            outflow[v] += w;
        }
        for i in 0..size {
            offsets[i + 1] += offsets[i];
        }
        let m = offsets[size];
        let mut dst = vec![0usize; m];
        let mut share = vec![0.0; m];
        let mut next = offsets[..size].to_vec();
        for (u, v, w) in edges() {
            dst[next[u]] = v;
            share[next[u]] = w;
            next[u] += 1;
            dst[next[v]] = u;
            share[next[v]] = w;
            next[v] += 1;
        }
        for (share, &d) in share.iter_mut().zip(&dst) {
            *share /= outflow[d];
        }

        StateDiagram {
            damping_factor: 0.85,
            offsets,
            dst,
            share,
        }
    }

    fn rank(&self) -> Vec<Weight> {
        let n = self.offsets.len() - 1;
        let default_weight = 1.0 / (n as f64);

        let mut ranking_vector = vec![default_weight; n];

        for _ in 0..20 {
            for i in 0..n {
                let range = self.offsets[i]..self.offsets[i + 1];
                let s: f64 = self.dst[range.clone()]
                    .iter()
                    .zip(&self.share[range])
                    .map(|(&d, &share)| share * ranking_vector[d])
                    .sum();

                ranking_vector[i] = (1.0 - self.damping_factor) + self.damping_factor * s;
            }
        }

        ranking_vector
    }
}

/// Text rank keywords' extraction.
///
/// Requires `textrank` feature to be enabled.
#[derive(Debug)]
pub struct TextRank {
    span: usize,
    config: KeywordExtractConfig,
}

impl TextRank {
    /// Creates an TextRank.
    ///
    /// # Examples
    ///
    /// New instance with custom stop words. Also uses hmm for unknown words
    /// during segmentation.
    ///
    /// ```
    /// use std::collections::BTreeSet;
    /// use jieba_rs::{TextRank, KeywordExtractConfig};
    ///
    /// let stop_words : BTreeSet<String> =
    ///     BTreeSet::from(["a", "the", "of"].map(|s| s.to_string()));
    ///
    /// TextRank::new(5, KeywordExtractConfig::default());
    /// ```
    pub fn new(span: usize, config: KeywordExtractConfig) -> Self {
        TextRank { span, config }
    }
}

impl Default for TextRank {
    /// Creates TextRank with 5 Unicode Scalar Value spans
    fn default() -> Self {
        TextRank::new(5, KeywordExtractConfigBuilder::default().build())
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct HeapNode {
    rank: OrderedFloat<f64>,
    word_id: usize,
}

impl Ord for HeapNode {
    fn cmp(&self, other: &HeapNode) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| self.word_id.cmp(&other.word_id))
    }
}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &HeapNode) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const EMPTY_SLOT: u8 = u8::MAX;
const REJECTED_ID: u8 = 0xFE;

struct Spilled<'a> {
    word2id: HashMap<&'a str, Option<usize>>,
    unique_words: Vec<(&'a str, i32)>,
    candidate_ids: Vec<Option<usize>>,
}

/// # Safety
///
/// The prefixes `small_seen_uninit[..small_seen_len]`, `small_unique_uninit[..small_unique_len]`,
/// and `small_cands_uninit[..small_cands_len]` must be fully initialized.
#[cold]
#[inline(never)]
unsafe fn spill_textrank<'a>(
    small_seen_uninit: &[std::mem::MaybeUninit<(&'a str, u64, u8)>],
    small_seen_len: usize,
    small_unique_uninit: &[std::mem::MaybeUninit<(&'a str, i32)>],
    small_unique_len: usize,
    small_cands_uninit: &[std::mem::MaybeUninit<u8>],
    small_cands_len: usize,
    sentence_len: usize,
) -> Spilled<'a> {
    debug_assert!(
        small_seen_len <= small_seen_uninit.len()
            && small_unique_len <= small_unique_uninit.len()
            && small_cands_len <= small_cands_uninit.len()
    );
    // SAFETY: caller guarantees the prefix `0..*_len` of each slice is initialized.
    let small_seen =
        unsafe { std::slice::from_raw_parts(small_seen_uninit.as_ptr() as *const (&'a str, u64, u8), small_seen_len) };
    let small_unique =
        unsafe { std::slice::from_raw_parts(small_unique_uninit.as_ptr() as *const (&'a str, i32), small_unique_len) };
    let small_cands = unsafe { std::slice::from_raw_parts(small_cands_uninit.as_ptr() as *const u8, small_cands_len) };

    let tokens_guess = (sentence_len / 4).max(small_cands.len() + 1);
    let words_guess = (tokens_guess / 2).clamp(small_seen.len() + 1, MAX_INITIAL_WORDS);
    let mut word2id: HashMap<&str, Option<usize>> =
        HashMap::with_capacity_and_hasher(words_guess, rustc_hash::FxBuildHasher);
    for &(sw, _, sid) in small_seen {
        word2id.insert(sw, if sid == REJECTED_ID { None } else { Some(sid as usize) });
    }
    let mut unique_words = Vec::with_capacity(words_guess);
    unique_words.extend_from_slice(small_unique);
    let mut candidate_ids = Vec::with_capacity(tokens_guess);
    for &cb in small_cands {
        candidate_ids.push(if cb >= REJECTED_ID { None } else { Some(cb as usize) });
    }
    Spilled {
        word2id,
        unique_words,
        candidate_ids,
    }
}

fn collect_top_k_heap(jieba: &Jieba, ranking: &[f64], unique_words: &[(&str, i32)], top_k: usize) -> Vec<Keyword> {
    let mut heap = BinaryHeap::with_capacity(top_k.min(ranking.len()));
    for (k, &v) in ranking.iter().enumerate() {
        let node = HeapNode {
            rank: OrderedFloat(v * 1e10),
            word_id: k,
        };
        if heap.len() < top_k {
            heap.push(node);
        } else if let Some(mut worst) = heap.peek_mut()
            && node < *worst
        {
            *worst = node;
        }
    }
    let mut res = Vec::with_capacity(heap.len());
    while let Some(w) = heap.pop() {
        let (word, hint) = unique_words[w.word_id];
        res.push(Keyword {
            keyword: word.to_string(),
            weight: w.rank.into_inner(),
            tag: String::from(jieba.resolve_tag(word, hint, false)),
        });
    }
    res.reverse();
    res
}

impl KeywordExtract for TextRank {
    /// Uses TextRank algorithm to extract the `top_k` keywords from `sentence`.
    ///
    /// If `allowed_pos` is not empty, then only terms matching those parts if
    /// speech are considered.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::{Jieba, KeywordExtract, TextRank};
    ///
    /// let jieba = Jieba::new();
    /// let keyword_extractor = TextRank::default();
    /// let mut top_k = keyword_extractor.extract_keywords(
    ///     &jieba,
    ///     "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。2013年，实现营业收入0万元，实现净利润-139.13万元。",
    ///     6,
    ///     vec![String::from("ns"), String::from("n"), String::from("vn"), String::from("v")],
    /// );
    /// assert_eq!(
    ///     top_k.iter().map(|x| &x.keyword).collect::<Vec<&String>>(),
    ///     vec!["吉林", "欧亚", "置业", "实现", "收入", "子公司"],
    /// );
    ///
    /// top_k = keyword_extractor.extract_keywords(
    ///     &jieba,
    ///     "It is nice weather in New York City. and今天纽约的天气真好啊，and京华大酒店的张尧经理吃了一只北京烤鸭。and后天纽约的天气不好，and昨天纽约的天气也不好，and北京烤鸭真好吃",
    ///     3,
    ///     vec![],
    /// );
    /// assert_eq!(
    ///     top_k.iter().map(|x| &x.keyword).collect::<Vec<&String>>(),
    ///     vec!["纽约", "天气", "不好"],
    /// );
    /// ```
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword> {
        if top_k == 0 {
            return Vec::new();
        }

        let has_pos_filter = !allowed_pos.is_empty();
        let allowed = |word: &str, hint: i32| {
            !has_pos_filter || {
                let tag = jieba.resolve_tag(word, hint, false);
                allowed_pos.iter().any(|p| p == tag)
            }
        };

        // Zero-allocation stack path for small inputs (<= 32 distinct words, <= 256 tokens).
        const SMALL_MAX_WORDS: usize = 32;
        const SMALL_SLOTS: usize = 64;
        const SMALL_MASK: usize = SMALL_SLOTS - 1;
        const SMALL_MAX_TOKENS: usize = 256;

        use std::mem::MaybeUninit;
        let mut small_slots = [EMPTY_SLOT; SMALL_SLOTS];
        let mut small_seen_uninit: [MaybeUninit<(&str, u64, u8)>; SMALL_MAX_WORDS] =
            [const { MaybeUninit::uninit() }; SMALL_MAX_WORDS];
        let mut small_seen_len = 0usize;

        let mut small_unique_uninit: [MaybeUninit<(&str, i32)>; SMALL_MAX_WORDS] =
            [const { MaybeUninit::uninit() }; SMALL_MAX_WORDS];
        let mut small_unique_len = 0usize;

        let mut small_cands_uninit = [MaybeUninit::<u8>::uninit(); SMALL_MAX_TOKENS];
        let mut small_cands_len = 0usize;

        let mut spilled: Option<Spilled<'_>> = None;

        jieba.cut_each(sentence, self.config.use_hmm(), |t, hint, _| {
            if let Some(ref mut sp) = spilled {
                let id = if self.config.is_keyword_with_len(t.word, t.end - t.start) {
                    let next_id = sp.unique_words.len();
                    *sp.word2id.entry(t.word).or_insert_with(|| {
                        allowed(t.word, hint).then(|| {
                            sp.unique_words.push((t.word, hint));
                            next_id
                        })
                    })
                } else {
                    None
                };
                sp.candidate_ids.push(id);
                return;
            }

            let id_byte = if self.config.is_keyword_with_len(t.word, t.end - t.start) {
                let w = t.word;
                let h = hash_str(w);
                let mut slot = (h as usize) & SMALL_MASK;
                let mut found_id = None;
                loop {
                    let si = small_slots[slot];
                    if si == EMPTY_SLOT {
                        break;
                    }
                    // SAFETY: `small_slots` only stores indices `< small_seen_len` already written.
                    let e = unsafe { small_seen_uninit[si as usize].assume_init_read() };
                    if e.1 == h && e.0 == w {
                        found_id = Some(e.2);
                        break;
                    }
                    slot = (slot + 1) & SMALL_MASK;
                }
                if let Some(id) = found_id {
                    id
                } else if small_seen_len < SMALL_MAX_WORDS && small_cands_len < SMALL_MAX_TOKENS {
                    let assigned = if allowed(w, hint) {
                        let uid = small_unique_len as u8;
                        small_unique_uninit[small_unique_len].write((w, hint));
                        small_unique_len += 1;
                        uid
                    } else {
                        REJECTED_ID
                    };
                    small_slots[slot] = small_seen_len as u8;
                    small_seen_uninit[small_seen_len].write((w, h, assigned));
                    small_seen_len += 1;
                    assigned
                } else {
                    // SAFETY: prefixes `0..small_*_len` are fully initialized.
                    let mut sp = unsafe {
                        spill_textrank(
                            &small_seen_uninit,
                            small_seen_len,
                            &small_unique_uninit,
                            small_unique_len,
                            &small_cands_uninit,
                            small_cands_len,
                            sentence.len(),
                        )
                    };
                    let next_id = sp.unique_words.len();
                    let cur_id = allowed(w, hint).then(|| {
                        sp.unique_words.push((w, hint));
                        next_id
                    });
                    sp.word2id.insert(w, cur_id);
                    sp.candidate_ids.push(cur_id);
                    spilled = Some(sp);
                    return;
                }
            } else {
                EMPTY_SLOT
            };

            if small_cands_len < SMALL_MAX_TOKENS {
                small_cands_uninit[small_cands_len].write(id_byte);
                small_cands_len += 1;
            } else {
                // SAFETY: prefixes `0..small_*_len` are fully initialized.
                let mut sp = unsafe {
                    spill_textrank(
                        &small_seen_uninit,
                        small_seen_len,
                        &small_unique_uninit,
                        small_unique_len,
                        &small_cands_uninit,
                        small_cands_len,
                        sentence.len(),
                    )
                };
                sp.candidate_ids.push(if id_byte >= REJECTED_ID {
                    None
                } else {
                    Some(id_byte as usize)
                });
                spilled = Some(sp);
            }
        });

        if let Some(sp) = spilled {
            return self.finish_large(jieba, top_k, &sp.unique_words, &sp.candidate_ids);
        }

        let n = small_unique_len;
        if n == 0 {
            return Vec::new();
        }

        // SAFETY: `small_unique_uninit[..n]` and `small_cands_uninit[..small_cands_len]` are initialized.
        let small_unique = unsafe { std::slice::from_raw_parts(small_unique_uninit.as_ptr() as *const (&str, i32), n) };
        let small_cands =
            unsafe { std::slice::from_raw_parts(small_cands_uninit.as_ptr() as *const u8, small_cands_len) };

        // Stack-allocated CSR Gauss-Seidel PageRank for `n <= 32` (zero heap/TLS overhead).
        let mut ranking = [0.0f64; SMALL_MAX_WORDS];
        let default_w = 1.0 / (n as f64);
        ranking[..n].fill(default_w);

        // Even if all `SMALL_MAX_TOKENS` tokens are identical with `span == usize::MAX`,
        // each pair increments `adj[u * n + u]` twice: at most `N * (N - 1)` <= `u16::MAX`.
        const {
            assert!(SMALL_MAX_TOKENS * (SMALL_MAX_TOKENS - 1) <= u16::MAX as usize);
        }
        let mut adj_uninit = [MaybeUninit::<u16>::uninit(); SMALL_MAX_WORDS * SMALL_MAX_WORDS];
        adj_uninit[..n * n].fill(MaybeUninit::new(0));
        // SAFETY: `adj_uninit[..n * n]` was initialized to 0 above.
        let adj = unsafe { std::slice::from_raw_parts_mut(adj_uninit.as_mut_ptr() as *mut u16, n * n) };
        let mut row_mask = [0u32; SMALL_MAX_WORDS];
        let mut outflow = [0u32; SMALL_MAX_WORDS];

        let span = self.span;
        for i in 0..small_cands_len {
            let u = unsafe { *small_cands.get_unchecked(i) };
            if u >= REJECTED_ID {
                continue;
            }
            let u = u as usize;
            let end = i.saturating_add(span).min(small_cands_len);
            for j in (i + 1)..end {
                let v = unsafe { *small_cands.get_unchecked(j) };
                if v >= REJECTED_ID {
                    continue;
                }
                let v = v as usize;
                unsafe {
                    *adj.get_unchecked_mut(u * n + v) += 1;
                    *adj.get_unchecked_mut(v * n + u) += 1;
                }
                row_mask[u] |= 1u32 << v;
                row_mask[v] |= 1u32 << u;
                outflow[u] += 1;
                outflow[v] += 1;
            }
        }

        const D: f64 = 0.85;
        const ONE_MINUS_D: f64 = 1.0 - D;
        // Pre-fold `D` into per-node scale so the Gauss-Seidel inner loop saves a
        // serial FMA on `ranking[i]`'s critical path (mathematically equivalent to
        // `ONE_MINUS_D + D * sum((w / outflow[j]) * ranking[j])` up to ~1e-15 f64 rounding).
        let mut scale = [0.0f64; SMALL_MAX_WORDS];
        for j in 0..n {
            if outflow[j] > 0 {
                scale[j] = D / (outflow[j] as f64);
            }
        }

        let mut dst_uninit = [MaybeUninit::<u8>::uninit(); SMALL_MAX_WORDS * SMALL_MAX_WORDS];
        let mut share_uninit = [MaybeUninit::<f64>::uninit(); SMALL_MAX_WORDS * SMALL_MAX_WORDS];
        let mut offsets = [0u16; SMALL_MAX_WORDS + 1];
        let mut m = 0usize;
        for i in 0..n {
            offsets[i] = m as u16;
            let row = i * n;
            let mut bits = row_mask[i];
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let w = unsafe { *adj.get_unchecked(row + j) };
                unsafe {
                    dst_uninit.get_unchecked_mut(m).write(j as u8);
                    share_uninit.get_unchecked_mut(m).write((w as f64) * scale[j]);
                }
                m += 1;
            }
        }
        offsets[n] = m as u16;
        // SAFETY: `dst_uninit[..m]` and `share_uninit[..m]` were fully initialized above.
        let dst = unsafe { std::slice::from_raw_parts(dst_uninit.as_ptr() as *const u8, m) };
        let share = unsafe { std::slice::from_raw_parts(share_uninit.as_ptr() as *const f64, m) };

        for _ in 0..20 {
            for i in 0..n {
                let mut k = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                let mut s0 = ONE_MINUS_D;
                let mut s1 = 0.0f64;
                while k + 2 <= end {
                    let d0 = unsafe { *dst.get_unchecked(k) } as usize;
                    let d1 = unsafe { *dst.get_unchecked(k + 1) } as usize;
                    s0 += unsafe { *share.get_unchecked(k) * *ranking.get_unchecked(d0) };
                    s1 += unsafe { *share.get_unchecked(k + 1) * *ranking.get_unchecked(d1) };
                    k += 2;
                }
                if k < end {
                    let d0 = unsafe { *dst.get_unchecked(k) } as usize;
                    s0 += unsafe { *share.get_unchecked(k) * *ranking.get_unchecked(d0) };
                }
                ranking[i] = s0 + s1;
            }
        }

        const SMALL_TOP: usize = 16;
        if top_k <= SMALL_TOP {
            let mut top_buf = [HeapNode {
                rank: OrderedFloat(0.0),
                word_id: 0,
            }; SMALL_TOP];
            let mut top_len = 0usize;
            for (k, &v) in ranking[..n].iter().enumerate() {
                insert_top_small(
                    &mut top_buf,
                    &mut top_len,
                    top_k,
                    HeapNode {
                        rank: OrderedFloat(v * 1e10),
                        word_id: k,
                    },
                );
            }
            let mut res = Vec::with_capacity(top_len);
            for w in &top_buf[..top_len] {
                let (word, hint) = small_unique[w.word_id];
                res.push(Keyword {
                    keyword: word.to_string(),
                    weight: w.rank.into_inner(),
                    tag: String::from(jieba.resolve_tag(word, hint, false)),
                });
            }
            return res;
        }

        collect_top_k_heap(jieba, &ranking[..n], &small_unique[..n], top_k)
    }
}

impl TextRank {
    #[cold]
    #[inline(never)]
    fn finish_large(
        &self,
        jieba: &Jieba,
        top_k: usize,
        unique_words: &[(&str, i32)],
        candidate_ids: &[Option<usize>],
    ) -> Vec<Keyword> {
        let mut cooccurence: HashMap<(usize, usize), usize> = HashMap::default();
        for (i, &u) in candidate_ids.iter().enumerate() {
            let Some(u) = u else { continue };

            for &v in candidate_ids.iter().take(i.saturating_add(self.span)).skip(i + 1) {
                let Some(v) = v else { continue };
                let entry = cooccurence.entry((u, v)).or_insert(0);
                *entry += 1;
            }
        }

        let edges = || cooccurence.iter().map(|(&(u, v), &c)| (u, v, c as f64));
        let ranking_vector = StateDiagram::new(unique_words.len(), edges).rank();
        collect_top_k_heap(jieba, &ranking_vector, unique_words, top_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_init_state_diagram() {
        let diagram = StateDiagram::new(10, std::iter::empty);
        assert_eq!(diagram.offsets.len(), 11);
        assert!(diagram.dst.is_empty());
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_extract_keywords_filters_invalid_candidates() {
        let jieba = Jieba::new();
        let config = KeywordExtractConfig::builder()
            .min_keyword_length(2)
            .add_stop_word("股票")
            .build();
        let extractor = TextRank::new(5, config);

        let keywords = extractor.extract_keywords(&jieba, "今天股票跌很厉害，股票又跌", 100, vec![]);

        assert!(!keywords.is_empty());
        assert!(keywords.iter().all(|keyword| keyword.keyword.chars().count() >= 2));
        assert!(keywords.iter().all(|keyword| keyword.keyword != "股票"));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_extract_keywords_top_k_zero() {
        let jieba = Jieba::new();
        let extractor = TextRank::default();
        let sentence = "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。";
        let keywords = |top_k, pos: &[&str]| {
            let allowed_pos = pos.iter().map(|p| p.to_string()).collect();
            extractor.extract_keywords(&jieba, sentence, top_k, allowed_pos)
        };

        assert!(!keywords(1, &[]).is_empty());
        assert!(!keywords(1, &["n", "ns"]).is_empty());

        assert!(keywords(0, &[]).is_empty());
        assert!(keywords(0, &["n", "ns"]).is_empty());
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_extract_keywords_tags_match_tag() {
        let jieba = Jieba::new();
        let extractor = TextRank::default();
        let sentence =
            "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。iPhone15 卖了 3000 台，张尧很高兴。";
        let tags: std::collections::HashMap<&str, &str> =
            jieba.tag(sentence, true).into_iter().map(|t| (t.word, t.tag)).collect();

        for pos in [vec![], vec!["n".to_string(), "ns".to_string(), "nr".to_string()]] {
            let keywords = extractor.extract_keywords(&jieba, sentence, 100, pos.clone());
            assert!(!keywords.is_empty());
            for keyword in &keywords {
                let tag = tags[keyword.keyword.as_str()];
                assert_eq!(keyword.tag, tag, "tag of {}", keyword.keyword);
                assert!(pos.is_empty() || pos.iter().any(|p| p == tag));
            }
        }
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_extract_keywords_large_spilled_graph() {
        let jieba = Jieba::new();
        let extractor = TextRank::default();
        // >32 distinct keywords -> exercises word-count spill into `finish_large`.
        let weicheng = include_str!("../../../examples/weicheng/src/weicheng.txt");
        let excerpt: String = weicheng.lines().take(25).collect::<Vec<_>>().join("\n");

        let top5 = extractor.extract_keywords(&jieba, &excerpt, 5, vec![]);
        assert_eq!(top5.len(), 5);
        assert!(top5.windows(2).all(|w| w[0].weight >= w[1].weight));

        let top25 = extractor.extract_keywords(&jieba, &excerpt, 25, vec![]);
        assert_eq!(top25.len(), 25);
        assert_eq!(
            top25[..5].iter().map(|k| k.keyword.as_str()).collect::<Vec<_>>(),
            top5.iter().map(|k| k.keyword.as_str()).collect::<Vec<_>>()
        );

        let top10_pos = extractor.extract_keywords(&jieba, &excerpt, 10, vec!["n".to_string(), "nr".to_string()]);
        assert_eq!(top10_pos.len(), 10);
        assert!(top10_pos.iter().all(|k| matches!(k.tag.as_str(), "n" | "nr")));

        // Many tokens (> 256) with few unique words (<= 32) -> exercises token-count spill path.
        let repeated = "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。".repeat(45);
        let rep_kw = extractor.extract_keywords(&jieba, &repeated, 5, vec![]);
        assert!(!rep_kw.is_empty());
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_extract_keywords_span_max_no_overflow() {
        let jieba = Jieba::new();
        let extractor = TextRank::new(usize::MAX, KeywordExtractConfig::default());
        // Small stack path with `span == usize::MAX`.
        let small = extractor.extract_keywords(
            &jieba,
            "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。",
            5,
            vec![],
        );
        assert!(!small.is_empty());

        // Spilled `finish_large` path with `span == usize::MAX`.
        let repeated = "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。".repeat(45);
        let large = extractor.extract_keywords(&jieba, &repeated, 5, vec![]);
        assert!(!large.is_empty());
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_small_path_matches_finish_large_weights() {
        let jieba = Jieba::new();
        let extractor = TextRank::default();
        let sentence = "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。";
        let small = extractor.extract_keywords(&jieba, sentence, 20, vec![]);

        let mut word2id: HashMap<&str, usize> = HashMap::default();
        let mut unique_words: Vec<(&str, i32)> = Vec::new();
        let mut candidate_ids: Vec<Option<usize>> = Vec::new();
        jieba.cut_each(sentence, extractor.config.use_hmm(), |t, hint, _| {
            let id = if extractor.config.is_keyword_with_len(t.word, t.end - t.start) {
                let next_id = unique_words.len();
                Some(*word2id.entry(t.word).or_insert_with(|| {
                    unique_words.push((t.word, hint));
                    next_id
                }))
            } else {
                None
            };
            candidate_ids.push(id);
        });
        let large = extractor.finish_large(&jieba, 20, &unique_words, &candidate_ids);

        assert_eq!(small.len(), large.len());
        for (s, l) in small.iter().zip(&large) {
            assert_eq!(s.keyword, l.keyword);
            assert_eq!(s.tag, l.tag);
            assert!(
                (s.weight - l.weight).abs() <= 1e-4,
                "weight mismatch for {}: small={}, large={}",
                s.keyword,
                s.weight,
                l.weight
            );
        }
    }
}
