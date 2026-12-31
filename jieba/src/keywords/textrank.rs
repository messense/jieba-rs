use std::cmp::Reverse;
use std::collections::VecDeque;
use std::mem::MaybeUninit;

use ordered_float::OrderedFloat;

use super::{
    Keyword, KeywordExtract, KeywordExtractConfig, KeywordExtractConfigBuilder, Ranked, SmallEntry, SmallWordTable,
    collect_top_keywords,
};
use crate::FxHashMap as HashMap;
use crate::scratch::{assume_init_slice, assume_init_slice_mut};
use crate::{Jieba, TagHint};

/// TextRank keyword extractor (requires the `textrank` feature).
#[derive(Debug)]
pub struct TextRank {
    span: usize,
    config: KeywordExtractConfig,
}

impl TextRank {
    /// Create a `TextRank` extractor with co-occurrence window `span` and `config`.
    ///
    /// ```
    /// use jieba_rs::{KeywordExtractConfig, TextRank};
    /// TextRank::new(5, KeywordExtractConfig::default());
    /// ```
    pub fn new(span: usize, config: KeywordExtractConfig) -> Self {
        TextRank { span, config }
    }
}

impl Default for TextRank {
    /// Creates `TextRank` with a 5-token window and default configuration.
    fn default() -> Self {
        TextRank::new(5, KeywordExtractConfigBuilder::default().build())
    }
}

const EMPTY_SLOT: u8 = u8::MAX;
const REJECTED_ID: u8 = 0xFE;
const DAMPING: f64 = 0.85;
const ONE_MINUS_D: f64 = 1.0 - DAMPING;

/// The co-occurrence graph, in compressed sparse row form.
struct StateDiagram {
    damping_factor: f64,
    offsets: Vec<usize>,
    dst: Vec<usize>,
    share: Vec<f64>,
}

impl StateDiagram {
    fn new<I: Iterator<Item = (usize, usize, f64)>>(size: usize, edges: impl Fn() -> I) -> Self {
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
            damping_factor: DAMPING,
            offsets,
            dst,
            share,
        }
    }

    fn rank(&self) -> Vec<f64> {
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

#[inline(always)]
fn collect_ranked(jieba: &Jieba, ranking: &[f64], unique: &[(&str, TagHint)], top_k: usize) -> Vec<Keyword> {
    collect_top_keywords(
        jieba,
        top_k,
        ranking
            .iter()
            .enumerate()
            .map(|(k, &v)| Ranked(Reverse(OrderedFloat(v * 1e10)), k as u32, k as u32)),
        |k| unique[k],
    )
}

struct Spilled<'a> {
    word2id: HashMap<&'a str, Option<usize>>,
    unique: Vec<(&'a str, TagHint)>,
    span: usize,
    window: VecDeque<Option<usize>>,
    cooccurrence: HashMap<(usize, usize), usize>,
}

impl<'a> Spilled<'a> {
    #[cold]
    #[inline(never)]
    fn from_small(
        seen: &[SmallEntry<'a, u8>],
        uniq: &[(&'a str, TagHint)],
        cands_s: &[u8],
        slen: usize,
        span: usize,
    ) -> Box<Self> {
        const MAX_INITIAL_WORDS: usize = 1 << 10;
        let tokens_guess = (slen / 4).max(cands_s.len() + 1);
        let words_guess = (tokens_guess / 2).clamp(seen.len() + 1, MAX_INITIAL_WORDS);
        let mut word2id = HashMap::with_capacity_and_hasher(words_guess, rustc_hash::FxBuildHasher);
        for &(w, v) in seen {
            word2id.insert(w, (v != REJECTED_ID).then_some(v as usize));
        }
        let mut unique = Vec::with_capacity(words_guess);
        unique.extend_from_slice(uniq);
        let mut spilled = Box::new(Spilled {
            word2id,
            unique,
            span,
            window: VecDeque::new(),
            cooccurrence: HashMap::default(),
        });
        for &b in cands_s {
            spilled.push_candidate((b < REJECTED_ID).then_some(b as usize));
        }
        spilled
    }

    fn push_candidate(&mut self, id: Option<usize>) {
        // Filtered tokens still occupy a position in the co-occurrence window.
        self.window.push_back(id);
        if self.window.len() >= self.span {
            self.count_front();
        }
    }

    fn count_front(&mut self) {
        // Count outgoing edges in the original source order. The hash table's
        // insertion order affects the order of floating-point additions in rank().
        if let Some(Some(u)) = self.window.pop_front() {
            for &v in self.window.iter().flatten() {
                *self.cooccurrence.entry((u, v)).or_insert(0) += 1;
            }
        }
    }

    fn push(&mut self, is_kw: bool, w: &'a str, hint: TagHint, allowed: impl FnOnce() -> bool) {
        let id = is_kw.then(|| {
            *self.word2id.entry(w).or_insert_with(|| {
                allowed().then(|| {
                    self.unique.push((w, hint));
                    self.unique.len() - 1
                })
            })
        });
        self.push_candidate(id.flatten());
    }
}

impl KeywordExtract for TextRank {
    /// Extract the `top_k` keywords from `sentence` using TextRank, optionally filtered by `allowed_pos`.
    ///
    /// ```
    /// # #[cfg(feature = "default-dict")] {
    /// use jieba_rs::{Jieba, KeywordExtract, TextRank};
    /// let jieba = Jieba::new();
    /// let top_k = TextRank::default().extract_keywords(
    ///     &jieba,
    ///     "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。2013年，实现营业收入0万元，实现净利润-139.13万元。",
    ///     6, vec!["ns".into(), "n".into(), "vn".into(), "v".into()],
    /// );
    /// assert_eq!(top_k.iter().map(|x| &x.keyword).collect::<Vec<_>>(), vec!["吉林", "欧亚", "置业", "实现", "收入", "子公司"]);
    /// # }
    /// ```
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword> {
        if top_k == 0 {
            return Vec::new();
        }
        let allowed = |word: &str, hint: TagHint| {
            allowed_pos.is_empty() || {
                let tag = jieba.resolve_tag(word, hint, false);
                allowed_pos.iter().any(|p| p == tag)
            }
        };

        const MAX_W: usize = 32;
        const MAX_TOK: usize = 256;
        let mut seen: SmallWordTable<'_, u8, MAX_W, 64> = SmallWordTable::new();
        let mut unique = [const { MaybeUninit::<(&str, TagHint)>::uninit() }; MAX_W];
        let mut cands = [MaybeUninit::<u8>::uninit(); MAX_TOK];
        let mut uniq_len = 0usize;
        let mut cands_len = 0usize;
        let mut spilled: Option<Box<Spilled<'_>>> = None;

        jieba.cut_each(sentence, self.config.use_hmm(), |t, hint, _| {
            let is_kw = self.config.is_keyword_with_len(t.word, t.end - t.start);
            if let Some(sp) = &mut spilled {
                return sp.push(is_kw, t.word, hint, || allowed(t.word, hint));
            }
            let id_byte = if cands_len == MAX_TOK {
                None
            } else if !is_kw {
                Some(EMPTY_SLOT)
            } else {
                seen.get_or_insert(t.word, || {
                    if allowed(t.word, hint) {
                        unique[uniq_len].write((t.word, hint));
                        uniq_len += 1;
                        (uniq_len - 1) as u8
                    } else {
                        REJECTED_ID
                    }
                })
                .ok()
                .map(|e| e.1)
            };
            if let Some(b) = id_byte {
                cands[cands_len].write(b);
                cands_len += 1;
            } else {
                // SAFETY: `unique[..uniq_len]` and `cands[..cands_len]` are initialized.
                let su = unsafe { assume_init_slice(&unique[..uniq_len]) };
                let sc = unsafe { assume_init_slice(&cands[..cands_len]) };
                spilled
                    .insert(Spilled::from_small(seen.as_slice(), su, sc, sentence.len(), self.span))
                    .push(is_kw, t.word, hint, || allowed(t.word, hint));
            }
        });

        if let Some(mut sp) = spilled {
            while !sp.window.is_empty() {
                sp.count_front();
            }
            return self.finish_large(jieba, top_k, &sp.unique, &sp.cooccurrence);
        }
        if uniq_len == 0 {
            return Vec::new();
        }
        // SAFETY: `unique[..uniq_len]` and `cands[..cands_len]` are initialized.
        let su = unsafe { assume_init_slice(&unique[..uniq_len]) };
        let sc = unsafe { assume_init_slice(&cands[..cands_len]) };
        self.rank_small(jieba, top_k, su, sc)
    }
}

impl TextRank {
    /// Stack-allocated fast path for small graphs (`n <= 32` unique keywords, `<= 256` tokens).
    ///
    /// Builds a symmetric `n × n` adjacency count matrix plus per-row `u32` neighbour bitmasks
    /// on the stack, compacts non-zero edges into a CSR representation with pre-scaled
    /// `DAMPING / outflow[dst]` weights, and runs 20 Gauss-Seidel iterations with 2× unrolling.
    #[inline(always)]
    fn rank_small(&self, jieba: &Jieba, top_k: usize, s_uniq: &[(&str, TagHint)], s_cands: &[u8]) -> Vec<Keyword> {
        const MAX_W: usize = 32;
        let n = s_uniq.len();
        let mut adj_u = [MaybeUninit::<u16>::uninit(); MAX_W * MAX_W];
        adj_u[..n * n].fill(MaybeUninit::new(0));
        // SAFETY: `adj_u[..n * n]` was initialized to 0 above.
        let adj = unsafe { assume_init_slice_mut(&mut adj_u[..n * n]) };
        let mut row_mask = [0u32; MAX_W];
        let mut outflow = [0u32; MAX_W];

        for i in 0..s_cands.len() {
            // SAFETY: `i < s_cands.len()`.
            let u = unsafe { *s_cands.get_unchecked(i) };
            if u >= REJECTED_ID {
                continue;
            }
            let u = u as usize;
            let end = i.saturating_add(self.span).min(s_cands.len());
            let u_row = u * n;
            let mut u_mask = 0u32;
            let mut u_out = 0u32;
            for j in i + 1..end {
                // SAFETY: `j < end <= s_cands.len()`, and any valid `u, v < n <= MAX_W`.
                unsafe {
                    let v = *s_cands.get_unchecked(j);
                    if v < REJECTED_ID {
                        let v = v as usize;
                        *adj.get_unchecked_mut(u_row + v) += 1;
                        *adj.get_unchecked_mut(v * n + u) += 1;
                        u_mask |= 1u32 << v;
                        *row_mask.get_unchecked_mut(v) |= 1u32 << u;
                        u_out += 1;
                        *outflow.get_unchecked_mut(v) += 1;
                    }
                }
            }
            // SAFETY: `u < n <= MAX_W`.
            unsafe {
                *row_mask.get_unchecked_mut(u) |= u_mask;
                *outflow.get_unchecked_mut(u) += u_out;
            }
        }

        let mut scale = [0.0f64; MAX_W];
        for j in 0..n {
            if outflow[j] > 0 {
                scale[j] = DAMPING / outflow[j] as f64;
            }
        }

        // Compact non-zero adjacency entries into CSR using the per-row bitmasks.
        let mut dst = [MaybeUninit::<u8>::uninit(); MAX_W * MAX_W];
        let mut share = [MaybeUninit::<f64>::uninit(); MAX_W * MAX_W];
        let mut offsets = [0u16; MAX_W + 1];
        let mut m = 0usize;
        for i in 0..n {
            offsets[i] = m as u16;
            let mut bits = row_mask[i];
            while bits != 0 {
                let j = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // SAFETY: at most `n * n <= MAX_W * MAX_W` bits are set across `row_mask[..n]`.
                unsafe {
                    dst.get_unchecked_mut(m).write(j as u8);
                    share
                        .get_unchecked_mut(m)
                        .write(*adj.get_unchecked(i * n + j) as f64 * scale[j]);
                }
                m += 1;
            }
        }
        offsets[n] = m as u16;

        let mut ranking = [1.0 / n as f64; MAX_W];
        // SAFETY: `dst[..m]` and `share[..m]` were initialized above, and every `dst[k] < n <= MAX_W`.
        unsafe {
            let dst_s = assume_init_slice(&dst[..m]);
            let share_s = assume_init_slice(&share[..m]);
            for _ in 0..20 {
                for i in 0..n {
                    let mut k = *offsets.get_unchecked(i) as usize;
                    let end = *offsets.get_unchecked(i + 1) as usize;
                    let mut s0 = ONE_MINUS_D;
                    let mut s1 = 0.0;
                    while k + 2 <= end {
                        let d0 = *dst_s.get_unchecked(k) as usize;
                        let d1 = *dst_s.get_unchecked(k + 1) as usize;
                        s0 += *share_s.get_unchecked(k) * *ranking.get_unchecked(d0);
                        s1 += *share_s.get_unchecked(k + 1) * *ranking.get_unchecked(d1);
                        k += 2;
                    }
                    if k < end {
                        let d0 = *dst_s.get_unchecked(k) as usize;
                        s0 += *share_s.get_unchecked(k) * *ranking.get_unchecked(d0);
                    }
                    *ranking.get_unchecked_mut(i) = s0 + s1;
                }
            }
        }
        collect_ranked(jieba, &ranking[..n], s_uniq, top_k)
    }

    #[cold]
    #[inline(never)]
    fn finish_large(
        &self,
        jieba: &Jieba,
        top_k: usize,
        unique: &[(&str, TagHint)],
        cooccurrence: &HashMap<(usize, usize), usize>,
    ) -> Vec<Keyword> {
        if unique.is_empty() {
            return Vec::new();
        }
        let edges = || cooccurrence.iter().map(|(&(u, v), &c)| (u, v, c as f64));
        let ranking = StateDiagram::new(unique.len(), edges).rank();
        collect_ranked(jieba, &ranking, unique, top_k)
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
        let mut unique_words: Vec<(&str, TagHint)> = Vec::new();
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
        let mut counts = HashMap::default();
        for (i, &id) in candidate_ids.iter().enumerate() {
            let Some(u) = id else { continue };
            for &v in candidate_ids.iter().take(i + extractor.span).skip(i + 1).flatten() {
                *counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        let large = extractor.finish_large(&jieba, 20, &unique_words, &counts);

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

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_does_not_leak_stale_tag() {
        let baseline = Jieba::new();
        let mut mutated = Jieba::new();
        mutated.add_word("张尧", Some(100), Some("FAKE"));
        mutated.add_word("张尧", Some(0), None);
        let cfg = KeywordExtractConfig::builder().use_hmm(true).build();
        let textrank = TextRank::new(5, cfg);
        let sentence = "今天张尧和经理讨论北京烤鸭";

        let base_nr = textrank.extract_keywords(&baseline, sentence, 10, vec!["nr".into()]);
        let mut_nr = textrank.extract_keywords(&mutated, sentence, 10, vec!["nr".into()]);
        let mut_fake = textrank.extract_keywords(&mutated, sentence, 10, vec!["FAKE".into()]);
        assert_eq!(mut_nr, base_nr);
        assert_eq!(mut_nr.len(), 1);
        assert_eq!(mut_nr[0].keyword, "张尧");
        assert_eq!(mut_nr[0].tag, "nr");
        assert!(mut_fake.is_empty());
    }
}
