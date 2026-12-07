use std::cmp::Reverse;
use std::io::{self, BufRead};
use std::sync::{Arc, OnceLock};

use include_flate::flate;
use ordered_float::OrderedFloat;

use super::{
    Keyword, KeywordExtract, KeywordExtractConfig, KeywordExtractConfigBuilder, Ranked, SmallEntry, SmallWordTable,
    collect_top_keywords,
};
use crate::FxHashMap as HashMap;
use crate::Jieba;

flate!(static DEFAULT_IDF: str from "src/data/idf.txt" with zstd);

type IdfSlot = (u64, u64, f64);

/// Pack a `1..=15`-byte key into `(k0, k1)` with `len` in the top byte of `k1` (non-zero).
///
/// # Safety
/// `1 <= b.len() <= 15`.
#[inline(always)]
unsafe fn pack_idf_key(b: &[u8]) -> (u64, u64) {
    let (p, n, hi) = (b.as_ptr(), b.len(), (b.len() as u64) << 56);
    // SAFETY: caller guarantees `1 <= n <= 15`, so every unaligned read lies within `b[..n]`.
    unsafe {
        if (4..=8).contains(&n) {
            let lo = (p as *const u32).read_unaligned().to_le() as u64;
            let top = (p.add(n - 4) as *const u32).read_unaligned().to_le() as u64;
            (lo | (top << ((n - 4) * 8)), hi)
        } else if n > 8 {
            let k0 = (p as *const u64).read_unaligned().to_le();
            let tail = (p.add(n - 8) as *const u64).read_unaligned().to_le() >> ((16 - n) * 8);
            (k0, tail | hi)
        } else {
            let mut k0 = *p as u64;
            if n >= 2 {
                k0 |= (*p.add(1) as u64) << 8;
            }
            if n == 3 {
                k0 |= (*p.add(2) as u64) << 16;
            }
            (k0, hi)
        }
    }
}

#[inline(always)]
fn hash_idf_key(k0: u64, k1: u64) -> usize {
    (k0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ k1.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(27) as usize
}

struct StaticIdf {
    slots: Box<[IdfSlot]>,
    mask: usize,
    long: HashMap<&'static str, f64>,
    median_idf: f64,
}

impl std::fmt::Debug for StaticIdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticIdf").finish_non_exhaustive()
    }
}

fn median_of(mut idfs: Vec<OrderedFloat<f64>>) -> Option<f64> {
    let mid = idfs.len().checked_sub(1)? / 2;
    Some(idfs.select_nth_unstable(mid).1.into_inner())
}

impl StaticIdf {
    fn build(dict: &'static str) -> Self {
        let est = bytecount::count(dict.as_bytes(), b'\n') + 1;
        let cap = (est * 2).next_power_of_two().max(64);
        let mask = cap - 1;
        let (mut slots, mut long, mut idfs) = (
            vec![(0, 0, 0.0); cap].into_boxed_slice(),
            HashMap::default(),
            Vec::with_capacity(est),
        );
        for line in dict.lines() {
            let mut parts = line.split_ascii_whitespace();
            let (Some(word), Some(idf)) = (parts.next(), parts.next().and_then(|x| x.parse::<f64>().ok())) else {
                continue;
            };
            idfs.push(OrderedFloat(idf));
            if !word.is_empty() && word.len() <= 15 {
                // SAFETY: `1 <= word.len() <= 15`.
                let (k0, k1) = unsafe { pack_idf_key(word.as_bytes()) };
                let mut i = hash_idf_key(k0, k1) & mask;
                while slots[i].1 != 0 && (slots[i].0 != k0 || slots[i].1 != k1) {
                    i = (i + 1) & mask;
                }
                slots[i] = (k0, k1, idf);
            } else {
                long.insert(word, idf);
            }
        }
        StaticIdf {
            slots,
            mask,
            long,
            median_idf: median_of(idfs).unwrap_or(0.0),
        }
    }

    #[inline(always)]
    fn get(&self, word: &str) -> Option<f64> {
        let b = word.as_bytes();
        if b.is_empty() || b.len() > 15 {
            return self.long.get(word).copied();
        }
        // SAFETY: `1 <= b.len() <= 15`.
        let (k0, k1) = unsafe { pack_idf_key(b) };
        let mut i = hash_idf_key(k0, k1) & self.mask;
        loop {
            // SAFETY: `i` is masked by `self.mask = self.slots.len() - 1`, and the table always has empty slots.
            let (sk0, sk1, idf) = unsafe { *self.slots.get_unchecked(i) };
            if sk0 == k0 && sk1 == k1 {
                return Some(idf);
            }
            if sk1 == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

static DEFAULT_STATIC_IDF: OnceLock<Arc<StaticIdf>> = OnceLock::new();

/// TF-IDF keyword extractor (requires the `tfidf` feature).
#[derive(Debug)]
pub struct TfIdf {
    default_idf: Option<Arc<StaticIdf>>,
    idf_dict: HashMap<String, f64>,
    median_idf: f64,
    config: KeywordExtractConfig,
}

impl TfIdf {
    /// Create a `TfIdf` instance with an optional custom IDF dictionary and config.
    ///
    /// ```
    /// use jieba_rs::{KeywordExtractConfig, TfIdf};
    /// TfIdf::new(Some(&mut "生化学 13.9\n".as_bytes()), KeywordExtractConfig::default());
    /// TfIdf::new(None::<&mut std::io::Empty>, KeywordExtractConfig::default());
    /// ```
    pub fn new(opt_dict: Option<&mut impl BufRead>, config: KeywordExtractConfig) -> Self {
        let mut inst = TfIdf {
            default_idf: None,
            idf_dict: HashMap::default(),
            median_idf: 0.0,
            config,
        };
        if let Some(dict) = opt_dict {
            inst.load_dict(dict).unwrap();
        }
        inst
    }

    /// Merge entries from `dict` into the IDF table.
    ///
    /// ```
    /// use jieba_rs::{Jieba, KeywordExtract, KeywordExtractConfig, TfIdf};
    /// let jieba = Jieba::default();
    /// let mut tfidf = TfIdf::new(Some(&mut "生化学 13.900677652\n".as_bytes()), KeywordExtractConfig::default());
    /// assert_eq!(tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 3, vec![])[0].keyword, "不是");
    /// tfidf.load_dict(&mut "光化学 99.123456789\n".as_bytes()).unwrap();
    /// assert_eq!(tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 1, vec![])[0].weight, 33.041152263);
    /// ```
    pub fn load_dict(&mut self, dict: &mut impl BufRead) -> io::Result<()> {
        let (mut buf, mut idfs) = (String::new(), Vec::new());
        while dict.read_line(&mut buf)? > 0 {
            let mut parts = buf.split_whitespace();
            if let (Some(word), Some(idf)) = (parts.next(), parts.next().and_then(|x| x.parse::<f64>().ok())) {
                self.idf_dict.insert(word.to_string(), idf);
                idfs.push(OrderedFloat(idf));
            }
            buf.clear();
        }
        if let Some(m) = median_of(idfs) {
            self.median_idf = m;
        }
        Ok(())
    }

    /// Return the extraction configuration.
    pub fn config(&self) -> &KeywordExtractConfig {
        &self.config
    }

    /// Return a mutable reference to the extraction configuration.
    pub fn config_mut(&mut self) -> &mut KeywordExtractConfig {
        &mut self.config
    }
}

impl Default for TfIdf {
    fn default() -> Self {
        let sd = Arc::clone(DEFAULT_STATIC_IDF.get_or_init(|| Arc::new(StaticIdf::build(&DEFAULT_IDF))));
        TfIdf {
            median_idf: sd.median_idf,
            default_idf: Some(sd),
            idf_dict: HashMap::default(),
            config: KeywordExtractConfigBuilder::default().build(),
        }
    }
}

type TermEntry<'a> = SmallEntry<'a, (u32, i32)>;

impl TfIdf {
    #[inline(always)]
    fn finish_entries(
        &self,
        jieba: &Jieba,
        entries: &mut [TermEntry<'_>],
        top_k: usize,
        allowed_pos: &[String],
    ) -> Vec<Keyword> {
        let mut len = entries.len();
        if !allowed_pos.is_empty() {
            len = 0;
            for i in 0..entries.len() {
                let tag = jieba.resolve_tag(entries[i].0, entries[i].1.1, false);
                if allowed_pos.iter().any(|p| p == tag) {
                    entries[len] = entries[i];
                    len += 1;
                }
            }
        }
        let slice = &entries[..len];
        let total: u64 = slice.iter().map(|e| e.1.0 as u64).sum();
        if total == 0 {
            return Vec::new();
        }
        let (total_f64, has_custom, def) = (total as f64, !self.idf_dict.is_empty(), self.default_idf.as_deref());
        let mut kws = collect_top_keywords(
            jieba,
            top_k,
            slice.iter().enumerate().map(|(i, &(word, (tf, _)))| {
                let idf = if has_custom && let Some(&v) = self.idf_dict.get(word) {
                    v
                } else {
                    def.and_then(|sd| sd.get(word)).unwrap_or(self.median_idf)
                };
                Ranked(Reverse(OrderedFloat(tf as f64 * idf)), word, i as u32)
            }),
            |i| (slice[i].0, slice[i].1.1),
        );
        for k in &mut kws {
            k.weight /= total_f64;
        }
        kws
    }
}

#[cold]
#[inline(never)]
fn spill_terms<'a>(init: &[TermEntry<'a>], w: &'a str, hint: i32) -> Box<HashMap<&'a str, (u32, i32)>> {
    let mut m: HashMap<_, _> = init.iter().copied().collect();
    m.insert(w, (1, hint));
    Box::new(m)
}

#[cold]
#[inline(never)]
fn insert_spilled<'a>(sp: &mut HashMap<&'a str, (u32, i32)>, w: &'a str, hint: i32) {
    sp.entry(w).or_insert((0, hint)).0 += 1;
}

impl KeywordExtract for TfIdf {
    /// Extract the `top_k` keywords from `sentence` using TF-IDF, optionally filtered by `allowed_pos`.
    ///
    /// ```
    /// use jieba_rs::{Jieba, KeywordExtract, TfIdf};
    /// let jieba = Jieba::new();
    /// let top_k = TfIdf::default().extract_keywords(
    ///     &jieba,
    ///     "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。后天纽约的天气不好，昨天纽约的天气也不好，北京烤鸭真好吃",
    ///     3, vec![],
    /// );
    /// assert_eq!(top_k.iter().map(|x| &x.keyword).collect::<Vec<_>>(), vec!["北京烤鸭", "纽约", "天气"]);
    /// ```
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword> {
        if top_k == 0 {
            return Vec::new();
        }
        let mut table: SmallWordTable<'_, (u32, i32), 32, 64> = SmallWordTable::new();
        let mut spilled: Option<Box<HashMap<&str, (u32, i32)>>> = None;

        jieba.cut_each(sentence, self.config.use_hmm(), |t, hint, _| {
            if !self.config.is_keyword_with_len(t.word, t.end - t.start) {
                return;
            }
            if let Some(sp) = &mut spilled {
                insert_spilled(sp, t.word, hint);
            } else if let Ok(e) = table.get_or_insert(t.word, || (0, hint)) {
                e.1.0 += 1;
            } else {
                spilled = Some(spill_terms(table.as_slice(), t.word, hint));
            }
        });

        if let Some(sp) = spilled {
            let mut entries: Vec<_> = sp.into_iter().collect();
            return self.finish_entries(jieba, &mut entries, top_k, &allowed_pos);
        }
        self.finish_entries(jieba, table.as_mut_slice(), top_k, &allowed_pos)
    }
}

#[cfg(all(test, feature = "default-dict"))]
mod tests {
    use super::*;

    #[test]
    fn test_extract_keywords_top_k_zero() {
        let jieba = Jieba::new();
        let extractor = TfIdf::default();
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
    fn test_extract_keywords_tags_match_tag() {
        let jieba = Jieba::new();
        let extractor = TfIdf::default();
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
    fn test_extract_keywords_large_spilled_and_long_words() {
        let jieba = Jieba::new();
        let extractor = TfIdf::default();
        // >48 distinct keywords + >12-byte IDF words (e.g. 中华人民共和国, 社会主义现代化建设)
        let doc = concat!(
            "中华人民共和国成立以来，社会主义现代化建设取得了举世瞩目的伟大成就。",
            "北京大学、清华大学、复旦大学、上海交通大学、浙江大学、南京大学、武汉大学、",
            "中山大学、华中科技大学、哈尔滨工业大学、西安交通大学、北京航空航天大学、",
            "中国科学院计算技术研究所、软件研究所、自动化研究所、物理研究所、化学研究所。",
            "人工智能、机器学习、深度学习、自然语言处理、计算机视觉、语音识别、知识图谱、",
            "大语言模型、分布式系统、操作系统、数据库管理、编译器优化、网络安全、密码学、",
            "区块链技术、云计算平台、微服务架构、容器编排、边缘计算、量子计算、生物信息学、",
            "新能源汽车、航空航天工程、高速铁路、海洋科学、环境保护、可再生能源、农业科技、",
            "国际贸易、金融监管、宏观经济、货币政策、财政预算、企业管理、市场营销、供应链、",
            "知识产权保护、法律法规、医疗健康、基础教育、文化遗产、体育竞赛、文学艺术、哲学历史。",
            "中华人民共和国的人工智能和云计算平台发展迅速，超级长未登录词测试字符串超过十二字节。"
        );

        let top5 = extractor.extract_keywords(&jieba, doc, 5, vec![]);
        assert_eq!(top5.len(), 5);
        assert!(top5.windows(2).all(|w| w[0].weight >= w[1].weight));

        let top20_pos = extractor.extract_keywords(
            &jieba,
            doc,
            20,
            vec!["n".to_string(), "ns".to_string(), "nt".to_string()],
        );
        assert_eq!(top20_pos.len(), 20);
        assert!(top20_pos.iter().all(|k| matches!(k.tag.as_str(), "n" | "ns" | "nt")));

        // Exercise Debug, >256B word, 3/12-byte inline keys, HeapNode Eq, and empty post-filter result.
        assert_eq!(
            Ranked(Reverse(OrderedFloat(1.0)), "a", 1),
            Ranked(Reverse(OrderedFloat(1.0)), "a", 2)
        );
        assert!(format!("{extractor:?}").contains("StaticIdf"));
        let long_ascii = "A".repeat(260);
        let misc = format!("中华人民共和国 {long_ascii} 北京大学 人工智能技术");
        let empty_pos = extractor.extract_keywords(&jieba, &misc, 5, vec!["__nonexistent_pos__".to_string()]);
        assert!(empty_pos.is_empty());
        assert!(!extractor.extract_keywords(&jieba, &misc, 5, vec![]).is_empty());

        // Exercise custom IDF dictionary path (non-static fallback)
        let mut custom = TfIdf::default();
        let custom_dict = "人工智能 12.5\n云计算 11.2\n中华人民共和国 9.8\n";
        custom
            .load_dict(&mut io::BufReader::new(custom_dict.as_bytes()))
            .unwrap();
        let res = custom.extract_keywords(&jieba, doc, 5, vec![]);
        assert_eq!(res.len(), 5);

        // Loading an empty or whitespace-only IDF dictionary must not panic.
        let mut empty_tfidf = TfIdf::new(Some(&mut "".as_bytes()), KeywordExtractConfig::default());
        empty_tfidf.load_dict(&mut "\n  \n".as_bytes()).unwrap();
        assert_eq!(empty_tfidf.median_idf, 0.0);
    }
}
