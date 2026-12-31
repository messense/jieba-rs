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
use crate::{Jieba, TagHint};

flate!(static DEFAULT_IDF: str from "src/data/idf.txt" with zstd);

/// Inline 128-bit key for short (`1..=15`-byte) IDF words.
///
/// Byte length (`1..=15`) is stored in the top byte of `hi`, so `hi == 0`
/// unambiguously marks an empty slot in [`StaticIdf`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IdfKey {
    lo: u64,
    hi: u64,
}

impl IdfKey {
    const EMPTY: Self = Self { lo: 0, hi: 0 };

    #[inline(always)]
    fn is_empty(self) -> bool {
        self.hi == 0
    }

    /// Pack a `1..=15`-byte word into an inline key; returns `None` for empty or `> 15`-byte words.
    #[inline(always)]
    fn pack(word: &str) -> Option<Self> {
        let b = word.as_bytes();
        let n = b.len();
        if n == 0 || n > 15 {
            return None;
        }
        let p = b.as_ptr();
        let len_tag = (n as u64) << 56;
        // SAFETY: `1 <= n <= 15`, so every unaligned read stays within `b[..n]`.
        let (lo, hi) = unsafe {
            if (4..=8).contains(&n) {
                let first = (p as *const u32).read_unaligned().to_le() as u64;
                let last = (p.add(n - 4) as *const u32).read_unaligned().to_le() as u64;
                (first | (last << ((n - 4) * 8)), len_tag)
            } else if n > 8 {
                let first = (p as *const u64).read_unaligned().to_le();
                let tail = (p.add(n - 8) as *const u64).read_unaligned().to_le() >> ((16 - n) * 8);
                (first, tail | len_tag)
            } else {
                let mut lo = *p as u64;
                if n >= 2 {
                    lo |= (*p.add(1) as u64) << 8;
                }
                if n == 3 {
                    lo |= (*p.add(2) as u64) << 16;
                }
                (lo, len_tag)
            }
        };
        Some(Self { lo, hi })
    }

    #[inline(always)]
    fn hash(self) -> usize {
        (self.lo.wrapping_mul(0x517c_c1b7_2722_0a95) ^ self.hi.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(27)
            as usize
    }
}

#[derive(Clone, Copy)]
struct IdfSlot {
    key: IdfKey,
    idf: f64,
}

impl IdfSlot {
    const EMPTY: Self = Self {
        key: IdfKey::EMPTY,
        idf: 0.0,
    };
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
        let mut slots = vec![IdfSlot::EMPTY; cap].into_boxed_slice();
        let mut long = HashMap::default();
        let mut idfs = Vec::with_capacity(est);

        for line in dict.lines() {
            let mut parts = line.split_ascii_whitespace();
            let (Some(word), Some(idf)) = (parts.next(), parts.next().and_then(|x| x.parse::<f64>().ok())) else {
                continue;
            };
            idfs.push(OrderedFloat(idf));
            if let Some(key) = IdfKey::pack(word) {
                let mut i = key.hash() & mask;
                while !slots[i].key.is_empty() && slots[i].key != key {
                    i = (i + 1) & mask;
                }
                slots[i] = IdfSlot { key, idf };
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
    fn get_by_key(&self, key: IdfKey) -> Option<f64> {
        let mut i = key.hash() & self.mask;
        loop {
            // SAFETY: `i` is masked by `self.mask = self.slots.len() - 1`, and the table always has empty slots.
            let slot = unsafe { *self.slots.get_unchecked(i) };
            if slot.key == key {
                return Some(slot.idf);
            }
            if slot.key.is_empty() {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, word: &str) -> Option<f64> {
        let Some(key) = IdfKey::pack(word) else {
            return self.long.get(word).copied();
        };
        self.get_by_key(key)
    }

    fn collect_unoverridden_idfs(&self, overrides: &HashMap<String, f64>, out: &mut Vec<OrderedFloat<f64>>) {
        let mut overridden_short = rustc_hash::FxHashSet::default();
        for word in overrides.keys() {
            if let Some(key) = IdfKey::pack(word)
                && self.get_by_key(key).is_some()
            {
                overridden_short.insert(key);
            }
        }
        out.reserve(self.slots.len() / 4 + self.long.len());
        for slot in &self.slots {
            if !slot.key.is_empty() && (overridden_short.is_empty() || !overridden_short.contains(&slot.key)) {
                out.push(OrderedFloat(slot.idf));
            }
        }
        for (word, &idf) in &self.long {
            if !overrides.contains_key(*word) {
                out.push(OrderedFloat(idf));
            }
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
    /// A read error leaves both the IDF table and the fallback median unchanged.
    ///
    /// ```
    /// # #[cfg(feature = "default-dict")] {
    /// use jieba_rs::{Jieba, KeywordExtract, KeywordExtractConfig, TfIdf};
    /// let jieba = Jieba::default();
    /// let mut tfidf = TfIdf::new(Some(&mut "生化学 13.900677652\n".as_bytes()), KeywordExtractConfig::default());
    /// assert_eq!(tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 3, vec![])[0].keyword, "不是");
    /// tfidf.load_dict(&mut "光化学 99.123456789\n".as_bytes()).unwrap();
    /// let top = tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 1, vec![]);
    /// assert_eq!(top[0].keyword, "光化学");
    /// assert_eq!(top[0].weight, 33.041152263);
    /// # }
    /// ```
    pub fn load_dict(&mut self, dict: &mut impl BufRead) -> io::Result<()> {
        let mut buf = String::new();
        let mut updates = HashMap::default();
        while dict.read_line(&mut buf)? > 0 {
            let mut parts = buf.trim_start_matches('\u{feff}').split_whitespace();
            if let (Some(word), Some(idf)) = (parts.next(), parts.next().and_then(|x| x.parse::<f64>().ok())) {
                updates.insert(word.to_string(), idf);
            }
            buf.clear();
        }
        if updates.is_empty() {
            return Ok(());
        }
        if self.idf_dict.is_empty() {
            self.idf_dict = updates;
        } else {
            self.idf_dict.extend(updates);
        }
        let mut idfs: Vec<OrderedFloat<f64>> = self.idf_dict.values().copied().map(OrderedFloat).collect();
        if let Some(sd) = &self.default_idf {
            sd.collect_unoverridden_idfs(&self.idf_dict, &mut idfs);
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

type TermEntry<'a> = SmallEntry<'a, (u32, TagHint)>;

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
        let total_f64 = total as f64;
        let has_custom = !self.idf_dict.is_empty();
        let def = self.default_idf.as_deref();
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
fn spill_terms<'a>(init: &[TermEntry<'a>], w: &'a str, hint: TagHint) -> Box<HashMap<&'a str, (u32, TagHint)>> {
    let mut m: HashMap<_, _> = init.iter().copied().collect();
    m.insert(w, (1, hint));
    Box::new(m)
}

#[cold]
#[inline(never)]
fn insert_spilled<'a>(sp: &mut HashMap<&'a str, (u32, TagHint)>, w: &'a str, hint: TagHint) {
    sp.entry(w).or_insert((0, hint)).0 += 1;
}

impl KeywordExtract for TfIdf {
    /// Extract the `top_k` keywords from `sentence` using TF-IDF, optionally filtered by `allowed_pos`.
    ///
    /// ```
    /// # #[cfg(feature = "default-dict")] {
    /// use jieba_rs::{Jieba, KeywordExtract, TfIdf};
    /// let jieba = Jieba::new();
    /// let top_k = TfIdf::default().extract_keywords(
    ///     &jieba,
    ///     "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。后天纽约的天气不好，昨天纽约的天气也不好，北京烤鸭真好吃",
    ///     3, vec![],
    /// );
    /// assert_eq!(top_k.iter().map(|x| &x.keyword).collect::<Vec<_>>(), vec!["北京烤鸭", "纽约", "天气"]);
    /// # }
    /// ```
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword> {
        if top_k == 0 {
            return Vec::new();
        }
        let mut table: SmallWordTable<'_, (u32, TagHint), 32, 64> = SmallWordTable::new();
        let mut spilled: Option<Box<HashMap<&str, (u32, TagHint)>>> = None;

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

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_does_not_leak_stale_tag() {
        let baseline = Jieba::new();
        let mut mutated = Jieba::new();
        mutated.add_word("张尧", Some(100), Some("FAKE"));
        mutated.add_word("张尧", Some(0), None);
        let cfg = KeywordExtractConfig::builder().use_hmm(true).build();
        let tfidf = TfIdf::new(None::<&mut std::io::Empty>, cfg);
        let sentence = "今天张尧和经理讨论北京烤鸭";

        let base_nr = tfidf.extract_keywords(&baseline, sentence, 10, vec!["nr".into()]);
        let mut_nr = tfidf.extract_keywords(&mutated, sentence, 10, vec!["nr".into()]);
        let mut_fake = tfidf.extract_keywords(&mutated, sentence, 10, vec!["FAKE".into()]);
        assert_eq!(mut_nr, base_nr);
        assert_eq!(mut_nr.len(), 1);
        assert_eq!(mut_nr[0].keyword, "张尧");
        assert_eq!(mut_nr[0].tag, "nr");
        assert!(mut_fake.is_empty());
    }

    #[test]
    fn test_load_dict_preserves_default_median_idf() {
        let jieba = Jieba::new();
        let sentence = "人工智能和Rustacean的北京烤鸭";

        let base = TfIdf::default();
        let base_median = base.median_idf;
        let base_kws = base.extract_keywords(&jieba, sentence, 5, vec![]);
        let base_rustacean = base_kws.iter().find(|k| k.keyword == "Rustacean").unwrap();
        assert_eq!(base_kws[0].keyword, "北京烤鸭");
        assert_eq!(base_kws[1].keyword, "Rustacean");

        let mut merged = TfIdf::default();
        merged.load_dict(&mut "无关词 100.0\n".as_bytes()).unwrap();
        assert!(
            (merged.median_idf - base_median).abs() < 1e-3,
            "median_idf shifted from {base_median} to {}",
            merged.median_idf
        );

        let merged_kws = merged.extract_keywords(&jieba, sentence, 5, vec![]);
        let merged_rustacean = merged_kws.iter().find(|k| k.keyword == "Rustacean").unwrap();
        assert_eq!(merged_kws[0].keyword, "北京烤鸭");
        assert_eq!(merged_kws[1].keyword, "Rustacean");
        assert!((merged_rustacean.weight - base_rustacean.weight).abs() < 1e-3);

        // Loading whitespace-only content must not disturb an existing median.
        let prev_median = merged.median_idf;
        merged.load_dict(&mut "\n  \n".as_bytes()).unwrap();
        assert_eq!(merged.median_idf, prev_median);
    }

    #[test]
    fn test_load_dict_read_error_preserves_idfs() {
        let mut tfidf = TfIdf::new(Some(&mut &b"alpha 1\nbeta 2\n"[..]), KeywordExtractConfig::default());
        let before = tfidf.idf_dict.clone();
        let median = tfidf.median_idf;
        let mut broken = &b"alpha 10\ngamma 20\n\xff"[..];

        assert_eq!(
            tfidf.load_dict(&mut broken).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(tfidf.idf_dict, before);
        assert_eq!(tfidf.median_idf, median);

        tfidf.load_dict(&mut &b"beta 3\n"[..]).unwrap();
        assert_eq!(tfidf.median_idf, 1.0);
    }

    #[test]
    fn test_load_dict_skips_byte_order_mark() {
        let mut tfidf = TfIdf::new(None::<&mut &[u8]>, KeywordExtractConfig::default());
        tfidf.load_dict(&mut "\u{feff}生化学 13.9\n".as_bytes()).unwrap();
        assert_eq!(tfidf.idf_dict.get("生化学"), Some(&13.9));
    }

    #[test]
    fn test_load_dict_sequential_matches_single_load() {
        let jieba = Jieba::default();
        let sentence = "生化学不是光化学的,";

        let mut seq = TfIdf::new(
            Some(&mut "生化学 13.900677652\n".as_bytes()),
            KeywordExtractConfig::default(),
        );
        seq.load_dict(&mut "光化学 99.123456789\n".as_bytes()).unwrap();

        let single = TfIdf::new(
            Some(&mut "生化学 13.900677652\n光化学 99.123456789\n".as_bytes()),
            KeywordExtractConfig::default(),
        );

        assert_eq!(seq.median_idf, single.median_idf);
        assert_eq!(seq.median_idf, 13.900677652);
        let seq_kws = seq.extract_keywords(&jieba, sentence, 3, vec![]);
        let single_kws = single.extract_keywords(&jieba, sentence, 3, vec![]);
        assert_eq!(seq_kws, single_kws);
        assert_eq!(seq_kws[0].keyword, "光化学");
        assert_eq!(seq_kws[0].weight, 33.041152263);

        // Updating an existing key replaces its contribution instead of keeping the old value.
        let mut t = TfIdf::new(Some(&mut "a 1.0\n".as_bytes()), KeywordExtractConfig::default());
        t.load_dict(&mut "b 10.0\n".as_bytes()).unwrap();
        t.load_dict(&mut "c 100.0\n".as_bytes()).unwrap();
        assert_eq!(t.median_idf, 10.0);
        t.load_dict(&mut "a 200.0\n".as_bytes()).unwrap();
        assert_eq!(t.median_idf, 100.0);

        // Duplicate entries in a single batch only count their final value.
        let dup = TfIdf::new(
            Some(&mut "foo 1.0\nfoo 100.0\n".as_bytes()),
            KeywordExtractConfig::default(),
        );
        assert_eq!(dup.median_idf, 100.0);
    }

    #[test]
    fn test_load_dict_override_default_short_and_long_words() {
        let sd = Arc::new(StaticIdf::build("short 1.0\n亚历山德罗夫 2.0\nkeep 15.0\n"));
        assert_eq!(sd.median_idf, 2.0);

        let mut tfidf = TfIdf {
            default_idf: Some(sd),
            idf_dict: HashMap::default(),
            median_idf: 2.0,
            config: KeywordExtractConfig::default(),
        };

        // Effective values: {short: 20.0, 亚历山德罗夫: 2.0, keep: 15.0} -> median 15.0.
        // Batch-only would give 20.0; double-counting `short` would give 2.0.
        tfidf.load_dict(&mut "short 20.0\n".as_bytes()).unwrap();
        assert_eq!(tfidf.median_idf, 15.0);

        // Effective values: {short: 20.0, 亚历山德罗夫: 30.0, keep: 15.0} -> median 20.0.
        // Batch-only would give 30.0; double-counting `亚历山德罗夫` would give 15.0.
        tfidf.load_dict(&mut "亚历山德罗夫 30.0\n".as_bytes()).unwrap();
        assert_eq!(tfidf.median_idf, 20.0);
    }
}
