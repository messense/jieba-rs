use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::{self, BufRead};
use std::sync::{Arc, OnceLock};

use include_flate::flate;
use ordered_float::OrderedFloat;

use super::{Keyword, KeywordExtract, KeywordExtractConfig, KeywordExtractConfigBuilder, hash_str};
use crate::FxHashMap as HashMap;
use crate::Jieba;

flate!(static DEFAULT_IDF: str from "src/data/idf.txt" with zstd);

#[derive(Debug, Clone, Copy)]
struct HeapNode<'a> {
    tfidf: OrderedFloat<f64>,
    word: &'a str,
    hint: i32,
}

impl PartialEq for HeapNode<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.tfidf == other.tfidf && self.word == other.word
    }
}

impl Eq for HeapNode<'_> {}

impl Ord for HeapNode<'_> {
    fn cmp(&self, other: &HeapNode) -> Ordering {
        other.tfidf.cmp(&self.tfidf).then_with(|| self.word.cmp(other.word))
    }
}

impl PartialOrd for HeapNode<'_> {
    fn partial_cmp(&self, other: &HeapNode) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compact static IDF table: inlines keys `<= 12` bytes directly inside each
/// 24-byte slot so >99% of lookups touch a single cache line and never read
/// the 4.5 MiB `DEFAULT_IDF` text buffer.
const INLINE_KEY_MAX: usize = 12;

#[derive(Clone, Copy)]
#[repr(C)]
struct IdfSlot {
    /// For `len <= 12`: inline UTF-8 key packed native-endian into `(k0, k1)` (zero-padded).
    /// For `len > 12`: `k0` low 32 bits = byte offset in `StaticIdf::dict`,
    /// `k0` high 32 bits = upper 32 bits of hash.
    k0: u64,
    k1: u32,
    /// Word byte length (`0` = empty slot).
    len: u8,
    _pad: [u8; 3],
    idf: f64,
}

impl IdfSlot {
    const EMPTY: Self = Self {
        k0: 0,
        k1: 0,
        len: 0,
        _pad: [0; 3],
        idf: 0.0,
    };

    /// Packs a short key into `(k0, k1)` in native byte order (zero-padded).
    ///
    /// # Safety
    ///
    /// `wbytes.len()` must be `<= INLINE_KEY_MAX` (12).
    #[inline(always)]
    unsafe fn pack_inline(wbytes: &[u8]) -> (u64, u32) {
        let len = wbytes.len();
        debug_assert!(len <= INLINE_KEY_MAX);
        let p = wbytes.as_ptr();
        unsafe {
            match len {
                6 => {
                    let lo = (p as *const u32).read_unaligned() as u64;
                    let hi = (p.add(4) as *const u16).read_unaligned() as u64;
                    (lo | (hi << 32), 0)
                }
                9 => {
                    let k0 = (p as *const u64).read_unaligned();
                    let k1 = *p.add(8) as u32;
                    (k0, k1)
                }
                12 => {
                    let k0 = (p as *const u64).read_unaligned();
                    let k1 = (p.add(8) as *const u32).read_unaligned();
                    (k0, k1)
                }
                3 => {
                    let lo = (p as *const u16).read_unaligned() as u64;
                    let hi = (*p.add(2) as u64) << 16;
                    (lo | hi, 0)
                }
                _ => {
                    let mut buf = [0u8; 12];
                    let mut i = 0;
                    while i < len {
                        *buf.get_unchecked_mut(i) = *p.add(i);
                        i += 1;
                    }
                    let k0 = (buf.as_ptr() as *const u64).read_unaligned();
                    let k1 = (buf.as_ptr().add(8) as *const u32).read_unaligned();
                    (k0, k1)
                }
            }
        }
    }

    #[inline(always)]
    fn from_long(off: u32, hash_hi: u32, len: u8, idf: f64) -> Self {
        Self {
            k0: (off as u64) | ((hash_hi as u64) << 32),
            k1: 0,
            len,
            _pad: [0; 3],
            idf,
        }
    }

    #[inline(always)]
    fn long_off(&self) -> usize {
        (self.k0 as u32) as usize
    }

    #[inline(always)]
    fn long_hash_hi(&self) -> u32 {
        (self.k0 >> 32) as u32
    }
}

struct StaticIdf {
    dict: &'static [u8],
    slots: Vec<IdfSlot>,
    mask: usize,
    median_idf: f64,
}

impl std::fmt::Debug for StaticIdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticIdf")
            .field("slots", &self.slots.len())
            .field("median_idf", &self.median_idf)
            .finish()
    }
}

impl StaticIdf {
    fn build(dict: &'static str) -> Self {
        let base = dict.as_ptr() as usize;
        let est_lines = bytecount::count(dict.as_bytes(), b'\n') + 1;
        let cap = (est_lines * 10 / 7).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![IdfSlot::EMPTY; cap];
        let mut idfs: Vec<OrderedFloat<f64>> = Vec::with_capacity(est_lines);

        for line in dict.lines() {
            let mut parts = line.split_ascii_whitespace();
            if let Some(word) = parts.next()
                && let Some(idf) = parts.next().and_then(|x| x.parse::<f64>().ok())
            {
                let wbytes = word.as_bytes();
                let len = wbytes.len();
                debug_assert!(len > 0 && len < 256);
                let h = hash_str(word);
                let mut i = (h as usize) & mask;
                if len <= INLINE_KEY_MAX {
                    // SAFETY: `len <= INLINE_KEY_MAX` checked immediately above.
                    let (k0, k1) = unsafe { IdfSlot::pack_inline(wbytes) };
                    loop {
                        let s = slots[i];
                        if s.len == 0 {
                            slots[i] = IdfSlot {
                                k0,
                                k1,
                                len: len as u8,
                                _pad: [0; 3],
                                idf,
                            };
                            break;
                        }
                        if s.len as usize == len && s.k0 == k0 && s.k1 == k1 {
                            slots[i].idf = idf;
                            break;
                        }
                        i = (i + 1) & mask;
                    }
                } else {
                    let off = (word.as_ptr() as usize - base) as u32;
                    let hash_hi = (h >> 32) as u32;
                    loop {
                        let s = slots[i];
                        if s.len == 0 {
                            slots[i] = IdfSlot::from_long(off, hash_hi, len as u8, idf);
                            break;
                        }
                        if s.len as usize == len
                            && s.long_hash_hi() == hash_hi
                            && &dict.as_bytes()[s.long_off()..s.long_off() + len] == wbytes
                        {
                            slots[i].idf = idf;
                            break;
                        }
                        i = (i + 1) & mask;
                    }
                }
                idfs.push(OrderedFloat(idf));
            }
        }

        let mid = idfs.len().saturating_sub(1) / 2;
        let (_, median, _) = idfs.select_nth_unstable(mid);
        StaticIdf {
            dict: dict.as_bytes(),
            slots,
            mask,
            median_idf: median.into_inner(),
        }
    }

    #[cold]
    #[inline(never)]
    fn get_long(&self, wbytes: &[u8], h: u64) -> Option<f64> {
        let dict_bytes = self.dict;
        let wlen = wbytes.len();
        if wlen >= 256 {
            return None;
        }
        let hash_hi = (h >> 32) as u32;
        let mut i = (h as usize) & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(i) };
            if s.len == 0 {
                return None;
            }
            if s.len as usize == wlen && s.long_hash_hi() == hash_hi {
                let off = s.long_off();
                if unsafe { dict_bytes.get_unchecked(off..off + wlen) } == wbytes {
                    return Some(s.idf);
                }
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, word: &str, h: u64) -> Option<f64> {
        let wbytes = word.as_bytes();
        let wlen = wbytes.len();
        if wlen == 0 {
            return None;
        }
        if wlen > INLINE_KEY_MAX {
            return self.get_long(wbytes, h);
        }
        // SAFETY: `wlen <= INLINE_KEY_MAX` checked immediately above.
        let (k0, k1) = unsafe { IdfSlot::pack_inline(wbytes) };
        let mut i = (h as usize) & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(i) };
            if s.len == 0 {
                return None;
            }
            if s.len as usize == wlen && s.k0 == k0 && s.k1 == k1 {
                return Some(s.idf);
            }
            i = (i + 1) & self.mask;
        }
    }
}

static DEFAULT_STATIC_IDF: OnceLock<Arc<StaticIdf>> = OnceLock::new();

fn default_static_idf() -> &'static Arc<StaticIdf> {
    DEFAULT_STATIC_IDF.get_or_init(|| Arc::new(StaticIdf::build(&DEFAULT_IDF)))
}

/// TF-IDF keywords extraction
///
/// Require `tfidf` feature to be enabled
#[derive(Debug)]
pub struct TfIdf {
    default_idf: Option<Arc<StaticIdf>>,
    idf_dict: HashMap<String, f64>,
    median_idf: f64,
    config: KeywordExtractConfig,
}

impl TfIdf {
    /// Creates an TfIdf.
    ///
    /// # Examples
    ///
    /// New instance with custom idf dictionary.
    /// ```
    ///    use jieba_rs::{TfIdf, KeywordExtractConfig};
    ///
    ///    let mut sample_idf = "劳动防护 13.900677652\n\
    ///        生化学 13.900677652\n";
    ///    TfIdf::new(
    ///        Some(&mut sample_idf.as_bytes()),
    ///        KeywordExtractConfig::default());
    /// ```
    ///
    /// New instance with module default stop words and no initial IDF
    /// dictionary. Dictionary should be loaded later with `load_dict()` calls.
    /// ```
    ///    use jieba_rs::{TfIdf, KeywordExtractConfig};
    ///
    ///    TfIdf::new(
    ///        None::<&mut std::io::Empty>,
    ///        KeywordExtractConfig::default());
    /// ```
    pub fn new(opt_dict: Option<&mut impl BufRead>, config: KeywordExtractConfig) -> Self {
        let mut instance = TfIdf {
            default_idf: None,
            idf_dict: HashMap::default(),
            median_idf: 0.0,
            config,
        };
        if let Some(dict) = opt_dict {
            instance.load_dict(dict).unwrap();
        }
        instance
    }

    /// Merges entries from `dict` into the `idf_dict`.
    ///
    /// ```
    /// use jieba_rs::{Jieba, KeywordExtract, Keyword, KeywordExtractConfig, TfIdf};
    ///
    /// let jieba = Jieba::default();
    /// let mut init_idf = "生化学 13.900677652\n";
    ///
    /// let mut tfidf = TfIdf::new(Some(&mut init_idf.as_bytes()), KeywordExtractConfig::default());
    /// let top_k = tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 3, vec![]);
    /// assert_eq!(
    ///     top_k,
    ///     vec![
    ///         Keyword { keyword: "不是".to_string(), weight: 4.6335592173333335, tag: "c".to_string() },
    ///         Keyword { keyword: "光化学".to_string(), weight: 4.6335592173333335, tag: "n".to_string() },
    ///         Keyword { keyword: "生化学".to_string(), weight: 4.6335592173333335, tag: "n".to_string() }
    ///     ],
    /// );
    ///
    /// let mut init_idf = "光化学 99.123456789\n";
    /// tfidf.load_dict(&mut init_idf.as_bytes()).unwrap();
    /// let new_top_k = tfidf.extract_keywords(&jieba, "生化学不是光化学的,", 3, vec![]);
    /// assert_eq!(
    ///     new_top_k,
    ///     vec![
    ///         Keyword { keyword: "不是".to_string(), weight: 33.041152263, tag: "c".to_string() },
    ///         Keyword { keyword: "光化学".to_string(), weight: 33.041152263, tag: "n".to_string() },
    ///         Keyword { keyword: "生化学".to_string(), weight: 4.6335592173333335, tag: "n".to_string() }
    ///     ]
    /// );
    /// ```
    pub fn load_dict(&mut self, dict: &mut impl BufRead) -> io::Result<()> {
        let mut buf = String::new();
        let mut idfs = Vec::new();
        while dict.read_line(&mut buf)? > 0 {
            self.load_line(&buf, &mut idfs);
            buf.clear();
        }
        self.set_median(idfs);
        Ok(())
    }

    #[inline]
    fn load_line(&mut self, line: &str, idfs: &mut Vec<OrderedFloat<f64>>) {
        let mut parts = line.split_whitespace();
        if let Some(word) = parts.next()
            && let Some(idf) = parts.next().and_then(|x| x.parse::<f64>().ok())
        {
            self.idf_dict.insert(word.to_string(), idf);
            idfs.push(OrderedFloat(idf));
        }
    }

    fn set_median(&mut self, mut idfs: Vec<OrderedFloat<f64>>) {
        let mid = idfs.len().saturating_sub(1) / 2;
        let (_, median, _) = idfs.select_nth_unstable(mid);
        self.median_idf = median.into_inner();
    }

    #[inline(always)]
    fn lookup_idf(&self, word: &str, h: u64) -> f64 {
        if !self.idf_dict.is_empty()
            && let Some(&idf) = self.idf_dict.get(word)
        {
            return idf;
        }
        if let Some(ref sd) = self.default_idf
            && let Some(idf) = sd.get(word, h)
        {
            return idf;
        }
        self.median_idf
    }

    pub fn config(&self) -> &KeywordExtractConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut KeywordExtractConfig {
        &mut self.config
    }
}

impl Default for TfIdf {
    fn default() -> Self {
        let sd = Arc::clone(default_static_idf());
        let median_idf = sd.median_idf;
        TfIdf {
            default_idf: Some(sd),
            idf_dict: HashMap::default(),
            median_idf,
            config: KeywordExtractConfigBuilder::default().build(),
        }
    }
}

/// Push `node` into a tiny stack-allocated sorted top-k buffer (ascending best-first:
/// `buf[0]` is best, `buf[len-1]` is worst).
#[inline(always)]
fn insert_top_small<'a>(buf: &mut [HeapNode<'a>], len: &mut usize, top_k: usize, node: HeapNode<'a>) {
    // Remember: `node < worst` means `node` is BETTER than `worst` (per `HeapNode::Ord`).
    let l = *len;
    if l < top_k {
        let mut i = l;
        while i > 0 && node < buf[i - 1] {
            buf[i] = buf[i - 1];
            i -= 1;
        }
        buf[i] = node;
        *len = l + 1;
    } else if node < buf[l - 1] {
        let mut i = l - 1;
        while i > 0 && node < buf[i - 1] {
            buf[i] = buf[i - 1];
            i -= 1;
        }
        buf[i] = node;
    }
}

#[cold]
#[inline(never)]
fn spill_tfidf_table<'a>(
    small_entries: &[(&'a str, u64, u64, i32)],
    sentence_len: usize,
    w: &'a str,
    h: u64,
    hint: i32,
) -> HashMap<&'a str, (u64, u64, i32)> {
    let mut map: HashMap<&'a str, (u64, u64, i32)> =
        HashMap::with_capacity_and_hasher((sentence_len / 8).clamp(128, 1 << 10), rustc_hash::FxBuildHasher);
    for &(ew, tf, eh, ehint) in small_entries {
        map.insert(ew, (tf, eh, ehint));
    }
    map.insert(w, (1, h, hint));
    map
}

#[cold]
#[inline(never)]
fn insert_spilled<'a>(map: &mut HashMap<&'a str, (u64, u64, i32)>, w: &'a str, hint: i32) {
    let entry = map.entry(w).or_insert_with(|| (0, hash_str(w), hint));
    entry.0 += 1;
}

impl TfIdf {
    fn collect_top_k_heap<'a>(
        &self,
        jieba: &Jieba,
        entries: impl Iterator<Item = (&'a str, u64, u64, i32)>,
        cap_hint: usize,
        total_f64: f64,
        top_k: usize,
    ) -> Vec<Keyword> {
        let mut heap = BinaryHeap::with_capacity(top_k.min(cap_hint));
        for (word, tf, h, hint) in entries {
            let idf = self.lookup_idf(word, h);
            let node = HeapNode {
                tfidf: OrderedFloat(tf as f64 * idf / total_f64),
                word,
                hint,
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
            res.push(Keyword {
                keyword: String::from(w.word),
                weight: w.tfidf.into_inner(),
                tag: String::from(jieba.resolve_tag(w.word, w.hint, false)),
            });
        }
        res.reverse();
        res
    }

    #[cold]
    #[inline(never)]
    fn finish_spilled(
        &self,
        jieba: &Jieba,
        mut map: HashMap<&str, (u64, u64, i32)>,
        top_k: usize,
        allowed_pos: &[String],
    ) -> Vec<Keyword> {
        if !allowed_pos.is_empty() {
            map.retain(|word, &mut (_, _, hint)| {
                let tag = jieba.resolve_tag(word, hint, false);
                allowed_pos.iter().any(|p| p == tag)
            });
        }
        let total: u64 = map.values().map(|v| v.0).sum();
        self.collect_top_k_heap(
            jieba,
            map.iter().map(|(&word, &(tf, h, hint))| (word, tf, h, hint)),
            map.len(),
            total as f64,
            top_k,
        )
    }
}

impl KeywordExtract for TfIdf {
    /// Uses TF-IDF algorithm to extract the `top_k` keywords from `sentence`.
    ///
    /// If `allowed_pos` is not empty, then only terms matching those parts if
    /// speech are considered.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::{Jieba, KeywordExtract, TfIdf};
    ///
    /// let jieba = Jieba::new();
    /// let keyword_extractor = TfIdf::default();
    /// let mut top_k = keyword_extractor.extract_keywords(
    ///     &jieba,
    ///     "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。后天纽约的天气不好，昨天纽约的天气也不好，北京烤鸭真好吃",
    ///     3,
    ///     vec![],
    /// );
    /// assert_eq!(
    ///     top_k.iter().map(|x| &x.keyword).collect::<Vec<&String>>(),
    ///     vec!["北京烤鸭", "纽约", "天气"],
    /// );
    ///
    /// top_k = keyword_extractor.extract_keywords(
    ///     &jieba,
    ///     "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。2013年，实现营业收入0万元，实现净利润-139.13万元。",
    ///     5,
    ///     vec![],
    /// );
    /// assert_eq!(
    ///     top_k.iter().map(|x| &x.keyword).collect::<Vec<&String>>(),
    ///     vec!["欧亚", "吉林", "置业", "万元", "增资"],
    /// );
    ///
    /// top_k = keyword_extractor.extract_keywords(
    ///     &jieba,
    ///     "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。2013年，实现营业收入0万元，实现净利润-139.13万元。",
    ///     5,
    ///     vec![String::from("ns"), String::from("n"), String::from("vn"), String::from("v")],
    /// );
    /// assert_eq!(
    ///     top_k.iter().map(|x| &x.keyword).collect::<Vec<&String>>(),
    ///     vec!["欧亚", "吉林", "置业", "增资", "实现"]
    /// );
    /// ```
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword> {
        if top_k == 0 {
            return Vec::new();
        }

        let has_pos_filter = !allowed_pos.is_empty();
        let allowed = |tag: &str| !has_pos_filter || allowed_pos.iter().any(|p| p == tag);

        // Stack-allocated small table for up to 48 distinct keywords (zero heap
        // allocation for short sentences); spills to FxHashMap if exceeded.
        const SMALL_CAP: usize = 48;
        const SMALL_SLOTS: usize = 128;
        const SMALL_MASK: usize = SMALL_SLOTS - 1;
        const EMPTY_SLOT: u8 = u8::MAX;

        use std::mem::MaybeUninit;
        let mut small_slots = [EMPTY_SLOT; SMALL_SLOTS];
        let mut small_entries_uninit: [MaybeUninit<(&str, u64, u64, i32)>; SMALL_CAP] =
            [const { MaybeUninit::uninit() }; SMALL_CAP];
        let mut small_len = 0usize;
        let mut spilled: Option<HashMap<&str, (u64, u64, i32)>> = None;

        jieba.cut_each(sentence, self.config.use_hmm(), |t, hint, _| {
            if !self.config.is_keyword_with_len(t.word, t.end - t.start) {
                return;
            }
            let w = t.word;
            if let Some(ref mut map) = spilled {
                insert_spilled(map, w, hint);
                return;
            }

            let h = hash_str(w);
            let mut slot = (h as usize) & SMALL_MASK;
            loop {
                let idx = small_slots[slot];
                if idx == EMPTY_SLOT {
                    if small_len < SMALL_CAP {
                        small_slots[slot] = small_len as u8;
                        small_entries_uninit[small_len].write((w, 1, h, hint));
                        small_len += 1;
                    } else {
                        // SAFETY: `small_entries_uninit[..small_len]` is fully initialized.
                        let entries_slice = unsafe {
                            std::slice::from_raw_parts(
                                small_entries_uninit.as_ptr() as *const (&str, u64, u64, i32),
                                small_len,
                            )
                        };
                        spilled = Some(spill_tfidf_table(entries_slice, sentence.len(), w, h, hint));
                    }
                    return;
                }
                // SAFETY: `small_slots` only stores indices `< small_len` already written.
                let e = unsafe { small_entries_uninit[idx as usize].assume_init_mut() };
                if e.2 == h && e.0 == w {
                    e.1 += 1;
                    return;
                }
                slot = (slot + 1) & SMALL_MASK;
            }
        });

        if let Some(map) = spilled {
            return self.finish_spilled(jieba, map, top_k, &allowed_pos);
        }

        // SAFETY: `small_entries_uninit[..small_len]` is fully initialized.
        let small_entries: &mut [(&str, u64, u64, i32)] = unsafe {
            std::slice::from_raw_parts_mut(
                small_entries_uninit.as_mut_ptr() as *mut (&str, u64, u64, i32),
                small_len,
            )
        };

        // Fast stack path (small_len <= 48).
        let mut total: u64 = 0;
        if has_pos_filter {
            let mut keep = 0;
            for i in 0..small_len {
                let e = small_entries[i];
                if allowed(jieba.resolve_tag(e.0, e.3, false)) {
                    small_entries[keep] = e;
                    total += e.1;
                    keep += 1;
                }
            }
            small_len = keep;
        } else {
            for e in &small_entries[..small_len] {
                total += e.1;
            }
        }

        if small_len == 0 {
            return Vec::new();
        }
        let total_f64 = total as f64;

        const SMALL_TOP: usize = 16;
        if top_k <= SMALL_TOP {
            let mut top_buf = [HeapNode {
                tfidf: OrderedFloat(0.0),
                word: "",
                hint: crate::NO_MATCH,
            }; SMALL_TOP];
            let mut top_len = 0usize;
            for &(word, tf, h, hint) in &small_entries[..small_len] {
                let idf = self.lookup_idf(word, h);
                let node = HeapNode {
                    tfidf: OrderedFloat(tf as f64 * idf / total_f64),
                    word,
                    hint,
                };
                insert_top_small(&mut top_buf, &mut top_len, top_k, node);
            }
            let mut res = Vec::with_capacity(top_len);
            for w in &top_buf[..top_len] {
                res.push(Keyword {
                    keyword: String::from(w.word),
                    weight: w.tfidf.into_inner(),
                    tag: String::from(jieba.resolve_tag(w.word, w.hint, false)),
                });
            }
            return res;
        }

        self.collect_top_k_heap(
            jieba,
            small_entries[..small_len].iter().copied(),
            small_len,
            total_f64,
            top_k,
        )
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
            HeapNode {
                tfidf: OrderedFloat(1.0),
                word: "a",
                hint: 1,
            },
            HeapNode {
                tfidf: OrderedFloat(1.0),
                word: "a",
                hint: 2,
            }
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
    }
}
