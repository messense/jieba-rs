//! The Jieba Chinese Word Segmentation Implemented in Rust.
//!
//! ## Installation
//!
//! Add it to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! jieba-rs = "0.12"
//! ```
//!
//! ## Example
//!
//! ```rust
//! # #[cfg(feature = "default-dict")] {
//! use jieba_rs::Jieba;
//!
//! let jieba = Jieba::new();
//! let words = jieba.cut("我们中出了一个叛徒", false);
//! let words: Vec<&str> = words.iter().map(|t| t.word).collect();
//! assert_eq!(words, vec!["我们", "中", "出", "了", "一个", "叛徒"]);
//! # }
//! ```
//!
//! ```rust
//! # #[cfg(feature = "tfidf")] {
//! use jieba_rs::Jieba;
//! use jieba_rs::{TfIdf, KeywordExtract};
//!
//! fn main() {
//!     let jieba = Jieba::new();
//!     let keyword_extractor = TfIdf::default();
//!     let top_k = keyword_extractor.extract_keywords(
//!         &jieba,
//!         "今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。后天纽约的天气不好，昨天纽约的天气也不好，北京烤鸭真好吃",
//!         3,
//!         vec![],
//!     );
//!     println!("{:?}", top_k);
//! }
//! # }
//! ```
//!
//! ```rust
//! # #[cfg(feature = "textrank")] {
//! use jieba_rs::Jieba;
//! use jieba_rs::{TextRank, KeywordExtract};
//!
//! fn main() {
//!     let jieba = Jieba::new();
//!     let keyword_extractor = TextRank::default();
//!     let top_k = keyword_extractor.extract_keywords(
//!         &jieba,
//!         "此外，公司拟对全资子公司吉林欧亚置业有限公司增资4.3亿元，增资后，吉林欧亚置业注册资本由7000万元增加到5亿元。吉林欧亚置业主要经营范围为房地产开发及百货零售等业务。目前在建吉林欧亚城市商业综合体项目。2013年，实现营业收入0万元，实现净利润-139.13万元。",
//!         6,
//!         vec![String::from("ns"), String::from("n"), String::from("vn"), String::from("v")],
//!     );
//!     println!("{:?}", top_k);
//! }
//! # }
//! ```
//!
//! ## Enabling Additional Features
//!
//! * `default-dict` feature enables embedded dictionary, this feature is enabled by default
//! * `tfidf` feature enables TF-IDF keywords extractor
//! * `textrank` feature enables TextRank keywords extractor
//!
//! ```toml
//! [dependencies]
//! jieba-rs = { version = "0.12", features = ["tfidf", "textrank"] }
//! ```

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt;
use std::io::BufRead;
#[cfg(feature = "default-dict")]
use std::mem::MaybeUninit;
#[cfg(feature = "default-dict")]
use std::sync::Arc;

#[cfg(feature = "ts-rs")]
pub use ts_rs;
#[cfg(target_family = "wasm")]
use {
    serde::{Deserialize, Serialize},
    wasm_bindgen::prelude::*,
};

pub(crate) type FxHashMap<K, V> = HashMap<K, V, rustc_hash::FxBuildHasher>;

pub use crate::errors::Error;
pub use crate::hmm::HmmModel;
#[cfg(feature = "textrank")]
pub use crate::keywords::textrank::TextRank;
#[cfg(feature = "tfidf")]
pub use crate::keywords::tfidf::TfIdf;
#[cfg(any(feature = "tfidf", feature = "textrank"))]
pub use crate::keywords::{DEFAULT_STOP_WORDS, Keyword, KeywordExtract, KeywordExtractConfig};

mod errors;
mod hmm;
#[cfg(any(feature = "tfidf", feature = "textrank"))]
mod keywords;
mod posseg;
mod simd;
mod splitter;
#[cfg(feature = "default-dict")]
mod static_dict;
mod trie;

/// Benchmark support only, not part of the public API.
#[doc(hidden)]
#[cfg(feature = "default-dict")]
pub fn __bench_load_posseg_data() -> impl Sized {
    posseg::load_posseg_data()
}

#[cfg(feature = "default-dict")]
include_flate::flate!(static DEFAULT_DICT: str from "src/data/dict.txt" with zstd);

#[cfg(feature = "default-dict")]
use splitter::BLOCK_STACK_CAP;
use splitter::{BlockBuf, FastBlock, FastSplitter, MatchedBlock};
#[cfg(feature = "default-dict")]
use static_dict::{D2Slot, NO_TAG, RouteStep as StaticRouteStep, StaticDict, default_static_dict};
use trie::CharTrie;

/// Word/tag hint meaning "not looked up in the dictionary".
pub(crate) const NO_MATCH: i32 = i32::MIN;

/// How much of a per-thread scratch buffer is worth keeping between calls.
pub(crate) const SCRATCH_BUDGET: usize = 4 << 20;

/// Drop `buf` if it grew past `max_bytes`, so a thread that once handled a
/// huge input does not pin that memory forever.
#[inline(always)]
pub(crate) fn release_if_huge<T>(buf: &mut Vec<T>, max_bytes: usize) {
    if buf.capacity() * std::mem::size_of::<T>() > max_bytes {
        *buf = Vec::new();
    }
}

/// One step of the best segmentation of a block for the dynamic dictionary.
#[derive(Clone, Copy)]
struct DynRouteEntry {
    /// Log-probability of the rest of the block from this character.
    prob: f64,
    /// Index of the character after the chosen word.
    end: usize,
    /// The chosen word's dictionary id, `NO_MATCH` for a character not in the dictionary.
    word_id: i32,
}

#[cfg(feature = "default-dict")]
#[derive(Default)]
struct StaticRouteHeap {
    probs: Vec<MaybeUninit<f64>>,
    steps: Vec<MaybeUninit<StaticRouteStep>>,
}

#[cfg(feature = "default-dict")]
thread_local! {
    static STATIC_ROUTE_HEAP: Cell<Option<Box<StaticRouteHeap>>> = const { Cell::new(None) };
}

#[cfg(feature = "default-dict")]
struct StaticRouteScratch {
    heap: Option<Box<StaticRouteHeap>>,
}

#[cfg(feature = "default-dict")]
impl StaticRouteScratch {
    #[inline(always)]
    fn new() -> Self {
        Self { heap: None }
    }

    #[cold]
    #[inline(never)]
    fn calc_route_heap<'r>(&'r mut self, sd: &StaticDict, chars: &[u16]) -> &'r [StaticRouteStep] {
        let n = chars.len();
        let heap = self.heap.get_or_insert_with(|| {
            STATIC_ROUTE_HEAP
                .try_with(Cell::take)
                .ok()
                .flatten()
                .unwrap_or_default()
        });
        if heap.probs.len() < n + 1 {
            heap.probs.resize(n + 1, MaybeUninit::uninit());
        }
        if heap.steps.len() < n {
            heap.steps.resize(n, MaybeUninit::uninit());
        }
        // SAFETY: `heap.probs.len() > n` and `heap.steps.len() >= n`.
        unsafe { sd.calc_route_u16_slice(chars, &mut heap.probs[..=n], &mut heap.steps[..n]) }
    }
}

#[cfg(feature = "default-dict")]
impl Drop for StaticRouteScratch {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(mut heap) = self.heap.take() {
            release_if_huge(&mut heap.probs, SCRATCH_BUDGET);
            release_if_huge(&mut heap.steps, SCRATCH_BUDGET);
            let _ = STATIC_ROUTE_HEAP.try_with(|cell| cell.set(Some(heap)));
        }
    }
}

#[derive(Default)]
struct DynScratch {
    route: Vec<DynRouteEntry>,
    chars: Vec<(u32, char)>,
}

thread_local! {
    static DYN_SCRATCH: Cell<Option<Box<DynScratch>>> = const { Cell::new(None) };
}

struct DynScratchGuard(Option<Box<DynScratch>>);

impl DynScratchGuard {
    #[inline(always)]
    fn acquire() -> Self {
        Self(Some(
            DYN_SCRATCH.try_with(Cell::take).ok().flatten().unwrap_or_default(),
        ))
    }

    #[inline(always)]
    fn get_mut(&mut self) -> &mut DynScratch {
        self.0.as_deref_mut().unwrap()
    }
}

impl Drop for DynScratchGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.0.take() {
            release_if_huge(&mut scratch.route, SCRATCH_BUDGET);
            release_if_huge(&mut scratch.chars, SCRATCH_BUDGET);
            let _ = DYN_SCRATCH.try_with(|cell| cell.set(Some(scratch)));
        }
    }
}

/// Initial capacity for a result vector over `sentence`: generous for a
/// short input, so that segmenting a sentence allocates once, but bounded,
/// so that a long input with few tokens does not hand back a mostly empty
/// allocation.
#[inline(always)]
fn output_capacity(sentence: &str) -> usize {
    const MAX_INITIAL_CAPACITY: usize = 1 << 12;
    (sentence.len() / 2).min(MAX_INITIAL_CAPACITY)
}

#[inline(always)]
fn utf8_char_len(b: u8) -> usize {
    match b {
        0x00..0x80 => 1,
        0x80..0xE0 => 2,
        0xE0..0xF0 => 3,
        _ => 4,
    }
}

#[inline]
pub(crate) fn is_cjk_ext_non_bmp(cp: u32) -> bool {
    matches!(cp, 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF | 0x2F800..=0x2FA1F)
}

/// The main CJK Unified Ideographs block, tested on its own before the
/// extensions: nearly every character of ordinary text falls in it, and a
/// single range check is much cheaper than the vectorised multi-range test
/// the compiler otherwise emits.
#[cfg(any(feature = "default-dict", feature = "tfidf", feature = "textrank"))]
#[inline(always)]
pub(crate) fn is_cjk_main(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}')
}

#[cfg(feature = "default-dict")]
#[inline]
fn is_cjk(c: char) -> bool {
    is_cjk_main(c) || matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}') || is_cjk_ext_non_bmp(c as u32)
}

#[inline]
pub(crate) fn char_count(s: &str) -> usize {
    if s.len() >= 16 {
        bytecount::num_chars(s.as_bytes())
    } else {
        s.as_bytes().iter().filter(|&&b| (b as i8) >= -0x40).count()
    }
}

/// Tokenize mode.
#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizeMode {
    /// Default mode.
    Default,
    /// Search mode.
    Search,
}

/// A segmented token with character and byte offsets.
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[cfg_attr(target_family = "wasm", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Token<'a> {
    /// Word slice.
    pub word: &'a str,
    /// Unicode start position.
    pub start: usize,
    /// Unicode end position.
    pub end: usize,
    /// Byte start position.
    pub byte_start: usize,
    /// Byte end position.
    pub byte_end: usize,
}

/// A POS-tagged word with character and byte offsets.
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[cfg_attr(target_family = "wasm", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Tag<'a> {
    /// Word slice.
    pub word: &'a str,
    /// POS tag.
    pub tag: &'a str,
    /// Unicode start position.
    pub start: usize,
    /// Unicode end position.
    pub end: usize,
    /// Byte start position.
    pub byte_start: usize,
    /// Byte end position.
    pub byte_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct Record {
    freq: usize,
    /// Index into `DynamicDict::tags`.
    tag: u32,
}

#[derive(Clone)]
struct DynamicDict {
    records: Vec<Record>,
    log_freqs: Vec<f64>,
    tags: Vec<Box<str>>,
    tag_ids: FxHashMap<Box<str>, u32>,
    trie: CharTrie,
    total: usize,
    log_total: f64,
}

impl DynamicDict {
    fn empty() -> Self {
        Self {
            records: Vec::new(),
            log_freqs: Vec::new(),
            tags: Vec::new(),
            tag_ids: FxHashMap::default(),
            trie: CharTrie::new(),
            total: 0,
            log_total: 0.0f64.ln(),
        }
    }

    #[inline]
    fn set_freq(&mut self, word_id: usize, freq: usize) {
        self.records[word_id].freq = freq;
        self.log_freqs[word_id] = (freq as f64).ln();
    }

    #[inline]
    fn intern_tag(&mut self, tag: &str) -> u32 {
        if let Some(&id) = self.tag_ids.get(tag) {
            return id;
        }
        let id = self.tags.len() as u32;
        self.tags.push(tag.into());
        self.tag_ids.insert(tag.into(), id);
        id
    }

    #[inline]
    fn push_record(&mut self, word: &str, freq: usize, tag: &str) {
        let word_id = self.records.len() as i32;
        let tag = self.intern_tag(tag);
        self.records.push(Record { freq, tag });
        self.log_freqs.push((freq as f64).ln());
        self.trie.insert(word, word_id);
    }

    #[inline]
    fn load_entry(&mut self, word: &str, freq: usize, tag: &str, check_duplicates: bool) {
        if check_duplicates {
            match self.trie.get(word) {
                Some(word_id) => self.set_freq(word_id as usize, freq),
                None => self.push_record(word, freq, tag),
            }
        } else {
            self.push_record(word, freq, tag);
        }
    }

    #[inline(always)]
    fn load_line(&mut self, line: &str, line_no: usize) -> Result<(), Error> {
        let mut iter = line.split_whitespace();
        if let Some(word) = iter.next() {
            let freq = iter.next().map_or(Ok(0), |x| {
                x.parse().map_err(|e| {
                    Error::InvalidDictEntry(format!(
                        "line {line_no} `{line}` frequency {x} is not a valid integer: {e}"
                    ))
                })
            })?;
            self.load_entry(word, freq, iter.next().unwrap_or(""), true);
        }
        Ok(())
    }

    #[inline]
    fn update_log_total(&mut self) {
        self.log_total = (self.total as f64).ln();
    }

    fn finish_load(&mut self) {
        self.total = self.records.iter().map(|n| n.freq).sum();
        self.update_log_total();
    }

    #[cfg(feature = "default-dict")]
    fn load_default_dict(&mut self) {
        let dict: &str = &DEFAULT_DICT;
        let check_duplicates = !self.records.is_empty();
        let lines = bytecount::count(dict.as_bytes(), b'\n') + 1;
        let extra = lines.saturating_sub(self.records.len());
        if extra > 0 {
            self.records.reserve(extra);
            self.log_freqs.reserve(extra);
            self.trie.reserve(extra);
        }
        for line in dict.lines() {
            let mut iter = line.split_ascii_whitespace();
            let Some(word) = iter.next() else { continue };
            let freq = iter
                .next()
                .map_or(0, |x| x.parse::<usize>().expect("invalid frequency in default dict"));
            let tag = iter.next().unwrap_or("");
            self.load_entry(word, freq, tag, check_duplicates);
        }
        self.finish_load();
    }

    fn calc(&self, chars: &[(u32, char)], route: &mut Vec<DynRouteEntry>) {
        let n = chars.len();
        let end_entry = |end| DynRouteEntry {
            prob: 0.0,
            end,
            word_id: NO_MATCH,
        };
        if n + 1 > route.len() {
            route.resize(n + 1, end_entry(0));
        }
        route[n] = end_entry(n);

        let logtotal = self.log_total;
        let log1 = 0.0f64 - logtotal;
        for idx in (0..n).rev() {
            if let Some(ahead) = idx.checked_sub(trie::LOOKAHEAD) {
                self.trie.prefetch_second_step(chars, ahead);
            }
            let mut best: Option<DynRouteEntry> = None;
            self.trie.for_each_prefix_at(chars, idx, |end, word_id| {
                let log_freq = self.log_freqs[word_id as usize];
                // A word of frequency 0 is not a candidate, as in Python
                // jieba, where `del_word` sets that frequency. Its ln(0) of
                // -inf would otherwise be the only choice where no other word
                // starts, and every route through it would tie at -inf, which
                // the longest word wins.
                if log_freq == f64::NEG_INFINITY {
                    return;
                }
                let prob = log_freq - logtotal + route[end].prob;
                if best.is_none_or(|b| prob > b.prob || (prob == b.prob && end > b.end)) {
                    best = Some(DynRouteEntry { prob, end, word_id });
                }
            });
            route[idx] = best.unwrap_or(DynRouteEntry {
                prob: log1 + route[idx + 1].prob,
                end: idx + 1,
                word_id: NO_MATCH,
            });
        }
    }
}

#[derive(Clone)]
enum Dict {
    #[cfg(feature = "default-dict")]
    Static(Arc<StaticDict>),
    Dynamic(Box<DynamicDict>),
}

/// Jieba Chinese word segmenter.
#[derive(Clone)]
pub struct Jieba {
    dict: Dict,
    hmm_model: Option<HmmModel>,
}

impl fmt::Debug for Jieba {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (records_len, total) = match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => (s.records_len, s.total),
            Dict::Dynamic(d) => (d.records.len(), d.total),
        };
        f.debug_struct("Jieba")
            .field("records_len", &records_len)
            .field("total_freq", &total)
            .finish()
    }
}

#[cfg(feature = "default-dict")]
impl Default for Jieba {
    fn default() -> Self {
        Jieba::new()
    }
}

#[inline(always)]
fn tok<'a>(word: &'a str, start: usize, end: usize, byte_start: usize) -> Token<'a> {
    Token {
        word,
        start,
        end,
        byte_start,
        byte_end: byte_start + word.len(),
    }
}

#[inline(always)]
fn emit_unmatched<'a>(block: &'a str, base: usize, char_offset: &mut usize, mut emit: impl FnMut(Token<'a>)) {
    let bytes = block.as_bytes();
    let len = block.len();
    let block_byte_start = block.as_ptr() as usize - base;
    let mut i = 0;
    while i < len {
        // SAFETY: `i < len` is on a UTF-8 char boundary.
        let b = unsafe { *bytes.get_unchecked(i) };
        let is_crlf = b == b'\r' && i + 1 < len && {
            // SAFETY: `i + 1 < len` was checked above.
            unsafe { *bytes.get_unchecked(i + 1) == b'\n' }
        };
        let (clen, chars) = if is_crlf { (2, 2) } else { (utf8_char_len(b), 1) };
        let start = *char_offset;
        *char_offset = start + chars;
        // SAFETY: `i..i + clen` is a valid UTF-8 slice within `block`.
        emit(tok(
            unsafe { block.get_unchecked(i..i + clen) },
            start,
            *char_offset,
            block_byte_start + i,
        ));
        i += clen;
    }
}

#[inline(always)]
fn walk_blocks<'a, E: FnMut(Token<'a>, i32, Option<(&MatchedBlock<'a, '_>, usize)>)>(
    sentence: &'a str,
    emit: &mut E,
    mut on_matched: impl FnMut(&MatchedBlock<'a, '_>, usize, &mut usize, &mut E),
) {
    let base = sentence.as_ptr() as usize;
    let mut char_offset = 0;
    let mut buf = BlockBuf::new();
    let mut splitter = FastSplitter::<true>::new(sentence);
    while let Some(fb) = splitter.next_block(&mut buf) {
        match fb {
            FastBlock::Matched(b) => on_matched(&b, base, &mut char_offset, emit),
            FastBlock::Unmatched(block) => {
                emit_unmatched(block, base, &mut char_offset, |t| emit(t, NO_MATCH, None));
            }
        }
    }
}

impl Jieba {
    /// Create a new instance with an empty dictionary.
    pub fn empty() -> Self {
        Jieba {
            dict: Dict::Dynamic(Box::new(DynamicDict::empty())),
            hmm_model: None,
        }
    }

    /// Create a new instance with the embedded default dictionary (`default-dict` feature).
    #[cfg(feature = "default-dict")]
    pub fn new() -> Self {
        Jieba {
            dict: Dict::Static(Arc::clone(default_static_dict())),
            hmm_model: None,
        }
    }

    /// Create a new instance loaded from `dict`.
    pub fn with_dict<R: BufRead>(dict: &mut R) -> Result<Self, Error> {
        let mut instance = Self::empty();
        instance.load_dict(dict)?;
        Ok(instance)
    }

    fn dynamic_mut(&mut self) -> &mut DynamicDict {
        #[cfg(feature = "default-dict")]
        if matches!(self.dict, Dict::Static(_)) {
            let mut d = Box::new(DynamicDict::empty());
            d.load_default_dict();
            self.dict = Dict::Dynamic(d);
        }
        match &mut self.dict {
            Dict::Dynamic(d) => d,
            #[cfg(feature = "default-dict")]
            Dict::Static(_) => unreachable!(),
        }
    }

    /// Load the embedded default dictionary (`default-dict` feature).
    ///
    /// ```
    /// use jieba_rs::Jieba;
    /// let mut instance = Jieba::empty();
    /// instance.load_default_dict();
    /// assert!(instance.has_word("我们"));
    /// ```
    #[cfg(feature = "default-dict")]
    pub fn load_default_dict(&mut self) {
        match &self.dict {
            Dict::Static(_) => return,
            Dict::Dynamic(d) if d.records.is_empty() => {
                self.dict = Dict::Static(Arc::clone(default_static_dict()));
                return;
            }
            _ => {}
        }
        self.dynamic_mut().load_default_dict();
    }

    /// Set a custom HMM model for out-of-vocabulary segmentation.
    ///
    /// ```no_run
    /// # #[cfg(feature = "default-dict")] {
    /// use std::{fs::File, io::BufReader};
    /// use jieba_rs::{HmmModel, Jieba};
    /// let mut jieba = Jieba::new();
    /// jieba.set_hmm_model(HmmModel::load(&mut BufReader::new(File::open("my_hmm.model").unwrap())).unwrap());
    /// # }
    /// ```
    pub fn set_hmm_model(&mut self, model: HmmModel) {
        self.hmm_model = Some(model);
    }

    /// Clear all dictionary entries.
    ///
    /// ```
    /// # #[cfg(feature = "default-dict")] {
    /// use jieba_rs::Jieba;
    /// let mut instance = Jieba::new();
    /// instance.clear();
    /// assert!(!instance.has_word("我们"));
    /// # }
    /// ```
    pub fn clear(&mut self) {
        self.dict = Dict::Dynamic(Box::new(DynamicDict::empty()));
    }

    /// Add `word` to the dictionary (using `suggest_freq` if `freq` is `None`), returning its frequency.
    pub fn add_word(&mut self, word: &str, freq: Option<usize>, tag: Option<&str>) -> usize {
        if word.is_empty() {
            return 0;
        }
        let freq = freq.unwrap_or_else(|| self.suggest_freq(word));
        let tag = tag.unwrap_or("");
        let d = self.dynamic_mut();
        match d.trie.get(word) {
            Some(word_id) => {
                let old_freq = d.records[word_id as usize].freq;
                d.set_freq(word_id as usize, freq);
                d.total = d.total + freq - old_freq;
            }
            None => {
                d.push_record(word, freq, tag);
                d.total += freq;
            }
        }
        d.update_log_total();
        freq
    }

    /// Return whether `word` exists in the dictionary.
    pub fn has_word(&self, word: &str) -> bool {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.get_str(word).is_some(),
            Dict::Dynamic(d) => d.trie.get(word).is_some(),
        }
    }

    /// Merge dictionary entries from `dict` into the current dictionary.
    pub fn load_dict<R: BufRead>(&mut self, dict: &mut R) -> Result<(), Error> {
        let d = self.dynamic_mut();
        let mut buf = String::new();
        let mut line_no = 0;
        while dict.read_line(&mut buf)? > 0 {
            line_no += 1;
            d.load_line(&buf, line_no)?;
            buf.clear();
        }
        d.finish_load();
        Ok(())
    }

    fn get_word_freq(&self, word: &str, default: usize) -> usize {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s
                .get_str(word)
                .map_or(default, |(lp, _)| (lp + s.log_total).exp().round() as usize),
            Dict::Dynamic(d) => d.trie.get(word).map_or(default, |id| d.records[id as usize].freq),
        }
    }

    /// Suggest a word frequency to force `segment` to be joined or split.
    pub fn suggest_freq(&self, segment: &str) -> usize {
        let logtotal = match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.log_total,
            Dict::Dynamic(d) => d.log_total,
        };
        let logfreq = self
            .cut(segment, false)
            .iter()
            .fold(0f64, |f, t| f + (self.get_word_freq(t.word, 1) as f64).ln() - logtotal);
        std::cmp::max((logfreq + logtotal).exp() as usize + 1, self.get_word_freq(segment, 1))
    }

    #[inline(always)]
    fn make_token<'a>(word: &'a str, base: usize, char_offset: &mut usize, count: usize) -> Token<'a> {
        let start = *char_offset;
        *char_offset = start + count;
        tok(word, start, *char_offset, word.as_ptr() as usize - base)
    }

    #[inline(always)]
    fn hmm_cut<'a>(
        &self,
        b: &MatchedBlock<'a, '_>,
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
    ) {
        let mut pos = x;
        let mut sink = |w: &'a str, count: usize| {
            words(w, NO_MATCH, count, pos);
            pos += count;
        };
        match &self.hmm_model {
            Some(m) => hmm::cut_block(b, x, y, &mut sink, m),
            None => hmm::cut_block(b, x, y, &mut sink, &hmm::BuiltinHmm),
        }
    }

    #[inline(always)]
    fn emit_steps<'a, const HMM: bool>(
        &self,
        b: &MatchedBlock<'a, '_>,
        byte_at: impl Fn(usize) -> usize,
        step_at: impl Fn(usize) -> (usize, i32),
        in_dict: impl Fn(usize, usize) -> bool,
        sink: &mut impl FnMut(&'a str, i32, usize, usize),
    ) {
        let n = b.chars.len();
        let slice = |x, y| {
            // SAFETY: `byte_at(x)..byte_at(y)` is a valid char-boundary range inside `b.text`.
            unsafe { b.text.get_unchecked(byte_at(x)..byte_at(y)) }
        };
        if !HMM && !b.has_ascii {
            let mut x = 0;
            while x < n {
                let (len, hint) = step_at(x);
                sink(slice(x, x + len), hint, len, x);
                x += len;
            }
            return;
        }
        let (mut x, mut left) = (0, None);
        while x < n {
            let (len, hint) = step_at(x);
            if len == 1
                && (HMM || {
                    // SAFETY: `x < n == b.chars.len()`.
                    let c = unsafe { *b.chars.get_unchecked(x) };
                    c < 128 && (c as u8).is_ascii_alphanumeric()
                })
            {
                left.get_or_insert(x);
                x += 1;
                if x < n {
                    continue;
                }
            }
            if let Some(s) = left.take() {
                if !HMM || x - s == 1 {
                    sink(slice(s, x), if x - s == 1 { step_at(s).1 } else { NO_MATCH }, x - s, s);
                } else if !in_dict(s, x) {
                    self.hmm_cut(b, s, x, sink);
                } else {
                    (s..x).for_each(|p| sink(slice(p, p + 1), step_at(p).1, 1, p));
                }
                if x == n {
                    break;
                }
            }
            sink(slice(x, x + len), hint, len, x);
            x += len;
        }
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    fn cut_static_loop<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        sentence: &'a str,
        emit: &mut impl FnMut(Token<'a>, i32, Option<(&MatchedBlock<'a, '_>, usize)>),
    ) {
        let mut stack_probs = [MaybeUninit::<f64>::uninit(); BLOCK_STACK_CAP + 1];
        let mut stack_steps = [MaybeUninit::<StaticRouteStep>::uninit(); BLOCK_STACK_CAP];
        let mut route_scratch = StaticRouteScratch::new();
        walk_blocks(sentence, emit, |b, base, char_offset, emit| {
            let n = b.chars.len();
            let steps = if n <= BLOCK_STACK_CAP {
                // SAFETY: `n <= BLOCK_STACK_CAP`, so stack slices have lengths `n + 1` and `n`.
                unsafe { sd.calc_route_u16_slice(b.chars, &mut stack_probs[..=n], &mut stack_steps[..n]) }
            } else {
                route_scratch.calc_route_heap(sd, b.chars)
            };
            let step_at = |x: usize| {
                // SAFETY: `x < n == steps.len()`.
                let s = unsafe { *steps.get_unchecked(x) };
                let t = s.tag_id();
                (s.len(), if t == NO_TAG { NO_MATCH } else { t as i32 })
            };
            let in_dict = |x, y| sd.get_u16_iter(b.chars[x..y].iter().copied()).is_some();
            let mut sink = |w: &'a str, hint: i32, c: usize, start: usize| {
                emit(Self::make_token(w, base, char_offset, c), hint, Some((b, start)));
            };
            if b.offsets.is_empty() {
                self.emit_steps::<HMM>(b, |k| k * 3, step_at, in_dict, &mut sink);
            } else {
                // SAFETY: `b.offsets.len() == n + 1` and `k <= n`.
                let at = |k| unsafe { *b.offsets.get_unchecked(k) as usize };
                self.emit_steps::<HMM>(b, at, step_at, in_dict, &mut sink);
            }
        });
    }

    #[inline(never)]
    fn cut_each_dyn_nonempty<'a>(
        &self,
        dd: &DynamicDict,
        sentence: &'a str,
        hmm: bool,
        mut emit: impl FnMut(Token<'a>, i32, Option<(&MatchedBlock<'a, '_>, usize)>),
    ) {
        let mut guard = DynScratchGuard::acquire();
        let scratch = guard.get_mut();
        walk_blocks(sentence, &mut emit, |b, base, char_offset, emit| {
            scratch.chars.clear();
            scratch.chars.extend(b.text.char_indices().map(|(o, c)| (o as u32, c)));
            dd.calc(&scratch.chars, &mut scratch.route);
            let route = &scratch.route;
            let step_at = |x: usize| (route[x].end - x, route[x].word_id);
            let in_dict = |x, y| dd.trie.get(b.slice(x, y)).is_some();
            let mut sink = |w: &'a str, hint: i32, c: usize, start: usize| {
                emit(Self::make_token(w, base, char_offset, c), hint, Some((b, start)));
            };
            if hmm {
                self.emit_steps::<true>(b, |k| b.byte_at(k), step_at, in_dict, &mut sink);
            } else {
                self.emit_steps::<false>(b, |k| b.byte_at(k), step_at, in_dict, &mut sink);
            }
        });
    }

    #[inline(always)]
    pub(crate) fn cut_each<'a>(
        &self,
        sentence: &'a str,
        hmm: bool,
        mut emit: impl FnMut(Token<'a>, i32, Option<(&MatchedBlock<'a, '_>, usize)>),
    ) {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) if hmm => self.cut_static_loop::<true>(sd, sentence, &mut emit),
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => self.cut_static_loop::<false>(sd, sentence, &mut emit),
            Dict::Dynamic(dd) if dd.records.is_empty() && hmm => {
                walk_blocks(sentence, &mut emit, |b, base, char_offset, emit| {
                    let mut sink = |w: &'a str, hint: i32, c: usize, start: usize| {
                        emit(Self::make_token(w, base, char_offset, c), hint, Some((b, start)));
                    };
                    if b.chars.len() == 1 {
                        sink(b.text, NO_MATCH, 1, 0);
                    } else {
                        self.hmm_cut(b, 0, b.chars.len(), &mut sink);
                    }
                })
            }
            Dict::Dynamic(dd) => self.cut_each_dyn_nonempty(dd, sentence, hmm, emit),
        }
    }

    /// Cut `sentence` into tokens (enabling HMM for unknown words when `hmm` is `true`).
    #[inline]
    pub fn cut<'a>(&self, sentence: &'a str, hmm: bool) -> Vec<Token<'a>> {
        let mut tokens = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |token, _, _| tokens.push(token));
        tokens
    }

    #[cold]
    #[inline(never)]
    fn cut_all_dyn_block(
        dd: &DynamicDict,
        b: &MatchedBlock<'_, '_>,
        push: &mut impl FnMut(usize, usize, usize, usize),
    ) {
        let mut guard = DynScratchGuard::acquire();
        let chars = &mut guard.get_mut().chars;
        chars.clear();
        chars.extend(b.text.char_indices().map(|(o, c)| (o as u32, c)));
        dd.trie.for_each_prefix_at_every_char(chars, |i, e, _| {
            push(i, e, b.byte_at(i), b.byte_at(e));
        });
    }

    /// Cut `sentence`, returning all possible dictionary words.
    pub fn cut_all<'a>(&self, sentence: &'a str) -> Vec<Token<'a>> {
        let base = sentence.as_ptr() as usize;
        let mut char_offset = 0;
        let mut buf = BlockBuf::new();
        let mut tokens = Vec::with_capacity(output_capacity(sentence));
        let mut splitter = FastSplitter::<false>::new(sentence);
        let is_skip = |c: u8| !c.is_ascii_alphanumeric() && !matches!(c, b'+' | b'#' | b'\n');

        while let Some(fb) = splitter.next_block(&mut buf) {
            match fb {
                FastBlock::Matched(b) => {
                    let block_byte_start = b.text.as_ptr() as usize - base;
                    let char_start = char_offset;
                    char_offset += b.chars.len();
                    let mut push = |i: usize, e: usize, r0: usize, r1: usize| {
                        // SAFETY: `r0..r1` is a valid char-boundary range inside `b.text`.
                        tokens.push(tok(
                            unsafe { b.text.get_unchecked(r0..r1) },
                            char_start + i,
                            char_start + e,
                            block_byte_start + r0,
                        ));
                    };
                    match &self.dict {
                        #[cfg(feature = "default-dict")]
                        Dict::Static(sd) if b.offsets.is_empty() => {
                            sd.for_each_prefix_u16(b.chars, |i, e| push(i, e, i * 3, e * 3))
                        }
                        #[cfg(feature = "default-dict")]
                        Dict::Static(sd) => sd.for_each_prefix_u16(b.chars, |i, e| {
                            push(i, e, b.offsets[i] as usize, b.offsets[e] as usize)
                        }),
                        Dict::Dynamic(dd) => Self::cut_all_dyn_block(dd, &b, &mut push),
                    }
                }
                FastBlock::Unmatched(block) => {
                    let bytes = block.as_bytes();
                    let len = block.len();
                    let block_byte_start = block.as_ptr() as usize - base;
                    let mut i = 0;
                    while i < len {
                        // SAFETY: `i < len` is on a UTF-8 char boundary.
                        let b0 = unsafe { *bytes.get_unchecked(i) };
                        let sb = i;
                        let count = if b0 < 0x80 && !is_skip(b0) {
                            // SAFETY: loop guards `i < len`.
                            while i < len && !is_skip(unsafe { *bytes.get_unchecked(i) }) {
                                i += 1;
                            }
                            i - sb
                        } else {
                            i += utf8_char_len(b0);
                            1
                        };
                        let start = char_offset;
                        char_offset = start + count;
                        // SAFETY: `sb..i` is a valid UTF-8 slice within `block`.
                        tokens.push(tok(
                            unsafe { block.get_unchecked(sb..i) },
                            start,
                            char_offset,
                            block_byte_start + sb,
                        ));
                    }
                }
            }
        }
        tokens
    }

    #[inline(never)]
    fn emit_search_token<'a>(&self, token: Token<'a>, b: &MatchedBlock<'a, '_>, x: usize, out: &mut Vec<Token<'a>>) {
        if b.has_ascii && token.word.as_bytes().iter().any(|&c| hmm::is_skip_connector(c)) {
            let mut off = 0;
            for part in token.word.split(['.', '_', '-']) {
                if part.len() >= 2 && part.bytes().any(|c| c.is_ascii_alphabetic()) {
                    let s = token.start + char_count(&token.word[..off]);
                    out.push(tok(part, s, s + char_count(part), token.byte_start + off));
                }
                off += part.len() + 1;
            }
        }

        let n = token.end - token.start;
        if n <= 2 {
            return out.push(token);
        }
        let mut push_gram = |i: usize, len: usize| {
            let gram = b.slice(x + i, x + i + len);
            let bs = token.byte_start + (gram.as_ptr() as usize - token.word.as_ptr() as usize);
            out.push(tok(gram, token.start + i, token.start + i + len, bs));
        };

        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => {
                let (sub, mut d2_cache) = (&b.chars[x..x + n], [None::<D2Slot>; 16]);
                for i in 0..n - 1 {
                    let v2 = sd.lookup_d2(sub[i], sub[i + 1]);
                    if i < 16 {
                        d2_cache[i] = v2;
                    }
                    if v2.is_some_and(D2Slot::is_word) {
                        push_gram(i, 2);
                    }
                }
                if n > 3 {
                    for i in 0..n - 2 {
                        let v2 = d2_cache
                            .get(i)
                            .copied()
                            .unwrap_or_else(|| sd.lookup_d2(sub[i], sub[i + 1]));
                        if let Some(v) = v2
                            && v.d2_node() != 0
                            && v.filter_matches(sub[i + 2])
                        {
                            // SAFETY: non-zero `v.d2_node()` came from `sd`.
                            let found = unsafe { sd.lookup_d3(v.d2_node(), sub[i + 2]) };
                            if found.is_some_and(static_dict::D3Val::is_word) {
                                push_gram(i, 3);
                            }
                        }
                    }
                }
            }
            Dict::Dynamic(dd) if !dd.records.is_empty() => {
                for len in [2, 3] {
                    for i in 0..if n > len { n + 1 - len } else { 0 } {
                        if dd.trie.get(b.slice(x + i, x + i + len)).is_some() {
                            push_gram(i, len);
                        }
                    }
                }
            }
            Dict::Dynamic(_) => {}
        }
        out.push(token);
    }

    /// Cut `sentence` in search mode (also emitting shorter dictionary sub-words).
    #[inline]
    pub fn cut_for_search<'a>(&self, sentence: &'a str, hmm: bool) -> Vec<Token<'a>> {
        let mut out = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |token, _, block| {
            if let Some((b, x)) = block
                && (b.has_ascii || token.end - token.start > 2)
            {
                self.emit_search_token(token, b, x, &mut out);
                return;
            }
            out.push(token);
        });
        out
    }

    /// Tokenize `sentence` in `Default` or `Search` mode.
    #[inline]
    pub fn tokenize<'a>(&self, sentence: &'a str, mode: TokenizeMode, hmm: bool) -> Vec<Token<'a>> {
        match mode {
            TokenizeMode::Default => self.cut(sentence, hmm),
            TokenizeMode::Search => self.cut_for_search(sentence, hmm),
        }
    }

    /// Segment and POS-tag `sentence`.
    pub fn tag<'a>(&'a self, sentence: &'a str, hmm: bool) -> Vec<Tag<'a>> {
        let mut tags = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |t, hint, block| {
            tags.push(Tag {
                word: t.word,
                tag: self.resolve_tag(t.word, hint, block.is_none()),
                start: t.start,
                end: t.end,
                byte_start: t.byte_start,
                byte_end: t.byte_end,
            });
        });
        tags
    }

    #[inline(always)]
    pub(crate) fn resolve_tag<'a>(
        &'a self,
        word: &str,
        hint: i32,
        #[cfg_attr(not(feature = "default-dict"), allow(unused_variables))] is_unmatched: bool,
    ) -> &'a str {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => {
                if hint != NO_MATCH {
                    &sd.tags[hint as usize]
                } else if is_unmatched {
                    "x"
                } else {
                    sd.get_str(word)
                        .map_or_else(|| self.guess_tag(word), |(_, tid)| &sd.tags[tid as usize])
                }
            }
            Dict::Dynamic(dd) => (hint != NO_MATCH)
                .then_some(hint)
                .or_else(|| dd.trie.get(word))
                .map_or_else(
                    || self.guess_tag(word),
                    |i| &dd.tags[dd.records[i as usize].tag as usize],
                ),
        }
    }

    fn guess_tag(&self, word: &str) -> &'static str {
        let mut eng = 0usize;
        let mut digits = 0usize;
        for &b in word.as_bytes() {
            if b.is_ascii_alphanumeric() {
                eng += 1;
                digits += usize::from(b.is_ascii_digit());
            }
        }
        if eng > 0 {
            return if eng == digits { "m" } else { "eng" };
        }
        #[cfg(feature = "default-dict")]
        if !word.is_ascii() && word.chars().any(is_cjk) {
            return posseg::guess_tag(word);
        }
        "x"
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "default-dict")]
    use super::TokenizeMode;
    use super::{BlockBuf, FastBlock, FastSplitter, Jieba};
    use expect_test::expect;
    use std::io::BufReader;

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_init_with_default_dict() {
        let _ = Jieba::new();
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_has_word() {
        let jieba = Jieba::new();
        assert!(jieba.has_word("中国"));
        assert!(jieba.has_word("开源"));
        assert!(!jieba.has_word("不存在的词"));
    }

    #[test]
    fn test_split_matches() {
        let mut buf = BlockBuf::new();
        let mut splitter =
            FastSplitter::<true>::new("👪 PS: 我觉得开源有一个好处，就是能够敦促自己不断改进 👪，避免敞帚自珍");
        while let Some(state) = splitter.next_block(&mut buf) {
            let block = match state {
                FastBlock::Matched(b) => b.text,
                FastBlock::Unmatched(s) => s,
            };
            assert!(!block.is_empty());
        }
    }

    #[test]
    fn test_split_matches_against_unicode_sip() {
        let mut buf = BlockBuf::new();
        let mut splitter = FastSplitter::<true>::new("讥䶯䶰䶱䶲䶳䶴䶵𦡦");
        let mut result = Vec::new();
        while let Some(state) = splitter.next_block(&mut buf) {
            result.push(match state {
                FastBlock::Matched(b) => b.text,
                FastBlock::Unmatched(s) => s,
            });
        }
        expect![[r#"["讥䶯䶰䶱䶲䶳䶴䶵𦡦"]"#]].assert_eq(&format!("{:?}", result));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_all_skip_single_char() {
        let jieba = Jieba::new();
        let words: Vec<&str> = jieba.cut_all("a！！b").iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["a", "！", "！", "b"]);
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_default_crlf_and_whitespace() {
        let jieba = Jieba::new();
        let words: Vec<&str> = jieba.cut("x\r\n\ty", false).iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["x", "\r\n", "\t", "y"]);
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_all() {
        let jieba = Jieba::new();
        let tokens = jieba.cut_all("abc网球拍卖会def");
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["abc", "网", "网球", "网球拍", "球", "球拍", "拍", "拍卖", "拍卖会", "卖", "会", "def"]"#]]
            .assert_eq(&format!("{:?}", words));

        // The cut_all from the python de-facto implementation is loosely defined,
        // And the answer "我, 来到, 北京, 清华, 清华大学, 华大, 大学" from the python implementation looks weird since it drops the single character word even though it is part of the DAG candidates.
        // For example, it includes "华大" but it doesn't include "清" and "学"
        let tokens = jieba.cut_all("我来到北京清华大学");
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["我", "来", "来到", "到", "北", "北京", "京", "清", "清华", "清华大学", "华", "华大", "大", "大学", "学"]"#]]
            .assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_no_hmm() {
        let jieba = Jieba::new();
        let tokens = jieba.cut("abc网球拍卖会def", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["abc", "网球", "拍卖会", "def"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_no_hmm1() {
        let jieba = Jieba::new();
        let tokens = jieba.cut("abc网球拍卖会def！！？\r\n\t", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["abc", "网球", "拍卖会", "def", "！", "！", "？", "\r\n", "\t"]"#]]
            .assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_with_hmm() {
        let jieba = Jieba::new();
        let tokens = jieba.cut("我们中出了一个叛徒", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["我们", "中", "出", "了", "一个", "叛徒"]"#]].assert_eq(&format!("{:?}", words));
        let tokens = jieba.cut("我们中出了一个叛徒", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["我们", "中出", "了", "一个", "叛徒"]"#]].assert_eq(&format!("{:?}", words));
        let tokens = jieba.cut("我们中出了一个叛徒👪", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["我们", "中出", "了", "一个", "叛徒", "👪"]"#]].assert_eq(&format!("{:?}", words));

        let tokens = jieba.cut("我来到北京清华大学", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["我", "来到", "北京", "清华大学"]"#]].assert_eq(&format!("{:?}", words));

        let tokens = jieba.cut("他来到了网易杭研大厦", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["他", "来到", "了", "网易", "杭研", "大厦"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_weicheng() {
        static WEICHENG_TXT: &str = include_str!("../../examples/weicheng/src/weicheng.txt");
        let jieba = Jieba::new();
        for line in WEICHENG_TXT.split('\n') {
            let _ = jieba.cut(line, true);
        }
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_for_search() {
        let jieba = Jieba::new();
        let tokens = jieba.cut_for_search("南京市长江大桥", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["南京", "京市", "南京市", "长江", "大桥", "长江大桥"]"#]].assert_eq(&format!("{:?}", words));

        let tokens = jieba.cut_for_search("小明硕士毕业于中国科学院计算所，后在日本京都大学深造", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();

        // The python implementation silently filtered "，". but we include it here in the output
        // to let the library user to decide their own filtering strategy
        expect![[r#"["小明", "硕士", "毕业", "于", "中国", "科学", "学院", "科学院", "中国科学院", "计算", "计算所", "，", "后", "在", "日本", "京都", "大学", "日本京都大学", "深造"]"#]]
            .assert_eq(&format!("{:?}", words));
    }

    /// Search mode offers a compound's parts as well as the whole, and that now
    /// covers alphanumeric compounds too: keeping `well-known` together in
    /// `cut` would otherwise cost the recall its parts used to provide.
    ///
    /// Parts are only worth offering when they could be searched on their own,
    /// so a purely numeric fragment of a version number (the `6` of `3.6.3`)
    /// and a single character are left out.
    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_for_search_offers_parts_of_alphanumeric_compounds() {
        let jieba = Jieba::new();
        let mut got = Vec::new();
        for sentence in [
            "well-known",
            "state-of-the-art",
            "www.example.com",
            "ISU-CNS24093",
            "E4850B-I",
            "OPENSSL_1_1_1",
            "3.6.3",
            "01.01.00070",
            "3.14",
            "50%",
        ] {
            let words: Vec<&str> = jieba.cut_for_search(sentence, true).iter().map(|t| t.word).collect();
            got.push(format!("{} -> {:?}", sentence, words));
        }
        expect![[r#"
            well-known -> ["well", "known", "well-known"]
            state-of-the-art -> ["state", "of", "the", "art", "state-of-the-art"]
            www.example.com -> ["www", "example", "com", "www.example.com"]
            ISU-CNS24093 -> ["ISU", "CNS24093", "ISU-CNS24093"]
            E4850B-I -> ["E4850B", "E4850B-I"]
            OPENSSL_1_1_1 -> ["OPENSSL", "OPENSSL_1_1_1"]
            3.6.3 -> ["3.6.3"]
            01.01.00070 -> ["01.01.00070"]
            3.14 -> ["3.14"]
            50% -> ["50%"]"#]]
        .assert_eq(&got.join("\n"));
    }

    /// An offered part must address itself in the original text, so a caller can
    /// highlight what it matched.
    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_for_search_part_offsets() {
        let jieba = Jieba::new();
        let sentence = "版本WES-5.4.5发布";
        let part = jieba
            .cut_for_search(sentence, true)
            .into_iter()
            .find(|t| t.word == "WES")
            .expect("the leading part is offered");
        assert_eq!(&sentence[part.byte_start..part.byte_end], "WES");
        assert_eq!(
            sentence
                .chars()
                .skip(part.start)
                .take(part.end - part.start)
                .collect::<String>(),
            "WES"
        );
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_tag() {
        let jieba = Jieba::new();
        let tags = jieba.tag(
            "我是拖拉机学院手扶拖拉机专业的。不用多久，我就会升职加薪，当上CEO，走上人生巅峰。",
            true,
        );
        expect![[r#"
            [
                Tag {
                    word: "我",
                    tag: "r",
                    start: 0,
                    end: 1,
                    byte_start: 0,
                    byte_end: 3,
                },
                Tag {
                    word: "是",
                    tag: "v",
                    start: 1,
                    end: 2,
                    byte_start: 3,
                    byte_end: 6,
                },
                Tag {
                    word: "拖拉机",
                    tag: "n",
                    start: 2,
                    end: 5,
                    byte_start: 6,
                    byte_end: 15,
                },
                Tag {
                    word: "学院",
                    tag: "n",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Tag {
                    word: "手扶拖拉机",
                    tag: "n",
                    start: 7,
                    end: 12,
                    byte_start: 21,
                    byte_end: 36,
                },
                Tag {
                    word: "专业",
                    tag: "n",
                    start: 12,
                    end: 14,
                    byte_start: 36,
                    byte_end: 42,
                },
                Tag {
                    word: "的",
                    tag: "uj",
                    start: 14,
                    end: 15,
                    byte_start: 42,
                    byte_end: 45,
                },
                Tag {
                    word: "。",
                    tag: "x",
                    start: 15,
                    end: 16,
                    byte_start: 45,
                    byte_end: 48,
                },
                Tag {
                    word: "不用",
                    tag: "v",
                    start: 16,
                    end: 18,
                    byte_start: 48,
                    byte_end: 54,
                },
                Tag {
                    word: "多久",
                    tag: "m",
                    start: 18,
                    end: 20,
                    byte_start: 54,
                    byte_end: 60,
                },
                Tag {
                    word: "，",
                    tag: "x",
                    start: 20,
                    end: 21,
                    byte_start: 60,
                    byte_end: 63,
                },
                Tag {
                    word: "我",
                    tag: "r",
                    start: 21,
                    end: 22,
                    byte_start: 63,
                    byte_end: 66,
                },
                Tag {
                    word: "就",
                    tag: "d",
                    start: 22,
                    end: 23,
                    byte_start: 66,
                    byte_end: 69,
                },
                Tag {
                    word: "会",
                    tag: "v",
                    start: 23,
                    end: 24,
                    byte_start: 69,
                    byte_end: 72,
                },
                Tag {
                    word: "升职",
                    tag: "v",
                    start: 24,
                    end: 26,
                    byte_start: 72,
                    byte_end: 78,
                },
                Tag {
                    word: "加薪",
                    tag: "nr",
                    start: 26,
                    end: 28,
                    byte_start: 78,
                    byte_end: 84,
                },
                Tag {
                    word: "，",
                    tag: "x",
                    start: 28,
                    end: 29,
                    byte_start: 84,
                    byte_end: 87,
                },
                Tag {
                    word: "当上",
                    tag: "t",
                    start: 29,
                    end: 31,
                    byte_start: 87,
                    byte_end: 93,
                },
                Tag {
                    word: "CEO",
                    tag: "eng",
                    start: 31,
                    end: 34,
                    byte_start: 93,
                    byte_end: 96,
                },
                Tag {
                    word: "，",
                    tag: "x",
                    start: 34,
                    end: 35,
                    byte_start: 96,
                    byte_end: 99,
                },
                Tag {
                    word: "走上",
                    tag: "v",
                    start: 35,
                    end: 37,
                    byte_start: 99,
                    byte_end: 105,
                },
                Tag {
                    word: "人生",
                    tag: "n",
                    start: 37,
                    end: 39,
                    byte_start: 105,
                    byte_end: 111,
                },
                Tag {
                    word: "巅峰",
                    tag: "n",
                    start: 39,
                    end: 41,
                    byte_start: 111,
                    byte_end: 117,
                },
                Tag {
                    word: "。",
                    tag: "x",
                    start: 41,
                    end: 42,
                    byte_start: 117,
                    byte_end: 120,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tags));

        let tags = jieba.tag("今天纽约的天气真好啊，京华大酒店的张尧经理吃了一只北京烤鸭。", true);
        expect![[r#"
            [
                Tag {
                    word: "今天",
                    tag: "t",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Tag {
                    word: "纽约",
                    tag: "ns",
                    start: 2,
                    end: 4,
                    byte_start: 6,
                    byte_end: 12,
                },
                Tag {
                    word: "的",
                    tag: "uj",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Tag {
                    word: "天气",
                    tag: "n",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Tag {
                    word: "真好",
                    tag: "d",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
                Tag {
                    word: "啊",
                    tag: "zg",
                    start: 9,
                    end: 10,
                    byte_start: 27,
                    byte_end: 30,
                },
                Tag {
                    word: "，",
                    tag: "x",
                    start: 10,
                    end: 11,
                    byte_start: 30,
                    byte_end: 33,
                },
                Tag {
                    word: "京华",
                    tag: "nz",
                    start: 11,
                    end: 13,
                    byte_start: 33,
                    byte_end: 39,
                },
                Tag {
                    word: "大酒店",
                    tag: "n",
                    start: 13,
                    end: 16,
                    byte_start: 39,
                    byte_end: 48,
                },
                Tag {
                    word: "的",
                    tag: "uj",
                    start: 16,
                    end: 17,
                    byte_start: 48,
                    byte_end: 51,
                },
                Tag {
                    word: "张尧",
                    tag: "nr",
                    start: 17,
                    end: 19,
                    byte_start: 51,
                    byte_end: 57,
                },
                Tag {
                    word: "经理",
                    tag: "n",
                    start: 19,
                    end: 21,
                    byte_start: 57,
                    byte_end: 63,
                },
                Tag {
                    word: "吃",
                    tag: "v",
                    start: 21,
                    end: 22,
                    byte_start: 63,
                    byte_end: 66,
                },
                Tag {
                    word: "了",
                    tag: "ul",
                    start: 22,
                    end: 23,
                    byte_start: 66,
                    byte_end: 69,
                },
                Tag {
                    word: "一只",
                    tag: "m",
                    start: 23,
                    end: 25,
                    byte_start: 69,
                    byte_end: 75,
                },
                Tag {
                    word: "北京烤鸭",
                    tag: "n",
                    start: 25,
                    end: 29,
                    byte_start: 75,
                    byte_end: 87,
                },
                Tag {
                    word: "。",
                    tag: "x",
                    start: 29,
                    end: 30,
                    byte_start: 87,
                    byte_end: 90,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tags));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_tokenize() {
        let jieba = Jieba::new();
        let tokens = jieba.tokenize("南京市长江大桥", TokenizeMode::Default, false);
        expect![[r#"
            [
                Token {
                    word: "南京市",
                    start: 0,
                    end: 3,
                    byte_start: 0,
                    byte_end: 9,
                },
                Token {
                    word: "长江大桥",
                    start: 3,
                    end: 7,
                    byte_start: 9,
                    byte_end: 21,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));

        let tokens = jieba.tokenize("南京市长江大桥", TokenizeMode::Search, false);
        expect![[r#"
            [
                Token {
                    word: "南京",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "京市",
                    start: 1,
                    end: 3,
                    byte_start: 3,
                    byte_end: 9,
                },
                Token {
                    word: "南京市",
                    start: 0,
                    end: 3,
                    byte_start: 0,
                    byte_end: 9,
                },
                Token {
                    word: "长江",
                    start: 3,
                    end: 5,
                    byte_start: 9,
                    byte_end: 15,
                },
                Token {
                    word: "大桥",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "长江大桥",
                    start: 3,
                    end: 7,
                    byte_start: 9,
                    byte_end: 21,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));

        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, false);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中",
                    start: 2,
                    end: 3,
                    byte_start: 6,
                    byte_end: 9,
                },
                Token {
                    word: "出",
                    start: 3,
                    end: 4,
                    byte_start: 9,
                    byte_end: 12,
                },
                Token {
                    word: "了",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, true);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中出",
                    start: 2,
                    end: 4,
                    byte_start: 6,
                    byte_end: 12,
                },
                Token {
                    word: "了",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));

        let tokens = jieba.tokenize("永和服装饰品有限公司", TokenizeMode::Default, true);
        expect![[r#"
            [
                Token {
                    word: "永和",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "服装",
                    start: 2,
                    end: 4,
                    byte_start: 6,
                    byte_end: 12,
                },
                Token {
                    word: "饰品",
                    start: 4,
                    end: 6,
                    byte_start: 12,
                    byte_end: 18,
                },
                Token {
                    word: "有限公司",
                    start: 6,
                    end: 10,
                    byte_start: 18,
                    byte_end: 30,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_userdict() {
        let mut jieba = Jieba::new();
        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, false);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中",
                    start: 2,
                    end: 3,
                    byte_start: 6,
                    byte_end: 9,
                },
                Token {
                    word: "出",
                    start: 3,
                    end: 4,
                    byte_start: 9,
                    byte_end: 12,
                },
                Token {
                    word: "了",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
        let userdict = "中出 10000";
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, false);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中出",
                    start: 2,
                    end: 4,
                    byte_start: 6,
                    byte_end: 12,
                },
                Token {
                    word: "了",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_userdict_hmm() {
        let mut jieba = Jieba::new();
        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, true);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中出",
                    start: 2,
                    end: 4,
                    byte_start: 6,
                    byte_end: 12,
                },
                Token {
                    word: "了",
                    start: 4,
                    end: 5,
                    byte_start: 12,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
        let userdict = "出了 10000";
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        let tokens = jieba.tokenize("我们中出了一个叛徒", TokenizeMode::Default, true);
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中",
                    start: 2,
                    end: 3,
                    byte_start: 6,
                    byte_end: 9,
                },
                Token {
                    word: "出了",
                    start: 3,
                    end: 5,
                    byte_start: 9,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
        expect![[r#"
            [
                Token {
                    word: "我们",
                    start: 0,
                    end: 2,
                    byte_start: 0,
                    byte_end: 6,
                },
                Token {
                    word: "中",
                    start: 2,
                    end: 3,
                    byte_start: 6,
                    byte_end: 9,
                },
                Token {
                    word: "出了",
                    start: 3,
                    end: 5,
                    byte_start: 9,
                    byte_end: 15,
                },
                Token {
                    word: "一个",
                    start: 5,
                    end: 7,
                    byte_start: 15,
                    byte_end: 21,
                },
                Token {
                    word: "叛徒",
                    start: 7,
                    end: 9,
                    byte_start: 21,
                    byte_end: 27,
                },
            ]"#]]
        .assert_eq(&format!("{:#?}", tokens));
    }

    #[test]
    fn test_userdict_error() {
        let mut jieba = Jieba::empty();
        let userdict = "出了 not_a_int";
        let ret = jieba.load_dict(&mut BufReader::new(userdict.as_bytes()));
        assert!(ret.is_err());
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_suggest_freq() {
        // NOTE: Following behaviors are aligned with original Jieba

        let mut jieba = Jieba::new();
        // These values were calculated by original Jieba
        assert_eq!(jieba.suggest_freq("中出"), 348);
        assert_eq!(jieba.suggest_freq("出了"), 1263);

        // Freq in dict.txt was 3, which became 300 after loading user dict
        let userdict = "中出 300";
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        // But it's less than calculated freq 348
        assert_eq!(jieba.suggest_freq("中出"), 348);

        let userdict = "中出 500";
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        // Now it's significant enough
        assert_eq!(jieba.suggest_freq("中出"), 500)
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_custom_lower_freq() {
        let mut jieba = Jieba::new();

        jieba.add_word("测试", Some(2445), None);
        jieba.add_word("测试", Some(10), None);
        let tokens = jieba.cut("测试", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["测试"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_does_not_change_the_rest_of_the_route() {
        let mut jieba = Jieba::new();
        // A frequency of 0 deletes the word, like `del_word` in Python jieba,
        // which cuts this as with "的" still in the dictionary.
        jieba.add_word("的", Some(0), None);
        let tokens = jieba.cut("结婚的和尚未结婚的", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["结婚", "的", "和", "尚未", "结婚", "的"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_zero_freq_word_is_not_a_candidate() {
        let mut jieba = Jieba::empty();
        // Even where no other word starts, a word of frequency 0 is not picked.
        let userdict = "和 50\n和尚 10\n尚未 100\n未 5\n龘龘 0\n";
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        let tokens = jieba.cut("和尚未龘龘", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["和", "尚未", "龘", "龘"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_cut_dag_no_hmm_against_string_with_sip() {
        let mut jieba = Jieba::empty();

        //add fake word into dictionary
        jieba.add_word("䶴䶵𦡦", Some(1000), None);
        jieba.add_word("讥䶯䶰䶱䶲䶳", Some(1000), None);

        let tokens = jieba.cut("讥䶯䶰䶱䶲䶳䶴䶵𦡦", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["讥䶯䶰䶱䶲䶳", "䶴䶵𦡦"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_add_custom_word_with_underscrore() {
        let mut jieba = Jieba::empty();
        jieba.add_word("田-女士", Some(42), Some("n"));
        let tokens = jieba.cut("市民田-女士急匆匆", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["市", "民", "田-女士", "急", "匆", "匆"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_with_custom_hmm_model() {
        use crate::hmm::HmmModel;

        // Load the builtin hmm.model at runtime
        let hmm_data = include_str!("../../jieba-macros/src/hmm.model");
        let mut reader = BufReader::new(hmm_data.as_bytes());
        let model = HmmModel::load(&mut reader).unwrap();

        let mut jieba_custom = Jieba::new();
        jieba_custom.set_hmm_model(model);
        let jieba_builtin = Jieba::new();

        // Runtime-loaded model should produce the same results as the builtin
        let sentences = [
            "我们中出了一个叛徒",
            "小明硕士毕业于中国科学院计算所后在日本京都大学深造",
            "他来到了网易杭研大厦",
            "我来到北京清华大学",
            "iPhone15和网易杭研大厦一起发布",
            "网易杭研大厦𠀀测试",
        ];
        for sentence in sentences {
            let builtin_words = jieba_builtin.cut(sentence, true);
            let custom_words = jieba_custom.cut(sentence, true);
            assert_eq!(custom_words, builtin_words, "mismatch for: {sentence}");
        }
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_static_vs_dynamic_equivalence_edge_cases() {
        let static_jieba = Jieba::new();
        let mut dyn_jieba = Jieba::new();
        // Force copy-on-write to DynamicDict with freq=0 so `total` and `log_total`
        // remain identical to StaticDict.
        dyn_jieba.add_word("__dummy_cow_trigger__", Some(0), Some("x"));

        // Short (<= 256 B) and long (> 256 B) texts covering:
        // - pure CJK, mixed ASCII+CJK (connectors), non-CJK BMP (〇, α, Ａ),
        //   non-BMP CJK Ext B (𠀀, 𦡦) and emoji (😀), and depth-3+ fanout > 8.
        let short_cases = [
            "中华人民共和国〇αＡ测试，当上CEO，iPhone-15 Pro。",
            "abc中华人民共和国拖拉机学院def，䶴中华人民共和国拖拉机学院。",
            "𠀀中华人民共和国𦡦拖拉机学院😀网易杭研大厦abc123𠀀",
            "小明硕士毕业于中国科学院计算所，中国人民共和国人民日报社。",
            "abc123𠀀def456，未登录词测试𠀀尾字",
            "单字𠀀",
            // Unknown 1-char prefix of a dictionary word ("A股") must not compete as a fallback.
            "A股东权益",
        ];
        let long_mixed = short_cases.join("；").repeat(4); // > 256 bytes, hits TLS paths
        let long_pure_cjk = "小明硕士毕业于中国科学院计算所，中华人民共和国拖拉机学院。".repeat(6);
        // Long repeated-character tie-breaking sensitive to f64 route precision.
        let long_repeated_yi = "一".repeat(257);

        let all_cases: Vec<&str> = short_cases
            .iter()
            .copied()
            .chain([long_mixed.as_str(), long_pure_cjk.as_str(), long_repeated_yi.as_str()])
            .collect();

        for text in &all_cases {
            for hmm in [false, true] {
                assert_eq!(static_jieba.cut(text, hmm), dyn_jieba.cut(text, hmm), "cut hmm={hmm}");
                assert_eq!(
                    static_jieba.cut_for_search(text, hmm),
                    dyn_jieba.cut_for_search(text, hmm),
                    "cut_for_search hmm={hmm}"
                );
                assert_eq!(static_jieba.tag(text, hmm), dyn_jieba.tag(text, hmm), "tag hmm={hmm}");
            }
            assert_eq!(static_jieba.cut_all(text), dyn_jieba.cut_all(text), "cut_all");
        }

        // Exercise StaticDict lookup edge cases: non-CJK/non-ASCII BMP miss, has_word, suggest_freq, clear.
        assert!(!static_jieba.has_word("Ω不存在"));
        assert!(!static_jieba.has_word("𠀀"));
        assert!(static_jieba.has_word("中华人民共和国"));
        assert_eq!(static_jieba.suggest_freq("中出"), 348);
        assert!(static_jieba.suggest_freq("未登录词测试串") >= 1);
        // Verify inline f64 `log_prob` reconstructs exact integer frequencies for every default dict word.
        for line in crate::DEFAULT_DICT.lines() {
            if let Some(w) = line.split_ascii_whitespace().next() {
                assert_eq!(
                    static_jieba.get_word_freq(w, 0),
                    dyn_jieba.get_word_freq(w, 0),
                    "freq mismatch for {w}"
                );
            }
        }
        let mut cleared = Jieba::new();
        cleared.load_default_dict();
        assert!(cleared.has_word("中国"));
        cleared.clear();
        assert!(!cleared.has_word("中国"));

        // Exercise empty-dict HMM fast paths: short stack, long TLS, non-BMP, and >64-char Han run.
        let empty = Jieba::empty();
        let long_han_run = "小明硕士毕业于中国科学院计算所".repeat(6); // 90 contiguous Han chars (> STACK_MAX=64)
        for text in [
            "我是拖拉机学院手扶拖拉机专业的。",
            "当上CEO，iPhone-15和网易杭研大厦",
            "单",
            "网易杭研大厦𠀀测试",
            long_mixed.as_str(),
            long_pure_cjk.as_str(),
            long_han_run.as_str(),
        ] {
            let toks = empty.cut(text, true);
            let joined: String = toks.iter().map(|t| t.word).collect();
            assert_eq!(joined, text);
            let search = empty.cut_for_search(text, true);
            assert!(!search.is_empty());
        }
    }
}
