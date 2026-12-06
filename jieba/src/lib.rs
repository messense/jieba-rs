//! The Jieba Chinese Word Segmentation Implemented in Rust
//!
//! ## Installation
//!
//! Add it to your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! jieba-rs = "0.9"
//! ```
//!
//! then you are good to go. If you are using Rust 2015 you have to ``extern crate jieba_rs`` to your crate root as well.
//!
//! ## Example
//!
//! ```rust
//! use jieba_rs::Jieba;
//!
//! let jieba = Jieba::new();
//! let words = jieba.cut("我们中出了一个叛徒", false);
//! let words: Vec<&str> = words.iter().map(|t| t.word).collect();
//! assert_eq!(words, vec!["我们", "中", "出", "了", "一个", "叛徒"]);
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
//! * `default-dict` feature enables embedded dictionary, this features is enabled by default
//! * `tfidf` feature enables TF-IDF keywords extractor
//! * `textrank` feature enables TextRank keywords extractor
//!
//! ```toml
//! [dependencies]
//! jieba-rs = { version = "0.7", features = ["tfidf", "textrank"] }
//! ```
//!

use std::collections::HashMap;
#[cfg(any(feature = "tfidf", feature = "textrank"))]
use std::collections::HashSet;
use std::fmt;
use std::io::BufRead;

#[cfg(feature = "ts-rs")]
pub use ts_rs;
#[cfg(target_family = "wasm")]
use {
    serde::{Deserialize, Serialize},
    wasm_bindgen::prelude::*,
};

pub(crate) type FxHashMap<K, V> = HashMap<K, V, rustc_hash::FxBuildHasher>;
#[cfg(any(feature = "tfidf", feature = "textrank"))]
pub(crate) type FxHashSet<K> = HashSet<K, rustc_hash::FxBuildHasher>;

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

/// Builds the POS-tagging model from scratch, the one-time cost of the first
/// `tag` call. Benchmark support only, not part of the public API.
#[doc(hidden)]
#[cfg(feature = "default-dict")]
pub fn __bench_load_posseg_data() -> impl Sized {
    posseg::load_posseg_data()
}

#[cfg(feature = "default-dict")]
include_flate::flate!(static DEFAULT_DICT: str from "src/data/dict.txt" with zstd);

#[cfg(feature = "default-dict")]
use std::sync::Arc;

use splitter::{BlockBuf, BlockKind, FastBlock, FastSplitter};
#[cfg(feature = "default-dict")]
use static_dict::{
    D2Slot, NO_TAG, RouteScratch as StaticRouteScratch, RouteStep as StaticRouteStep, StaticDict, default_static_dict,
};
use trie::CharTrie;

/// Word/tag hint meaning "not looked up in the dictionary".
pub(crate) const NO_MATCH: i32 = i32::MIN;

/// One step of the best segmentation of a block for the dynamic dictionary.
#[derive(Clone, Copy)]
struct DynRouteEntry {
    /// Log-probability of the rest of the block from this character.
    prob: f64,
    /// Index of the character after the chosen word.
    end: usize,
    /// The chosen word's dictionary id, `NO_MATCH` for a character not in
    /// the dictionary.
    word_id: i32,
}

/// Where a token sits in the dictionary block it was cut from, so a caller
/// can use the block's decoded characters instead of decoding the token
/// again.
#[cfg_attr(not(feature = "default-dict"), allow(dead_code))]
pub(crate) enum BlockRef<'b> {
    Pure3Byte {
        chars: &'b [u16],
        start: usize,
    },
    Bmp {
        chars: &'b [u16],
        offsets: &'b [u32],
        has_ascii: bool,
        start: usize,
    },
    NonBmp {
        chars: &'b [(u32, char)],
        start: usize,
    },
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

/// Per-thread buffers reused across `cut` calls, so segmenting a sentence
/// allocates only its output.
#[derive(Default)]
struct Scratch {
    #[cfg(feature = "default-dict")]
    route_static: StaticRouteScratch,
    route_dyn: Vec<DynRouteEntry>,
    buf: BlockBuf,
    hmm: hmm::HmmContext,
}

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

impl Scratch {
    fn release_if_huge(&mut self) {
        #[cfg(feature = "default-dict")]
        self.route_static.release_if_huge(SCRATCH_BUDGET);
        release_if_huge(&mut self.route_dyn, SCRATCH_BUDGET);
        self.buf.release_if_huge();
        self.hmm.release_if_huge();
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
}

/// The CJK Unified Ideographs ranges other than the main block.
#[inline]
pub(crate) fn is_cjk_extension(c: char) -> bool {
    matches!(c,
        '\u{3400}'..='\u{4DBF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{2A6DF}'
        | '\u{2A700}'..='\u{2B73F}'
        | '\u{2B740}'..='\u{2B81F}'
        | '\u{2B820}'..='\u{2CEAF}'
        | '\u{2CEB0}'..='\u{2EBEF}'
        | '\u{2F800}'..='\u{2FA1F}'
    )
}

/// The main CJK Unified Ideographs block, tested on its own before the
/// extensions: nearly every character of ordinary text falls in it, and a
/// single range check is much cheaper than the vectorised nine-range test
/// the compiler otherwise emits.
#[cfg(any(test, feature = "default-dict", feature = "tfidf", feature = "textrank"))]
#[inline(always)]
pub(crate) fn is_cjk_main(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}')
}

/// Check if a character is in a CJK Unified Ideographs range.
#[cfg(feature = "default-dict")]
#[inline]
fn is_cjk(c: char) -> bool {
    is_cjk_main(c) || is_cjk_extension(c)
}

/// RE_HAN_DEFAULT character class: CJK + ASCII alphanumeric + `+#&._%\-`
#[cfg(test)]
#[inline]
fn is_han_default(c: char) -> bool {
    if is_cjk_main(c) {
        true
    } else if c.is_ascii() {
        c.is_ascii_alphanumeric() || matches!(c, '+' | '#' | '&' | '.' | '_' | '%' | '-')
    } else {
        is_cjk_extension(c)
    }
}

/// RE_SKIP_CUT_ALL: anything not in `[a-zA-Z0-9+#\n]`
#[inline(always)]
fn is_skip_cut_all_byte(b: u8) -> bool {
    !b.is_ascii_alphanumeric() && b != b'+' && b != b'#' && b != b'\n'
}

#[inline]
pub(crate) fn char_count(s: &str) -> usize {
    if s.len() >= 16 {
        bytecount::num_chars(s.as_bytes())
    } else {
        s.as_bytes().iter().filter(|&&b| (b as i8) >= -0x40).count()
    }
}

/// Iterator that splits text into matched/unmatched regions by a character classifier.
#[cfg(test)]
pub(crate) struct SplitByCharacterClass<'t, F> {
    text: &'t str,
    pos: usize,
    classify: F,
}

#[cfg(test)]
impl<'t, F: Fn(char) -> bool> SplitByCharacterClass<'t, F> {
    #[inline]
    fn new(text: &'t str, classify: F) -> Self {
        SplitByCharacterClass { text, pos: 0, classify }
    }

    #[inline]
    fn advance(&mut self, mut record: impl FnMut(usize, char)) -> Option<SplitState<'t>> {
        let text = self.text;
        if self.pos >= text.len() {
            return None;
        }

        let start = self.pos;
        let mut iter = text[start..].char_indices();
        let (_, first) = iter.next().unwrap();
        let matched = (self.classify)(first);
        record(0, first);
        let mut end = start + first.len_utf8();
        for (i, c) in iter {
            if (self.classify)(c) != matched {
                break;
            }
            record(i, c);
            end = start + i + c.len_utf8();
        }
        self.pos = end;
        let run = &text[start..end];
        Some(if matched {
            SplitState::Matched(run)
        } else {
            SplitState::Unmatched(run)
        })
    }
}

#[cfg(test)]
impl<'t, F: Fn(char) -> bool> Iterator for SplitByCharacterClass<'t, F> {
    type Item = SplitState<'t>;

    fn next(&mut self) -> Option<SplitState<'t>> {
        self.advance(|_, _| {})
    }
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) enum SplitState<'t> {
    Unmatched(&'t str),
    Matched(&'t str),
}

#[cfg(test)]
impl<'t> SplitState<'t> {
    fn as_str(&self) -> &'t str {
        match self {
            SplitState::Unmatched(t) => t,
            SplitState::Matched(t) => t,
        }
    }
}

#[cfg_attr(target_family = "wasm", wasm_bindgen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizeMode {
    /// Default mode
    Default,
    /// Search mode
    Search,
}

/// A Token
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[cfg_attr(target_family = "wasm", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Token<'a> {
    /// Word of the token
    pub word: &'a str,
    /// Unicode start position of the token
    pub start: usize,
    /// Unicode end position of the token
    pub end: usize,
    /// Byte start position of the token in the original input
    pub byte_start: usize,
    /// Byte end position of the token in the original input
    pub byte_end: usize,
}

/// A tagged word
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[cfg_attr(target_family = "wasm", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Tag<'a> {
    /// Word
    pub word: &'a str,
    /// Word tag
    pub tag: &'a str,
    /// Unicode start position of the word in the original input
    pub start: usize,
    /// Unicode end position of the word in the original input
    pub end: usize,
    /// Byte start position of the word in the original input
    pub byte_start: usize,
    /// Byte end position of the word in the original input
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
        DynamicDict {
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
        if !check_duplicates {
            let lines = bytecount::count(dict.as_bytes(), b'\n') + 1;
            self.records.reserve(lines);
            self.log_freqs.reserve(lines);
            self.trie.reserve(lines);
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

            route[idx] = best.unwrap_or_else(|| DynRouteEntry {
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

/// Jieba segmentation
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

/// Emit each character of an unmatched block (grouping `\r\n`), without using scratch.
#[inline(always)]
fn emit_unmatched<'a>(block: &'a str, base: usize, unicode_offset: &mut usize, mut emit: impl FnMut(Token<'a>)) {
    let bytes = block.as_bytes();
    let len = bytes.len();
    let block_byte_start = block.as_ptr() as usize - base;
    let mut i = 0;
    while i < len {
        let b = unsafe { *bytes.get_unchecked(i) };
        let (clen, chars) = if b < 0x80 {
            if b == b'\r' && i + 1 < len && unsafe { *bytes.get_unchecked(i + 1) } == b'\n' {
                (2, 2)
            } else {
                (1, 1)
            }
        } else if b < 0xE0 {
            (2, 1)
        } else if b < 0xF0 {
            (3, 1)
        } else {
            (4, 1)
        };
        let word = unsafe { block.get_unchecked(i..i + clen) };
        let byte_start = block_byte_start + i;
        let start = *unicode_offset;
        let end = start + chars;
        *unicode_offset = end;
        emit(Token {
            word,
            start,
            end,
            byte_start,
            byte_end: byte_start + clen,
        });
        i += clen;
    }
}

impl Jieba {
    /// Create a new instance with empty dict
    pub fn empty() -> Self {
        Jieba {
            dict: Dict::Dynamic(Box::new(DynamicDict::empty())),
            hmm_model: None,
        }
    }

    /// Create a new instance with embed dict
    ///
    /// Requires `default-dict` feature to be enabled.
    #[cfg(feature = "default-dict")]
    pub fn new() -> Self {
        Jieba {
            dict: Dict::Static(Arc::clone(default_static_dict())),
            hmm_model: None,
        }
    }

    /// Create a new instance with dict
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

    /// Loads the default dictionary into the instance.
    ///
    /// Requires `default-dict` feature to be enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::Jieba;
    ///
    /// let mut instance = Jieba::empty();
    /// instance.load_default_dict(); // Loads the default dictionary into the instance
    /// assert!(instance.has_word("我们"), "The word '我们' should be in the dictionary after loading the default dictionary");
    /// ```
    #[cfg(feature = "default-dict")]
    pub fn load_default_dict(&mut self) {
        if matches!(self.dict, Dict::Static(_)) {
            return;
        }
        if let Dict::Dynamic(d) = &self.dict
            && d.records.is_empty()
        {
            self.dict = Dict::Static(Arc::clone(default_static_dict()));
            return;
        }
        self.dynamic_mut().load_default_dict();
    }

    /// Set a custom HMM model for segmentation.
    ///
    /// When set, the custom model is used instead of the compile-time embedded model
    /// for HMM-based segmentation of out-of-vocabulary words.
    ///
    /// The model can be trained using `scripts/train_hmm.py`.
    ///
    /// ## Example
    ///
    /// ```no_run
    /// use std::io::BufReader;
    /// use std::fs::File;
    /// use jieba_rs::{Jieba, HmmModel};
    ///
    /// let mut jieba = Jieba::new();
    /// let mut f = BufReader::new(File::open("my_hmm.model").unwrap());
    /// let model = HmmModel::load(&mut f).unwrap();
    /// jieba.set_hmm_model(model);
    /// ```
    pub fn set_hmm_model(&mut self, model: HmmModel) {
        self.hmm_model = Some(model);
    }

    /// Clears all data
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::Jieba;
    ///
    /// let mut instance = Jieba::new();
    /// assert!(instance.has_word("我们"), "The word '我们' should be in the dictionary after loading the default dictionary");
    /// instance.clear(); // clear all dict data
    /// assert!(!instance.has_word("我们"), "The word '我们' should not be in the dictionary after clearing the dictionary");
    /// ```
    pub fn clear(&mut self) {
        self.dict = Dict::Dynamic(Box::new(DynamicDict::empty()));
    }

    /// Add word to dict, return `freq`
    ///
    /// `freq`: if `None`, will be given by [suggest_freq](#method.suggest_freq)
    ///
    /// `tag`: if `None`, will be given `""`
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
                d.total += freq;
                d.total -= old_freq;
            }
            None => {
                d.push_record(word, freq, tag);
                d.total += freq;
            }
        };
        d.update_log_total();

        freq
    }

    /// Checks if a word exists in the dictionary.
    pub fn has_word(&self, word: &str) -> bool {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.get_str(word).is_some(),
            Dict::Dynamic(d) => d.trie.get(word).is_some(),
        }
    }

    /// Loads a dictionary by adding entries to the existing dictionary rather than resetting it.
    pub fn load_dict<R: BufRead>(&mut self, dict: &mut R) -> Result<(), Error> {
        let d = self.dynamic_mut();
        let mut buf = String::new();
        d.total = 0;

        let mut line_no = 0;
        while dict.read_line(&mut buf)? > 0 {
            {
                line_no += 1;
                let mut iter = buf.split_whitespace();
                if let Some(word) = iter.next() {
                    let freq = iter
                        .next()
                        .map(|x| {
                            x.parse::<usize>().map_err(|e| {
                                Error::InvalidDictEntry(format!(
                                    "line {line_no} `{buf}` frequency {x} is not a valid integer: {e}"
                                ))
                            })
                        })
                        .unwrap_or(Ok(0))?;
                    let tag = iter.next().unwrap_or("");
                    d.load_entry(word, freq, tag, true);
                }
            }
            buf.clear();
        }
        d.finish_load();

        Ok(())
    }

    fn log_total(&self) -> f64 {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.log_total,
            Dict::Dynamic(d) => d.log_total,
        }
    }

    fn get_word_freq(&self, word: &str, default: usize) -> usize {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.get_word_freq(word, default),
            Dict::Dynamic(d) => match d.trie.get(word) {
                Some(word_id) => d.records[word_id as usize].freq,
                None => default,
            },
        }
    }

    /// Suggest word frequency to force the characters in a word to be joined or split.
    pub fn suggest_freq(&self, segment: &str) -> usize {
        let logtotal = self.log_total();
        let logfreq = self.cut(segment, false).iter().fold(0f64, |freq, token| {
            freq + (self.get_word_freq(token.word, 1) as f64).ln() - logtotal
        });
        std::cmp::max((logfreq + logtotal).exp() as usize + 1, self.get_word_freq(segment, 1))
    }

    /// Byte offset of character `idx` of `block`, or the block's length
    /// for the index past its last character.
    #[inline(always)]
    fn byte_at_full(block: &str, chars: &[(u32, char)], idx: usize) -> usize {
        chars.get(idx).map_or(block.len(), |&(offset, _)| offset as usize)
    }

    #[inline(always)]
    fn make_token_incremental<'a>(
        word: &'a str,
        base: usize,
        unicode_offset: &mut usize,
        char_count: usize,
    ) -> Token<'a> {
        let ptr = word.as_ptr() as usize;
        debug_assert!(ptr >= base, "word is not a subslice of sentence");
        let byte_start = ptr - base;
        let byte_end = byte_start + word.len();
        let start = *unicode_offset;
        let end = start + char_count;
        *unicode_offset = end;
        Token {
            word,
            start,
            end,
            byte_start,
            byte_end,
        }
    }

    /// Cut a pure 3-byte BMP run `chars[x..y]` with the HMM.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn hmm_cut_pure3<'a>(
        &self,
        block: &'a str,
        chars: &[u16],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        let mut pos = x;
        let mut sink = |word: &'a str, count: usize| {
            words(word, NO_MATCH, count, pos);
            pos += count;
        };
        if let Some(ref model) = self.hmm_model {
            hmm::cut_u16_pure3(block, &chars[x..y], x * 3, &mut sink, model, hmm_context);
        } else {
            hmm::cut_u16_pure3(block, &chars[x..y], x * 3, &mut sink, &hmm::builtin_hmm(), hmm_context);
        }
    }

    /// Cut a BMP run `chars[x..y]` with explicit byte `offsets` with the HMM.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn hmm_cut_bmp<'a>(
        &self,
        block: &'a str,
        chars: &[u16],
        offsets: &[u32],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        let run_end = offsets.get(y).map_or(block.len(), |&o| o as usize);
        let mut pos = x;
        let mut sink = |word: &'a str, count: usize| {
            words(word, NO_MATCH, count, pos);
            pos += count;
        };
        if let Some(ref model) = self.hmm_model {
            hmm::cut_u16_offsets(
                block,
                &chars[x..y],
                &offsets[x..y],
                run_end,
                &mut sink,
                model,
                hmm_context,
            );
        } else {
            hmm::cut_u16_offsets(
                block,
                &chars[x..y],
                &offsets[x..y],
                run_end,
                &mut sink,
                &hmm::builtin_hmm(),
                hmm_context,
            );
        }
    }

    /// Cut general `(u32, char)` run `chars[x..y]` with the HMM.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn hmm_cut_full<'a>(
        &self,
        block: &'a str,
        chars: &[(u32, char)],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        let run = &chars[x..y];
        let mut pos = x;
        let mut sink = |word: &'a str, count: usize| {
            words(word, NO_MATCH, count, pos);
            pos += count;
        };
        if let Some(ref model) = self.hmm_model {
            hmm::cut_with_allocated_memory(block, run, &mut sink, model, hmm_context);
        } else {
            hmm::cut_with_allocated_memory(block, run, &mut sink, &hmm::builtin_hmm(), hmm_context);
        }
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    fn tag_hint(tag: u8) -> i32 {
        if tag == NO_TAG { NO_MATCH } else { tag as i32 }
    }

    /// Emit tokens from a precomputed `StaticDict` route over a pure 3-byte CJK block.
    ///
    /// # Safety
    ///
    /// Caller must ensure `block.len() == chars.len() * 3`, every char in `chars` is a
    /// 3-byte main-block CJK scalar value (`CJK_MIN..=CJK_MAX`), and `steps` is a valid
    /// route returned by `StaticDict::calc_route_u16_slice` for `chars`.
    #[cfg(feature = "default-dict")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_route_static_pure3<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        steps: &[StaticRouteStep],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        let n = chars.len();
        debug_assert!(block.len() == n * 3 && steps.len() >= n);
        let mut x = 0;

        if !HMM {
            while x < n {
                let step = unsafe { *steps.get_unchecked(x) };
                let len = step.len();
                let y = x + len;
                let word = unsafe { block.get_unchecked(x * 3..y * 3) };
                words(word, Self::tag_hint(step.tag_id()), len, x);
                x = y;
            }
            return;
        }

        let mut left: Option<usize> = None;
        while x < n {
            let step = unsafe { *steps.get_unchecked(x) };
            let len = step.len();
            let y = x + len;
            if len == 1 {
                if left.is_none() {
                    left = Some(x);
                }
            } else {
                if let Some(start) = left {
                    // SAFETY: `start < x <= n`, `block.len() == n * 3`, and `steps` is a valid route for `chars`.
                    unsafe {
                        self.cut_unjoined_static_pure3(sd, block, chars, steps, start, x, words, hmm_context);
                    }
                    left = None;
                }
                let word = unsafe { block.get_unchecked(x * 3..y * 3) };
                words(word, Self::tag_hint(step.tag_id()), len, x);
            }
            x = y;
        }
        if let Some(start) = left {
            // SAFETY: `start < n`, `block.len() == n * 3`, and `steps` is a valid route for `chars`.
            unsafe {
                self.cut_unjoined_static_pure3(sd, block, chars, steps, start, n, words, hmm_context);
            }
        }
    }

    /// Compute and emit a `StaticDict` route over a pure 3-byte CJK block.
    ///
    /// # Safety
    ///
    /// Caller must ensure `block.len() == chars.len() * 3` and every char in `chars`
    /// is a 3-byte main-block CJK scalar value (`CJK_MIN..=CJK_MAX`).
    #[cfg(feature = "default-dict")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cut_route_static_pure3<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        route: &mut StaticRouteScratch,
        hmm_context: &mut hmm::HmmContext,
    ) {
        let n = chars.len();
        debug_assert_eq!(block.len(), n * 3);
        route.ensure(n);
        // SAFETY: `route.ensure(n)` sizes `probs`/`steps`, and caller guarantees `Pure3Byte` chars in `CJK_MIN..=CJK_MAX`.
        let steps = unsafe { sd.calc_route_u16_slice::<true>(chars, &mut route.probs[..=n], &mut route.steps[..n]) };
        // SAFETY: `block.len() == n * 3`, `chars` are `Pure3Byte`, and `steps` was just computed for `chars`.
        unsafe {
            self.emit_route_static_pure3::<HMM>(sd, block, chars, steps, words, hmm_context);
        }
    }

    /// # Safety
    ///
    /// Caller must ensure `x < y <= chars.len()`, `block.len() == chars.len() * 3`,
    /// `steps.len() >= chars.len()`, and `chars` are 3-byte UTF-8 characters.
    #[cfg(feature = "default-dict")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cut_unjoined_static_pure3<'a>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        steps: &[StaticRouteStep],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        debug_assert!(x < y && y <= chars.len() && block.len() == chars.len() * 3 && steps.len() >= chars.len());
        if y - x == 1 {
            let tag = unsafe { steps.get_unchecked(x).tag_id() };
            let word = unsafe { block.get_unchecked(x * 3..y * 3) };
            words(word, Self::tag_hint(tag), 1, x);
            return;
        }
        if !sd.contains_u16(&chars[x..y]) {
            self.hmm_cut_pure3(block, chars, x, y, words, hmm_context);
        } else {
            for pos in x..y {
                let tag = unsafe { steps.get_unchecked(pos).tag_id() };
                let word = unsafe { block.get_unchecked(pos * 3..(pos + 1) * 3) };
                words(word, Self::tag_hint(tag), 1, pos);
            }
        }
    }

    /// Segment a BMP block with explicit byte offsets using `StaticDict` into pre-sized DP buffers.
    ///
    /// # Safety
    ///
    /// Caller must ensure `probs.len() > chars.len()` and `steps.len() >= chars.len()`.
    #[cfg(feature = "default-dict")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cut_route_static_bmp_slice<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        offsets: &[u32],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        probs: &mut [std::mem::MaybeUninit<f64>],
        steps: &mut [std::mem::MaybeUninit<StaticRouteStep>],
        hmm_context: &mut hmm::HmmContext,
    ) {
        debug_assert!(probs.len() > chars.len() && steps.len() >= chars.len());
        // SAFETY: caller provides `probs.len() > chars.len()` and `steps.len() >= chars.len()`, with `PURE_CJK = false`.
        let steps = unsafe { sd.calc_route_u16_slice::<false>(chars, probs, steps) };
        let n = chars.len();
        let byte_at = |idx: usize| offsets.get(idx).map_or(block.len(), |&o| o as usize);
        let mut x = 0;
        let mut left: Option<usize> = None;

        while x < n {
            let step = unsafe { *steps.get_unchecked(x) };
            let len = step.len();
            let y = x + len;
            let c = chars[x];
            let is_ascii_alnum = c < 128 && (c as u8).is_ascii_alphanumeric();

            if len == 1 && (HMM || is_ascii_alnum) {
                if left.is_none() {
                    left = Some(x);
                }
            } else {
                if let Some(start) = left {
                    self.cut_run_static_bmp::<HMM>(sd, block, chars, offsets, steps, start, x, words, hmm_context);
                    left = None;
                }
                words(&block[byte_at(x)..byte_at(y)], Self::tag_hint(step.tag_id()), len, x);
            }
            x = y;
        }
        if let Some(start) = left {
            self.cut_run_static_bmp::<HMM>(sd, block, chars, offsets, steps, start, n, words, hmm_context);
        }
    }

    #[cfg(feature = "default-dict")]
    #[allow(clippy::too_many_arguments)]
    fn cut_route_static_bmp<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        offsets: &[u32],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        route: &mut StaticRouteScratch,
        hmm_context: &mut hmm::HmmContext,
    ) {
        let n = chars.len();
        route.ensure(n);
        // SAFETY: `route.ensure(n)` sizes `probs` to `>= n + 1` and `steps` to `>= n`.
        unsafe {
            self.cut_route_static_bmp_slice::<HMM>(
                sd,
                block,
                chars,
                offsets,
                words,
                &mut route.probs[..=n],
                &mut route.steps[..n],
                hmm_context,
            );
        }
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn cut_run_static_bmp<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        offsets: &[u32],
        steps: &[StaticRouteStep],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        let byte_at = |idx: usize| offsets.get(idx).map_or(block.len(), |&o| o as usize);
        if HMM {
            if y - x == 1 {
                words(&block[byte_at(x)..byte_at(y)], Self::tag_hint(steps[x].tag_id()), 1, x);
            } else if !sd.contains_u16(&chars[x..y]) {
                self.hmm_cut_bmp(block, chars, offsets, x, y, words, hmm_context);
            } else {
                for pos in x..y {
                    let hint = Self::tag_hint(steps[pos].tag_id());
                    words(&block[byte_at(pos)..byte_at(pos + 1)], hint, 1, pos);
                }
            }
        } else {
            let hint = if y - x == 1 {
                Self::tag_hint(steps[x].tag_id())
            } else {
                NO_MATCH
            };
            words(&block[byte_at(x)..byte_at(y)], hint, y - x, x);
        }
    }

    #[cfg(feature = "default-dict")]
    #[allow(clippy::too_many_arguments)]
    fn cut_run_static_non_bmp<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[(u32, char)],
        mapped: &[u16],
        steps: &[StaticRouteStep],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        if HMM {
            if y - x == 1 {
                let w = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
                words(w, Self::tag_hint(steps[x].tag_id()), 1, x);
            } else if !sd.contains_u16(&mapped[x..y]) {
                self.hmm_cut_full(block, chars, x, y, words, hmm_context);
            } else {
                for pos in x..y {
                    let w = &block[Self::byte_at_full(block, chars, pos)..Self::byte_at_full(block, chars, pos + 1)];
                    words(w, Self::tag_hint(steps[pos].tag_id()), 1, pos);
                }
            }
        } else {
            let hint = if y - x == 1 {
                Self::tag_hint(steps[x].tag_id())
            } else {
                NO_MATCH
            };
            let w = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
            words(w, hint, y - x, x);
        }
    }

    /// Segment a block containing non-BMP characters using `StaticDict` (rare fallback).
    #[cfg(feature = "default-dict")]
    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn cut_route_static_non_bmp<'a, const HMM: bool>(
        &self,
        sd: &StaticDict,
        block: &'a str,
        chars: &[(u32, char)],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        route: &mut StaticRouteScratch,
        hmm_context: &mut hmm::HmmContext,
    ) {
        // StaticDict contains 0 non-BMP characters, so any non-BMP char is OOV
        // and cannot be part of any dictionary word. Map non-BMP to 0xFFFF sentinel.
        let mapped: Vec<u16> = chars
            .iter()
            .map(|&(_, c)| if (c as u32) < 0x1_0000 { c as u16 } else { 0xFFFF })
            .collect();
        let steps = sd.calc_route_u16(&mapped, route);
        let n = chars.len();
        let mut x = 0;
        let mut left: Option<usize> = None;

        while x < n {
            let step = steps[x];
            let len = step.len();
            let y = x + len;
            if len == 1 && (HMM || chars[x].1.is_ascii_alphanumeric()) {
                if left.is_none() {
                    left = Some(x);
                }
            } else {
                if let Some(start) = left {
                    self.cut_run_static_non_bmp::<HMM>(sd, block, chars, &mapped, steps, start, x, words, hmm_context);
                    left = None;
                }
                let w = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
                words(w, Self::tag_hint(step.tag_id()), len, x);
            }
            x = y;
        }
        if let Some(start) = left {
            self.cut_run_static_non_bmp::<HMM>(sd, block, chars, &mapped, steps, start, n, words, hmm_context);
        }
    }

    /// Segment a block using `DynamicDict`.
    #[allow(clippy::too_many_arguments)]
    fn cut_route_dyn<'a, const HMM: bool>(
        &self,
        dd: &DynamicDict,
        block: &'a str,
        chars: &[(u32, char)],
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        route: &mut Vec<DynRouteEntry>,
        hmm_context: &mut hmm::HmmContext,
    ) {
        dd.calc(chars, route);
        let n = chars.len();
        let mut x = 0;
        let mut left: Option<usize> = None;

        while x < n {
            let DynRouteEntry { end: y, word_id, .. } = route[x];

            if y - x == 1 && (HMM || chars[x].1.is_ascii_alphanumeric()) {
                if left.is_none() {
                    left = Some(x);
                }
            } else {
                if let Some(start) = left {
                    self.cut_run_dyn::<HMM>(dd, block, chars, route, start, x, words, hmm_context);
                    left = None;
                }
                let word = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
                words(word, word_id, y - x, x);
            }
            x = y;
        }

        if let Some(start) = left {
            self.cut_run_dyn::<HMM>(dd, block, chars, route, start, n, words, hmm_context);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn cut_run_dyn<'a, const HMM: bool>(
        &self,
        dd: &DynamicDict,
        block: &'a str,
        chars: &[(u32, char)],
        route: &[DynRouteEntry],
        x: usize,
        y: usize,
        words: &mut impl FnMut(&'a str, i32, usize, usize),
        hmm_context: &mut hmm::HmmContext,
    ) {
        if HMM {
            if y - x == 1 {
                let word = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
                words(word, route[x].word_id, 1, x);
            } else if dd.trie.get_chars(chars[x..y].iter().map(|&(_, c)| c)).is_none() {
                self.hmm_cut_full(block, chars, x, y, words, hmm_context);
            } else {
                let mut pos = x;
                while pos < y {
                    let DynRouteEntry { end: next, word_id, .. } = route[pos];
                    let word = &block[Self::byte_at_full(block, chars, pos)..Self::byte_at_full(block, chars, next)];
                    words(word, word_id, next - pos, pos);
                    pos = next;
                }
            }
        } else {
            let id = if y - x == 1 { route[x].word_id } else { NO_MATCH };
            let word = &block[Self::byte_at_full(block, chars, x)..Self::byte_at_full(block, chars, y)];
            words(word, id, y - x, x);
        }
    }

    /// Keep total stack frame strictly under 4 KiB (~3.7 KiB) across `cut`,
    /// `cut_for_search`, and `tag` so no stack-probe calls are emitted.
    const CUT_STACK_LIMIT: usize = 208;

    /// Segment `sentence` and hand each token to `emit` in order, along with
    /// a tag/word hint (`NO_MATCH` if not matched during route calc) and an
    /// optional `BlockRef` into the decoded block characters.
    pub(crate) fn cut_each<'a>(
        &self,
        sentence: &'a str,
        hmm: bool,
        #[cfg_attr(not(feature = "default-dict"), allow(unused_mut))] mut emit: impl FnMut(
            Token<'a>,
            i32,
            Option<BlockRef<'_>>,
        ),
    ) {
        let base = sentence.as_ptr() as usize;
        #[cfg_attr(not(feature = "default-dict"), allow(unused_mut))]
        let mut unicode_offset = 0;

        // Stack-allocated fast path for short inputs (<= 208 bytes): avoids TLS
        // `pthread_getspecific`, `RefCell`, `Vec` capacity checks, and `release_if_huge`.
        if sentence.len() <= Self::CUT_STACK_LIMIT {
            match &self.dict {
                #[cfg(feature = "default-dict")]
                Dict::Static(sd) => {
                    use std::mem::MaybeUninit;
                    let mut chars_uninit = [MaybeUninit::<u16>::uninit(); Self::CUT_STACK_LIMIT];
                    let mut offsets_uninit = [MaybeUninit::<u32>::uninit(); Self::CUT_STACK_LIMIT];
                    let mut probs_uninit = [MaybeUninit::<f64>::uninit(); Self::CUT_STACK_LIMIT + 1];
                    let mut steps_uninit = [MaybeUninit::<StaticRouteStep>::uninit(); Self::CUT_STACK_LIMIT];
                    let mut hmm_context = hmm::HmmContext::default();
                    let mut splitter = FastSplitter::<true>::new(sentence);

                    loop {
                        // SAFETY: `sentence.len() <= CUT_STACK_LIMIT == chars_uninit.len() == offsets_uninit.len()`.
                        match unsafe { splitter.next_block_stack(&mut chars_uninit, &mut offsets_uninit) } {
                            Ok(None) => return,
                            Err(()) => {
                                let rest = &sentence[splitter.pos_bytes()..];
                                self.cut_each_tls(rest, base, unicode_offset, hmm, emit);
                                return;
                            }
                            Ok(Some((FastBlock::Matched(block, BlockKind::Pure3Byte), n))) => {
                                // SAFETY: `next_block_stack` initialized `chars_uninit[..n]` with main-block CJK chars.
                                let chars =
                                    unsafe { std::slice::from_raw_parts(chars_uninit.as_ptr() as *const u16, n) };
                                // SAFETY: `probs_uninit[..=n]` has len `n + 1`, `steps_uninit[..n]` has len `n`,
                                // and `Pure3Byte` chars are all in `CJK_MIN..=CJK_MAX`.
                                let steps = unsafe {
                                    sd.calc_route_u16_slice::<true>(
                                        chars,
                                        &mut probs_uninit[..=n],
                                        &mut steps_uninit[..n],
                                    )
                                };
                                let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                    emit(
                                        Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                        hint,
                                        Some(BlockRef::Pure3Byte { chars, start }),
                                    );
                                };
                                // SAFETY: `block` is `Pure3Byte` (`block.len() == n * 3`, `chars` in `CJK_MIN..=CJK_MAX`)
                                // and `steps` was just computed for `chars`.
                                unsafe {
                                    if hmm {
                                        self.emit_route_static_pure3::<true>(
                                            sd,
                                            block,
                                            chars,
                                            steps,
                                            &mut sink,
                                            &mut hmm_context,
                                        );
                                    } else {
                                        self.emit_route_static_pure3::<false>(
                                            sd,
                                            block,
                                            chars,
                                            steps,
                                            &mut sink,
                                            &mut hmm_context,
                                        );
                                    }
                                }
                            }
                            Ok(Some((FastBlock::Matched(block, BlockKind::Bmp { has_ascii }), n))) => {
                                // SAFETY: `next_block_stack` initialized `chars_uninit[..n]` and `offsets_uninit[..n]`.
                                let chars =
                                    unsafe { std::slice::from_raw_parts(chars_uninit.as_ptr() as *const u16, n) };
                                let offsets =
                                    unsafe { std::slice::from_raw_parts(offsets_uninit.as_ptr() as *const u32, n) };
                                let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                    emit(
                                        Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                        hint,
                                        Some(BlockRef::Bmp {
                                            chars,
                                            offsets,
                                            has_ascii,
                                            start,
                                        }),
                                    );
                                };
                                // SAFETY: `probs_uninit[..=n].len() == n + 1` and `steps_uninit[..n].len() == n`.
                                unsafe {
                                    if hmm {
                                        self.cut_route_static_bmp_slice::<true>(
                                            sd,
                                            block,
                                            chars,
                                            offsets,
                                            &mut sink,
                                            &mut probs_uninit[..=n],
                                            &mut steps_uninit[..n],
                                            &mut hmm_context,
                                        );
                                    } else {
                                        self.cut_route_static_bmp_slice::<false>(
                                            sd,
                                            block,
                                            chars,
                                            offsets,
                                            &mut sink,
                                            &mut probs_uninit[..=n],
                                            &mut steps_uninit[..n],
                                            &mut hmm_context,
                                        );
                                    }
                                }
                            }
                            Ok(Some((FastBlock::Matched(_, BlockKind::NonBmp), _))) => unreachable!(),
                            Ok(Some((FastBlock::Unmatched(block), _))) => {
                                emit_unmatched(block, base, &mut unicode_offset, |token| {
                                    emit(token, NO_MATCH, None);
                                });
                            }
                        }
                    }
                }
                Dict::Dynamic(dd) if dd.records.is_empty() && hmm => {
                    // SAFETY: `sentence.len() <= Self::CUT_STACK_LIMIT` checked above.
                    unsafe { self.cut_each_empty_hmm_stack(sentence, base, emit) };
                    return;
                }
                _ => {}
            }
        }

        self.cut_each_tls(sentence, base, unicode_offset, hmm, emit);
    }

    /// Stack-backed HMM-only segmentation for short inputs on an empty dictionary.
    ///
    /// # Safety
    ///
    /// Caller must ensure `sentence.len() <= Self::CUT_STACK_LIMIT`.
    #[inline(never)]
    unsafe fn cut_each_empty_hmm_stack<'a>(
        &self,
        sentence: &'a str,
        base: usize,
        mut emit: impl FnMut(Token<'a>, i32, Option<BlockRef<'_>>),
    ) {
        use std::mem::MaybeUninit;
        debug_assert!(sentence.len() <= Self::CUT_STACK_LIMIT);
        let mut unicode_offset = 0;
        let mut chars_uninit = [MaybeUninit::<u16>::uninit(); Self::CUT_STACK_LIMIT];
        let mut offsets_uninit = [MaybeUninit::<u32>::uninit(); Self::CUT_STACK_LIMIT];
        let mut hmm_context = hmm::HmmContext::default();
        let mut splitter = FastSplitter::<true>::new(sentence);
        loop {
            // SAFETY: caller guarantees `sentence.len() <= CUT_STACK_LIMIT == chars_uninit.len() == offsets_uninit.len()`.
            match unsafe { splitter.next_block_stack(&mut chars_uninit, &mut offsets_uninit) } {
                Ok(None) => return,
                Err(()) => {
                    let rest = &sentence[splitter.pos_bytes()..];
                    self.cut_each_tls(rest, base, unicode_offset, true, emit);
                    return;
                }
                Ok(Some((FastBlock::Matched(block, BlockKind::Pure3Byte), n))) => {
                    // SAFETY: `next_block_stack` initialized `chars_uninit[..n]`.
                    let chars = unsafe { std::slice::from_raw_parts(chars_uninit.as_ptr() as *const u16, n) };
                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                        emit(
                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                            hint,
                            Some(BlockRef::Pure3Byte { chars, start }),
                        );
                    };
                    if n == 1 {
                        sink(block, NO_MATCH, 1, 0);
                    } else {
                        self.hmm_cut_pure3(block, chars, 0, n, &mut sink, &mut hmm_context);
                    }
                }
                Ok(Some((FastBlock::Matched(block, BlockKind::Bmp { has_ascii }), n))) => {
                    // SAFETY: `next_block_stack` initialized `chars_uninit[..n]` and `offsets_uninit[..n]`.
                    let chars = unsafe { std::slice::from_raw_parts(chars_uninit.as_ptr() as *const u16, n) };
                    let offsets = unsafe { std::slice::from_raw_parts(offsets_uninit.as_ptr() as *const u32, n) };
                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                        emit(
                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                            hint,
                            Some(BlockRef::Bmp {
                                chars,
                                offsets,
                                has_ascii,
                                start,
                            }),
                        );
                    };
                    if n == 1 {
                        sink(block, NO_MATCH, 1, 0);
                    } else {
                        self.hmm_cut_bmp(block, chars, offsets, 0, n, &mut sink, &mut hmm_context);
                    }
                }
                Ok(Some((FastBlock::Matched(_, BlockKind::NonBmp), _))) => unreachable!(),
                Ok(Some((FastBlock::Unmatched(block), _))) => {
                    emit_unmatched(block, base, &mut unicode_offset, |token| {
                        emit(token, NO_MATCH, None);
                    });
                }
            }
        }
    }

    #[inline(never)]
    fn cut_each_tls<'a>(
        &self,
        sentence: &'a str,
        base: usize,
        mut unicode_offset: usize,
        hmm: bool,
        mut emit: impl FnMut(Token<'a>, i32, Option<BlockRef<'_>>),
    ) {
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let Scratch {
                #[cfg(feature = "default-dict")]
                route_static,
                route_dyn,
                buf,
                hmm: hmm_context,
            } = &mut *scratch;
            let mut splitter = FastSplitter::<true>::new(sentence);

            while let Some(fb) = splitter.next_block(buf) {
                match fb {
                    FastBlock::Matched(block, kind) => {
                        match &self.dict {
                            #[cfg(feature = "default-dict")]
                            Dict::Static(sd) => match kind {
                                BlockKind::Pure3Byte => {
                                    let chars: &[u16] = buf.chars_u16();
                                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                        emit(
                                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                            hint,
                                            Some(BlockRef::Pure3Byte { chars, start }),
                                        );
                                    };
                                    // SAFETY: `Pure3Byte` block has `block.len() == chars.len() * 3` and all chars in `CJK_MIN..=CJK_MAX`.
                                    unsafe {
                                        if hmm {
                                            self.cut_route_static_pure3::<true>(
                                                sd,
                                                block,
                                                chars,
                                                &mut sink,
                                                route_static,
                                                hmm_context,
                                            );
                                        } else {
                                            self.cut_route_static_pure3::<false>(
                                                sd,
                                                block,
                                                chars,
                                                &mut sink,
                                                route_static,
                                                hmm_context,
                                            );
                                        }
                                    }
                                }
                                BlockKind::Bmp { has_ascii } => {
                                    let chars: &[u16] = buf.chars_u16();
                                    let offsets: &[u32] = buf.offsets();
                                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                        emit(
                                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                            hint,
                                            Some(BlockRef::Bmp {
                                                chars,
                                                offsets,
                                                has_ascii,
                                                start,
                                            }),
                                        );
                                    };
                                    if hmm {
                                        self.cut_route_static_bmp::<true>(
                                            sd,
                                            block,
                                            chars,
                                            offsets,
                                            &mut sink,
                                            route_static,
                                            hmm_context,
                                        );
                                    } else {
                                        self.cut_route_static_bmp::<false>(
                                            sd,
                                            block,
                                            chars,
                                            offsets,
                                            &mut sink,
                                            route_static,
                                            hmm_context,
                                        );
                                    }
                                }
                                BlockKind::NonBmp => {
                                    let chars: &[(u32, char)] = buf.chars_full();
                                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                        emit(
                                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                            hint,
                                            Some(BlockRef::NonBmp { chars, start }),
                                        );
                                    };
                                    if hmm {
                                        self.cut_route_static_non_bmp::<true>(
                                            sd,
                                            block,
                                            chars,
                                            &mut sink,
                                            route_static,
                                            hmm_context,
                                        );
                                    } else {
                                        self.cut_route_static_non_bmp::<false>(
                                            sd,
                                            block,
                                            chars,
                                            &mut sink,
                                            route_static,
                                            hmm_context,
                                        );
                                    }
                                }
                            },
                            Dict::Dynamic(dd) => {
                                // Fast path: empty dictionary with HMM enabled (e.g. `Jieba::empty().cut(s, true)`).
                                // Every character is OOV so the route is all single characters; skip `calc()` and trie lookups!
                                if dd.records.is_empty() && hmm {
                                    match kind {
                                        BlockKind::Pure3Byte => {
                                            let chars: &[u16] = buf.chars_u16();
                                            let n = chars.len();
                                            let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                                emit(
                                                    Self::make_token_incremental(
                                                        word,
                                                        base,
                                                        &mut unicode_offset,
                                                        count,
                                                    ),
                                                    hint,
                                                    Some(BlockRef::Pure3Byte { chars, start }),
                                                );
                                            };
                                            if n == 1 {
                                                sink(block, NO_MATCH, 1, 0);
                                            } else {
                                                self.hmm_cut_pure3(block, chars, 0, n, &mut sink, hmm_context);
                                            }
                                        }
                                        BlockKind::Bmp { has_ascii } => {
                                            let chars: &[u16] = buf.chars_u16();
                                            let offsets: &[u32] = buf.offsets();
                                            let n = chars.len();
                                            let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                                emit(
                                                    Self::make_token_incremental(
                                                        word,
                                                        base,
                                                        &mut unicode_offset,
                                                        count,
                                                    ),
                                                    hint,
                                                    Some(BlockRef::Bmp {
                                                        chars,
                                                        offsets,
                                                        has_ascii,
                                                        start,
                                                    }),
                                                );
                                            };
                                            if n == 1 {
                                                sink(block, NO_MATCH, 1, 0);
                                            } else {
                                                self.hmm_cut_bmp(block, chars, offsets, 0, n, &mut sink, hmm_context);
                                            }
                                        }
                                        BlockKind::NonBmp => {
                                            let chars: &[(u32, char)] = buf.chars_full();
                                            let n = chars.len();
                                            let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                                emit(
                                                    Self::make_token_incremental(
                                                        word,
                                                        base,
                                                        &mut unicode_offset,
                                                        count,
                                                    ),
                                                    hint,
                                                    Some(BlockRef::NonBmp { chars, start }),
                                                );
                                            };
                                            if n == 1 {
                                                sink(block, NO_MATCH, 1, 0);
                                            } else {
                                                self.hmm_cut_full(block, chars, 0, n, &mut sink, hmm_context);
                                            }
                                        }
                                    }
                                } else {
                                    buf.ensure_chars_full(kind);
                                    let chars: &[(u32, char)] = buf.chars_full();
                                    let mut sink = |word: &'a str, hint: i32, count: usize, start: usize| {
                                        emit(
                                            Self::make_token_incremental(word, base, &mut unicode_offset, count),
                                            hint,
                                            Some(BlockRef::NonBmp { chars, start }),
                                        );
                                    };
                                    if hmm {
                                        self.cut_route_dyn::<true>(dd, block, chars, &mut sink, route_dyn, hmm_context);
                                    } else {
                                        self.cut_route_dyn::<false>(
                                            dd,
                                            block,
                                            chars,
                                            &mut sink,
                                            route_dyn,
                                            hmm_context,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    FastBlock::Unmatched(block) => {
                        emit_unmatched(block, base, &mut unicode_offset, |token| {
                            emit(token, NO_MATCH, None);
                        });
                    }
                }
            }
            scratch.release_if_huge();
        });
    }

    /// Cut the input text
    pub fn cut<'a>(&self, sentence: &'a str, hmm: bool) -> Vec<Token<'a>> {
        let mut tokens = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |token, _, _| tokens.push(token));
        tokens
    }

    /// # Safety
    ///
    /// Caller must ensure `block.len() == chars.len() * 3` and every char in `chars`
    /// is a 3-byte main-block CJK scalar value (`CJK_MIN..=CJK_MAX`).
    #[cfg(feature = "default-dict")]
    #[inline(always)]
    unsafe fn emit_static_cut_all_pure3<'a>(
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        byte_offset_in_sentence: usize,
        block_unicode_start: usize,
        tokens: &mut Vec<Token<'a>>,
    ) {
        debug_assert_eq!(block.len(), chars.len() * 3);
        // SAFETY: caller guarantees `Pure3Byte` chars are all in `CJK_MIN..=CJK_MAX` and `block.len() == chars.len() * 3`.
        unsafe {
            sd.for_each_prefix_u16::<true>(chars, |idx, end| {
                let bs_rel = idx * 3;
                let be_rel = end * 3;
                let word = block.get_unchecked(bs_rel..be_rel);
                let bs = byte_offset_in_sentence + bs_rel;
                tokens.push(Token {
                    word,
                    start: block_unicode_start + idx,
                    end: block_unicode_start + end,
                    byte_start: bs,
                    byte_end: bs + word.len(),
                });
            });
        }
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn emit_static_cut_all_bmp<'a>(
        sd: &StaticDict,
        block: &'a str,
        chars: &[u16],
        offsets: &[u32],
        byte_offset_in_sentence: usize,
        block_unicode_start: usize,
        tokens: &mut Vec<Token<'a>>,
    ) {
        // SAFETY: `PURE_CJK = false` has no range precondition on `chars`.
        unsafe {
            sd.for_each_prefix_u16::<false>(chars, |idx, end| {
                let bs_rel = offsets[idx] as usize;
                let be_rel = offsets.get(end).map_or(block.len(), |&o| o as usize);
                let word = &block[bs_rel..be_rel];
                let bs = byte_offset_in_sentence + bs_rel;
                tokens.push(Token {
                    word,
                    start: block_unicode_start + idx,
                    end: block_unicode_start + end,
                    byte_start: bs,
                    byte_end: bs + word.len(),
                });
            });
        }
    }

    /// Cut the input text, return all possible words
    pub fn cut_all<'a>(&self, sentence: &'a str) -> Vec<Token<'a>> {
        let base = sentence.as_ptr() as usize;
        #[cfg_attr(not(feature = "default-dict"), allow(unused_mut))]
        let mut unicode_offset = 0;

        let mut tokens = Vec::with_capacity(output_capacity(sentence));

        #[cfg(feature = "default-dict")]
        if sentence.len() <= 256
            && let Dict::Static(sd) = &self.dict
        {
            use std::mem::MaybeUninit;
            let mut chars_uninit = [MaybeUninit::<u16>::uninit(); 256];
            let mut offsets_uninit = [MaybeUninit::<u32>::uninit(); 256];
            let mut splitter = FastSplitter::<false>::new(sentence);
            loop {
                // SAFETY: `sentence.len() <= 256 == chars_uninit.len() == offsets_uninit.len()`.
                match unsafe { splitter.next_block_stack(&mut chars_uninit, &mut offsets_uninit) } {
                    Ok(None) => return tokens,
                    Err(()) => {
                        let rest = &sentence[splitter.pos_bytes()..];
                        self.cut_all_tls(rest, base, unicode_offset, &mut tokens);
                        return tokens;
                    }
                    Ok(Some((FastBlock::Matched(block, kind), n))) => {
                        let byte_offset_in_sentence = block.as_ptr() as usize - base;
                        let block_unicode_start = unicode_offset;
                        unicode_offset += n;
                        // SAFETY: `next_block_stack` initialized `chars_uninit[..n]`.
                        let chars = unsafe { std::slice::from_raw_parts(chars_uninit.as_ptr() as *const u16, n) };
                        match kind {
                            BlockKind::Pure3Byte => {
                                // SAFETY: `Pure3Byte` block has `block.len() == chars.len() * 3` and all chars in `CJK_MIN..=CJK_MAX`.
                                unsafe {
                                    Self::emit_static_cut_all_pure3(
                                        sd,
                                        block,
                                        chars,
                                        byte_offset_in_sentence,
                                        block_unicode_start,
                                        &mut tokens,
                                    );
                                }
                            }
                            BlockKind::Bmp { .. } => {
                                // SAFETY: `next_block_stack` initialized `offsets_uninit[..n]` for `BlockKind::Bmp`.
                                let offsets =
                                    unsafe { std::slice::from_raw_parts(offsets_uninit.as_ptr() as *const u32, n) };
                                Self::emit_static_cut_all_bmp(
                                    sd,
                                    block,
                                    chars,
                                    offsets,
                                    byte_offset_in_sentence,
                                    block_unicode_start,
                                    &mut tokens,
                                );
                            }
                            BlockKind::NonBmp => unreachable!(),
                        }
                    }
                    Ok(Some((FastBlock::Unmatched(block), _))) => {
                        Self::emit_cut_all_unmatched(block, base, &mut unicode_offset, &mut tokens);
                    }
                }
            }
        }

        self.cut_all_tls(sentence, base, unicode_offset, &mut tokens);
        tokens
    }

    #[inline(always)]
    fn emit_cut_all_unmatched<'a>(
        block: &'a str,
        base: usize,
        unicode_offset: &mut usize,
        tokens: &mut Vec<Token<'a>>,
    ) {
        let bytes = block.as_bytes();
        let len = bytes.len();
        let block_byte_start = block.as_ptr() as usize - base;
        let mut i = 0;
        while i < len {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 && !is_skip_cut_all_byte(b) {
                let start_b = i;
                i += 1;
                while i < len && !is_skip_cut_all_byte(unsafe { *bytes.get_unchecked(i) }) {
                    i += 1;
                }
                let word = unsafe { block.get_unchecked(start_b..i) };
                let count = i - start_b;
                let bs = block_byte_start + start_b;
                let start = *unicode_offset;
                *unicode_offset = start + count;
                tokens.push(Token {
                    word,
                    start,
                    end: *unicode_offset,
                    byte_start: bs,
                    byte_end: bs + count,
                });
            } else {
                let clen = if b < 0x80 {
                    1
                } else if b < 0xE0 {
                    2
                } else if b < 0xF0 {
                    3
                } else {
                    4
                };
                let word = unsafe { block.get_unchecked(i..i + clen) };
                let bs = block_byte_start + i;
                let start = *unicode_offset;
                *unicode_offset = start + 1;
                tokens.push(Token {
                    word,
                    start,
                    end: *unicode_offset,
                    byte_start: bs,
                    byte_end: bs + clen,
                });
                i += clen;
            }
        }
    }

    #[inline(never)]
    fn cut_all_tls<'a>(&self, sentence: &'a str, base: usize, mut unicode_offset: usize, tokens: &mut Vec<Token<'a>>) {
        SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let Scratch { buf, .. } = &mut *scratch;
            let mut splitter = FastSplitter::<false>::new(sentence);

            while let Some(fb) = splitter.next_block(buf) {
                match fb {
                    FastBlock::Matched(block, kind) => {
                        let byte_offset_in_sentence = block.as_ptr() as usize - base;
                        let block_unicode_start = unicode_offset;
                        match &self.dict {
                            #[cfg(feature = "default-dict")]
                            Dict::Static(sd) => match kind {
                                BlockKind::Pure3Byte => {
                                    let chars = buf.chars_u16();
                                    unicode_offset += chars.len();
                                    // SAFETY: `Pure3Byte` block has `block.len() == chars.len() * 3` and all chars in `CJK_MIN..=CJK_MAX`.
                                    unsafe {
                                        Self::emit_static_cut_all_pure3(
                                            sd,
                                            block,
                                            chars,
                                            byte_offset_in_sentence,
                                            block_unicode_start,
                                            tokens,
                                        );
                                    }
                                }
                                BlockKind::Bmp { .. } => {
                                    let chars = buf.chars_u16();
                                    unicode_offset += chars.len();
                                    Self::emit_static_cut_all_bmp(
                                        sd,
                                        block,
                                        chars,
                                        buf.offsets(),
                                        byte_offset_in_sentence,
                                        block_unicode_start,
                                        tokens,
                                    );
                                }
                                BlockKind::NonBmp => {
                                    let chars = buf.chars_full();
                                    unicode_offset += chars.len();
                                    let mapped: Vec<u16> = chars
                                        .iter()
                                        .map(|&(_, c)| if (c as u32) < 0x1_0000 { c as u16 } else { 0xFFFF })
                                        .collect();
                                    // SAFETY: `PURE_CJK = false` has no range precondition on `mapped`.
                                    unsafe {
                                        sd.for_each_prefix_u16::<false>(&mapped, |idx, end| {
                                            let bs_rel = chars[idx].0 as usize;
                                            let be_rel = Self::byte_at_full(block, chars, end);
                                            let word = &block[bs_rel..be_rel];
                                            let bs = byte_offset_in_sentence + bs_rel;
                                            tokens.push(Token {
                                                word,
                                                start: block_unicode_start + idx,
                                                end: block_unicode_start + end,
                                                byte_start: bs,
                                                byte_end: bs + word.len(),
                                            });
                                        });
                                    }
                                }
                            },
                            Dict::Dynamic(dd) => {
                                buf.ensure_chars_full(kind);
                                let chars = buf.chars_full();
                                unicode_offset += chars.len();
                                dd.trie.for_each_prefix_at_every_char(chars, |idx, end, _| {
                                    let byte_start = chars[idx].0 as usize;
                                    let word = &block[byte_start..Self::byte_at_full(block, chars, end)];
                                    let bs = byte_offset_in_sentence + byte_start;
                                    tokens.push(Token {
                                        word,
                                        start: block_unicode_start + idx,
                                        end: block_unicode_start + end,
                                        byte_start: bs,
                                        byte_end: bs + word.len(),
                                    });
                                });
                            }
                        }
                    }
                    FastBlock::Unmatched(block) => {
                        Self::emit_cut_all_unmatched(block, base, &mut unicode_offset, tokens);
                    }
                }
            }
            scratch.release_if_huge();
        });
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    fn emit_static_search_grams<'a>(
        sd: &StaticDict,
        token: &Token<'a>,
        sub: &[u16],
        rel: impl Fn(usize) -> usize,
        new_words: &mut Vec<Token<'a>>,
    ) {
        let word = token.word;
        let char_count = sub.len();
        // Cache Depth-2 lookup results so 3-grams never re-probe Depth 1/2.
        let mut d2_cache: [Option<D2Slot>; 16] = [None; 16];
        for i in 0..char_count - 1 {
            let val2 = sd.lookup_d2(sub[i], sub[i + 1]);
            if i < 16 {
                d2_cache[i] = val2;
            }
            if let Some(v) = val2
                && v.is_word()
            {
                let r0 = rel(i);
                let gram = &word[r0..rel(i + 2)];
                let byte_start = token.byte_start + r0;
                new_words.push(Token {
                    word: gram,
                    start: token.start + i,
                    end: token.start + i + 2,
                    byte_start,
                    byte_end: byte_start + gram.len(),
                });
            }
        }
        if char_count > 3 {
            for i in 0..char_count - 2 {
                let val2 = if i < 16 {
                    d2_cache[i]
                } else {
                    sd.lookup_d2(sub[i], sub[i + 1])
                };
                if let Some(v) = val2 {
                    let node = v.d2_node();
                    let c3 = sub[i + 2];
                    if node != 0
                        && v.filter_matches(c3)
                        // SAFETY: `node` came from `v.d2_node()` on `sd` and is non-zero.
                        && let Some(v3) = unsafe { sd.lookup_d3(node, c3) }
                        && v3.is_word()
                    {
                        let r0 = rel(i);
                        let gram = &word[r0..rel(i + 3)];
                        let byte_start = token.byte_start + r0;
                        new_words.push(Token {
                            word: gram,
                            start: token.start + i,
                            end: token.start + i + 3,
                            byte_start,
                            byte_end: byte_start + gram.len(),
                        });
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn emit_search_token<'a>(&self, token: Token<'a>, block_ref: BlockRef<'_>, new_words: &mut Vec<Token<'a>>) {
        // Only scan for ASCII connectors when the block actually contains ASCII!
        let maybe_ascii = match block_ref {
            BlockRef::Pure3Byte { .. } => false,
            BlockRef::Bmp { has_ascii, .. } => has_ascii,
            BlockRef::NonBmp { .. } => true,
        };
        if maybe_ascii && token.word.as_bytes().iter().any(|&b| hmm::is_skip_connector(b)) {
            let mut offset = 0;
            for part in token.word.split(hmm::is_skip_connector_char) {
                if part.len() >= 2 && part.bytes().any(|b| b.is_ascii_alphabetic()) {
                    let byte_start = token.byte_start + offset;
                    new_words.push(Token {
                        word: part,
                        start: token.start + char_count(&token.word[..offset]),
                        end: token.start + char_count(&token.word[..offset + part.len()]),
                        byte_start,
                        byte_end: byte_start + part.len(),
                    });
                }
                offset += part.len() + 1;
            }
        }

        let word = token.word;
        let char_count = token.end - token.start;
        if char_count <= 2 {
            new_words.push(token);
            return;
        }

        match (&self.dict, block_ref) {
            #[cfg(feature = "default-dict")]
            (Dict::Static(sd), BlockRef::Pure3Byte { chars, start: x }) => {
                Self::emit_static_search_grams(sd, &token, &chars[x..x + char_count], |k| k * 3, new_words);
            }
            #[cfg(feature = "default-dict")]
            (
                Dict::Static(sd),
                BlockRef::Bmp {
                    chars,
                    offsets,
                    start: x,
                    ..
                },
            ) => {
                let base_off = offsets[x];
                let rel = |k: usize| {
                    if k == char_count {
                        word.len()
                    } else {
                        (offsets[x + k] - base_off) as usize
                    }
                };
                Self::emit_static_search_grams(sd, &token, &chars[x..x + char_count], rel, new_words);
            }
            (_, BlockRef::NonBmp { chars, start: x }) => {
                let rel = |k: usize| {
                    if k == char_count {
                        word.len()
                    } else {
                        (chars[x + k].0 - chars[x].0) as usize
                    }
                };
                let mut push_gram = |i: usize, len: usize| {
                    let found = match &self.dict {
                        #[cfg(feature = "default-dict")]
                        Dict::Static(sd) => {
                            let gram = &word[rel(i)..rel(i + len)];
                            sd.get_str(gram).is_some()
                        }
                        Dict::Dynamic(dd) => {
                            let gram_chars = chars[x + i..x + i + len].iter().map(|&(_, c)| c);
                            dd.trie.get_chars(gram_chars).is_some()
                        }
                    };
                    if found {
                        let r0 = rel(i);
                        let gram = &word[r0..rel(i + len)];
                        let byte_start = token.byte_start + r0;
                        new_words.push(Token {
                            word: gram,
                            start: token.start + i,
                            end: token.start + i + len,
                            byte_start,
                            byte_end: byte_start + gram.len(),
                        });
                    }
                };
                for i in 0..char_count - 1 {
                    push_gram(i, 2);
                }
                if char_count > 3 {
                    for i in 0..char_count - 2 {
                        push_gram(i, 3);
                    }
                }
            }
            (Dict::Dynamic(_), _) => {
                // Empty dynamic dict has no 2- or 3-gram dictionary entries.
            }
        }
        new_words.push(token);
    }

    /// Cut the input text in search mode
    pub fn cut_for_search<'a>(&self, sentence: &'a str, hmm: bool) -> Vec<Token<'a>> {
        let mut new_words = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |token, _, block| {
            if let Some(block_ref) = block {
                let is_short_pure3 = matches!(block_ref, BlockRef::Pure3Byte { .. }) && (token.end - token.start) <= 2;
                if !is_short_pure3 {
                    self.emit_search_token(token, block_ref, &mut new_words);
                    return;
                }
            }
            new_words.push(token);
        });
        new_words
    }

    /// Tokenize
    pub fn tokenize<'a>(&self, sentence: &'a str, mode: TokenizeMode, hmm: bool) -> Vec<Token<'a>> {
        match mode {
            TokenizeMode::Default => self.cut(sentence, hmm),
            TokenizeMode::Search => self.cut_for_search(sentence, hmm),
        }
    }

    /// Tag the input text
    pub fn tag<'a>(&'a self, sentence: &'a str, hmm: bool) -> Vec<Tag<'a>> {
        let mut tags = Vec::with_capacity(output_capacity(sentence));
        self.tag_each(sentence, hmm, |tag| tags.push(tag));
        tags
    }

    /// Resolve a token's tag using the hint from `cut_each`.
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
                    sd.tag_str(hint as u8)
                } else if is_unmatched {
                    // Default dictionary contains no single unmatched punctuation/whitespace tokens.
                    "x"
                } else {
                    match sd.get_str(word) {
                        Some((_, tag_id)) => sd.tag_str(tag_id),
                        None => self.guess_tag(word),
                    }
                }
            }
            Dict::Dynamic(dd) => {
                let word_id = if hint != NO_MATCH {
                    Some(hint)
                } else {
                    dd.trie.get(word)
                };
                match word_id {
                    Some(id) => &dd.tags[dd.records[id as usize].tag as usize],
                    None => self.guess_tag(word),
                }
            }
        }
    }

    /// Tag `sentence` and hand each tagged word to `emit` in order.
    #[inline(always)]
    fn tag_each<'a>(&'a self, sentence: &'a str, hmm: bool, mut emit: impl FnMut(Tag<'a>)) {
        self.cut_each(sentence, hmm, |token, hint, block| {
            let word = token.word;
            let tag = self.resolve_tag(word, hint, block.is_none());
            emit(Tag {
                word,
                tag,
                start: token.start,
                end: token.end,
                byte_start: token.byte_start,
                byte_end: token.byte_end,
            });
        });
    }

    /// Returns the POS tag of `word`.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn tag_of<'a>(&'a self, word: &str) -> &'a str {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => match sd.get_str(word) {
                Some((_, tag_id)) => sd.tag_str(tag_id),
                None => self.guess_tag(word),
            },
            Dict::Dynamic(dd) => match dd.trie.get(word) {
                Some(word_id) => &dd.tags[dd.records[word_id as usize].tag as usize],
                None => self.guess_tag(word),
            },
        }
    }

    /// Guess the POS tag for an OOV word.
    fn guess_tag(&self, word: &str) -> &'static str {
        let mut eng = 0usize;
        let mut m = 0usize;
        let mut has_non_ascii = false;
        for &b in word.as_bytes() {
            if b < 0x80 {
                if b.is_ascii_alphanumeric() {
                    eng += 1;
                    if b.is_ascii_digit() {
                        m += 1;
                    }
                }
            } else {
                has_non_ascii = true;
            }
        }
        if eng > 0 {
            return if eng == m { "m" } else { "eng" };
        }

        #[cfg(feature = "default-dict")]
        if has_non_ascii && word.chars().any(is_cjk) {
            return posseg::guess_tag(word);
        }
        #[cfg(not(feature = "default-dict"))]
        let _ = has_non_ascii;

        "x"
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "default-dict")]
    use super::TokenizeMode;
    use super::{Jieba, SplitByCharacterClass, SplitState, is_han_default};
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
        let splitter = SplitByCharacterClass::new(
            "👪 PS: 我觉得开源有一个好处，就是能够敦促自己不断改进 👪，避免敞帚自珍",
            is_han_default,
        );
        for state in splitter {
            match state {
                SplitState::Matched(_) => {
                    let block = state.as_str();
                    assert!(!block.is_empty());
                }
                SplitState::Unmatched(_) => {
                    let block = state.as_str();
                    assert!(!block.is_empty());
                }
            }
        }
    }

    #[test]
    fn test_split_matches_against_unicode_sip() {
        let splitter = SplitByCharacterClass::new("讥䶯䶰䶱䶲䶳䶴䶵𦡦", is_han_default);

        let result: Vec<&str> = splitter.map(|x| x.as_str()).collect();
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
