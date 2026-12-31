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
//! # #[cfg(all(feature = "default-dict", feature = "tfidf"))] {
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
//! # #[cfg(all(feature = "default-dict", feature = "textrank"))] {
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
//! * `default-dict` embeds the dictionary from Python jieba and is enabled by default.
//! * `extra-dict` adds contemporary terms such as 云计算 and 运维 to the embedded dictionary.
//!   It enables `default-dict` and is off by default.
//! * `tfidf` feature enables TF-IDF keywords extractor
//! * `textrank` feature enables TextRank keywords extractor
//!
//! ```toml
//! [dependencies]
//! jieba-rs = { version = "0.12", features = ["tfidf", "textrank"] }
//! ```

use std::collections::HashMap;
use std::fmt;
use std::io::BufRead;
#[cfg(feature = "default-dict")]
use std::mem::MaybeUninit;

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

mod dict;
mod errors;
mod hmm;
#[cfg(any(feature = "tfidf", feature = "textrank"))]
mod keywords;
mod posseg;
#[cfg(feature = "default-dict")]
mod posseg_format;
mod scratch;
mod simd;
mod splitter;
#[cfg(feature = "default-dict")]
mod static_dict;
mod trie;
mod unicode;

/// Benchmark support only, not part of the public API.
#[doc(hidden)]
#[cfg(feature = "default-dict")]
pub fn __bench_load_posseg_data() -> impl Sized {
    posseg::load_posseg_data()
}

#[cfg(feature = "default-dict")]
include_flate::flate!(static DEFAULT_DICT: str from "src/data/dict.txt" with zstd);

#[cfg(feature = "extra-dict")]
static EXTRA_DICT: &str = include_str!("data/extra_dict.txt");

#[cfg(feature = "default-dict")]
fn default_dicts() -> impl Iterator<Item = &'static str> {
    [
        DEFAULT_DICT.as_str(),
        #[cfg(feature = "extra-dict")]
        EXTRA_DICT,
    ]
    .into_iter()
}

#[cfg(feature = "default-dict")]
use dict::StaticRouteScratch;
pub(crate) use dict::TagHint;
use dict::{Dict, DynamicDict, take_dyn_scratch};
#[cfg(feature = "default-dict")]
use splitter::BLOCK_STACK_CAP;
use splitter::{BlockBuf, FastBlock, FastSplitter, MatchedBlock};
#[cfg(feature = "default-dict")]
use static_dict::{RouteStep as StaticRouteStep, StaticDict};
use unicode::{char_count, is_skip_connector, utf8_char_len};

/// Position of an emitted token inside its originating matched block.
#[derive(Clone, Copy)]
pub(crate) struct MatchedPos<'a, 'b> {
    pub(crate) block: &'b MatchedBlock<'a, 'b>,
    pub(crate) char_idx: usize,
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

/// Jieba Chinese word segmenter.
#[derive(Clone)]
pub struct Jieba {
    dict: Dict,
    hmm_model: Option<HmmModel>,
}

impl fmt::Debug for Jieba {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (records_len, total) = self.dict.stats();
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

/// Emit chars `from..to` of a block, which no dictionary word covers: ASCII words and numbers
/// whole, every other character on its own.
fn emit_uncovered<'a>(
    b: &MatchedBlock<'a, '_>,
    from: usize,
    to: usize,
    char_start: usize,
    block_byte_start: usize,
    tokens: &mut Vec<Token<'a>>,
) {
    let mut x = from;
    while x < to {
        let mut y = x + 1;
        while y < to && b.splits_ascii_word(y) {
            y += 1;
        }
        tokens.push(tok(
            b.slice(x, y),
            char_start + x,
            char_start + y,
            block_byte_start + b.byte_at(x),
        ));
        x = y;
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
fn walk_blocks<'a, E: FnMut(Token<'a>, TagHint, Option<MatchedPos<'a, '_>>)>(
    sentence: &'a str,
    emit: &mut E,
    mut on_matched: impl FnMut(&MatchedBlock<'a, '_>, usize, &mut usize, &mut E),
) {
    let base = sentence.as_ptr() as usize;
    let mut char_offset = 0;
    let mut buf = BlockBuf::new();
    let mut splitter = FastSplitter::new(sentence);
    while let Some(fb) = splitter.next_block(&mut buf) {
        match fb {
            FastBlock::Matched(b) => on_matched(&b, base, &mut char_offset, emit),
            FastBlock::Unmatched(block) => {
                emit_unmatched(block, base, &mut char_offset, |t| emit(t, TagHint::NONE, None));
            }
        }
    }
}

impl Jieba {
    /// Create a new instance with an empty dictionary.
    pub fn empty() -> Self {
        Jieba {
            dict: Dict::empty(),
            hmm_model: None,
        }
    }

    /// Create a new instance with the embedded default dictionary (`default-dict` feature).
    #[cfg(feature = "default-dict")]
    pub fn new() -> Self {
        Jieba {
            dict: Dict::default_static(),
            hmm_model: None,
        }
    }

    /// Create a new instance loaded from `dict`.
    pub fn with_dict<R: BufRead>(dict: &mut R) -> Result<Self, Error> {
        let mut instance = Self::empty();
        instance.load_dict(dict)?;
        Ok(instance)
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
        self.dict.load_default_dict();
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
        self.dict.clear();
    }

    /// Add `word` to the dictionary (using `suggest_freq` if `freq` is `None`), returning its frequency.
    pub fn add_word(&mut self, word: &str, freq: Option<usize>, tag: Option<&str>) -> usize {
        if word.is_empty() {
            return 0;
        }
        let freq = freq.unwrap_or_else(|| self.suggest_freq(word));
        self.dict.add_word(word, freq, tag);
        freq
    }

    /// Return whether `word` exists in the dictionary.
    pub fn has_word(&self, word: &str) -> bool {
        self.dict.has_word(word)
    }

    /// Merge dictionary entries from `dict` into the current dictionary.
    pub fn load_dict<R: BufRead>(&mut self, dict: &mut R) -> Result<(), Error> {
        self.dict.load_dict(dict)
    }

    fn get_word_freq(&self, word: &str, default: usize) -> usize {
        self.dict.word_freq(word, default)
    }

    /// Suggest a word frequency to force `segment` to be joined or split.
    pub fn suggest_freq(&self, segment: &str) -> usize {
        let logtotal = self.dict.log_total();
        let logfreq = self
            .cut(segment, false)
            .iter()
            .fold(0f64, |f, t| f + (self.get_word_freq(t.word, 1) as f64).ln() - logtotal);
        std::cmp::max(
            ((logfreq + logtotal).exp() as usize).saturating_add(1),
            self.get_word_freq(segment, 1),
        )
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
        words: &mut impl FnMut(&'a str, TagHint, usize, usize),
    ) {
        let mut pos = x;
        let mut sink = |w: &'a str, count: usize| {
            words(w, TagHint::NONE, count, pos);
            pos += count;
        };
        match &self.hmm_model {
            Some(m) => hmm::cut_block(b, x, y, &mut sink, m),
            None => hmm::cut_block(b, x, y, &mut sink, &hmm::BuiltinHmm),
        }
    }

    /// Walk DP route steps across a matched block and emit tokens.
    ///
    /// Consecutive 1-character steps are buffered in `left..x`:
    /// - When `HMM == false`, only ASCII alphanumerics are buffered so runs like
    ///   `abc123` stay merged into one token.
    /// - When `HMM == true`, all 1-character steps are buffered; a multi-char run
    ///   is delegated to HMM unless the whole run is already in the dictionary
    ///   (in which case each character is emitted individually, matching Python jieba).
    #[inline(always)]
    fn emit_steps<'a, const HMM: bool>(
        &self,
        b: &MatchedBlock<'a, '_>,
        byte_at: impl Fn(usize) -> usize,
        step_at: impl Fn(usize) -> (usize, TagHint),
        in_dict: impl Fn(usize, usize) -> bool,
        sink: &mut impl FnMut(&'a str, TagHint, usize, usize),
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
        let mut x = 0;
        let mut left = None;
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
                    let buffered_hint = if x - s == 1 { step_at(s).1 } else { TagHint::NONE };
                    sink(slice(s, x), buffered_hint, x - s, s);
                } else if !in_dict(s, x) {
                    self.hmm_cut(b, s, x, sink);
                } else {
                    for p in s..x {
                        sink(slice(p, p + 1), step_at(p).1, 1, p);
                    }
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
        emit: &mut impl FnMut(Token<'a>, TagHint, Option<MatchedPos<'a, '_>>),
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
                (s.len(), TagHint::from_static_tag(s.tag_id()))
            };
            let in_dict = |x, y| sd.get_u16_iter(b.chars[x..y].iter().copied()).is_some();
            let mut sink = |w: &'a str, hint: TagHint, c: usize, char_idx: usize| {
                emit(
                    Self::make_token(w, base, char_offset, c),
                    hint,
                    Some(MatchedPos { block: b, char_idx }),
                );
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
        mut emit: impl FnMut(Token<'a>, TagHint, Option<MatchedPos<'a, '_>>),
    ) {
        let mut scratch = take_dyn_scratch();
        walk_blocks(sentence, &mut emit, |b, base, char_offset, emit| {
            scratch.chars.clear();
            scratch.chars.extend(b.text.char_indices().map(|(o, c)| (o as u32, c)));
            let dict::DynScratch { chars, route } = &mut *scratch;
            dd.calc(chars, route);
            let step_at = |x: usize| (route[x].end - x, route[x].hint);
            let in_dict = |x, y| dd.contains_live(b.slice(x, y));
            let mut sink = |w: &'a str, hint: TagHint, c: usize, char_idx: usize| {
                emit(
                    Self::make_token(w, base, char_offset, c),
                    hint,
                    Some(MatchedPos { block: b, char_idx }),
                );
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
        mut emit: impl FnMut(Token<'a>, TagHint, Option<MatchedPos<'a, '_>>),
    ) {
        match &self.dict {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) if hmm => self.cut_static_loop::<true>(sd, sentence, &mut emit),
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => self.cut_static_loop::<false>(sd, sentence, &mut emit),
            Dict::Dynamic(dd) if dd.is_empty() && hmm => {
                walk_blocks(sentence, &mut emit, |b, base, char_offset, emit| {
                    let mut sink = |w: &'a str, hint: TagHint, c: usize, char_idx: usize| {
                        emit(
                            Self::make_token(w, base, char_offset, c),
                            hint,
                            Some(MatchedPos { block: b, char_idx }),
                        );
                    };
                    if b.chars.len() == 1 {
                        sink(b.text, TagHint::NONE, 1, 0);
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

    /// Cut `sentence`, returning all possible dictionary words.
    ///
    /// Text that no dictionary word covers is kept too: ASCII words and numbers whole,
    /// everything else one character at a time.
    pub fn cut_all<'a>(&self, sentence: &'a str) -> Vec<Token<'a>> {
        let base = sentence.as_ptr() as usize;
        let mut char_offset = 0;
        let mut buf = BlockBuf::new();
        let mut tokens = Vec::with_capacity(output_capacity(sentence));
        // Blocks include ASCII, so that words like `T恤` and `AT&T` can be found.
        let mut splitter = FastSplitter::new(sentence);

        while let Some(fb) = splitter.next_block(&mut buf) {
            match fb {
                FastBlock::Matched(b) => {
                    let block_byte_start = b.text.as_ptr() as usize - base;
                    let char_start = char_offset;
                    let len = b.chars.len();
                    char_offset += len;
                    // Most of English text: only the whole block could be a word, and it is one token anyway.
                    if b.has_ascii && b.text.len() == len && b.text.bytes().all(|c| c.is_ascii_alphanumeric()) {
                        tokens.push(tok(b.text, char_start, char_offset, block_byte_start));
                        continue;
                    }
                    let mut covered = 0;
                    self.dict.for_each_prefix_in_block(&b, &mut |i, e, r0, r1| {
                        // `小S` is a word, but not in `小SUV`.
                        if b.has_ascii && (b.splits_ascii_word(i) || b.splits_ascii_word(e)) {
                            return;
                        }
                        if covered < i {
                            emit_uncovered(&b, covered, i, char_start, block_byte_start, &mut tokens);
                        }
                        // SAFETY: `r0..r1` is a valid char-boundary range inside `b.text`.
                        tokens.push(tok(
                            unsafe { b.text.get_unchecked(r0..r1) },
                            char_start + i,
                            char_start + e,
                            block_byte_start + r0,
                        ));
                        covered = covered.max(e);
                    });
                    if covered < len {
                        emit_uncovered(&b, covered, len, char_start, block_byte_start, &mut tokens);
                    }
                }
                FastBlock::Unmatched(block) => {
                    emit_unmatched(block, base, &mut char_offset, |t| tokens.push(t));
                }
            }
        }
        tokens
    }

    #[inline(never)]
    fn emit_search_token<'a>(&self, token: Token<'a>, pos: MatchedPos<'a, '_>, out: &mut Vec<Token<'a>>) {
        let MatchedPos { block: b, char_idx: x } = pos;
        let word_bytes = token.word.as_bytes();
        let has_connector = b.has_ascii && word_bytes.iter().any(|&c| is_skip_connector(c));
        let is_search_part = |s: &str| s.len() >= 2 && s.bytes().any(|c| c.is_ascii_alphabetic());
        if has_connector {
            let mut off = 0;
            for part in token.word.split(['.', '_', '-']) {
                if is_search_part(part) {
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
            let rel_start = gram.as_ptr() as usize - token.word.as_ptr() as usize;
            // Skip subgrams that coincide with a connector-separated part already emitted above.
            if has_connector {
                let rel_end = rel_start + gram.len();
                let left_ok = rel_start == 0 || is_skip_connector(word_bytes[rel_start - 1]);
                let right_ok = rel_end == word_bytes.len() || is_skip_connector(word_bytes[rel_end]);
                if left_ok && right_ok && is_search_part(gram) && !gram.bytes().any(is_skip_connector) {
                    return;
                }
            }
            out.push(tok(
                gram,
                token.start + i,
                token.start + i + len,
                token.byte_start + rel_start,
            ));
        };
        self.dict.for_each_search_subgram(b, x, n, &mut push_gram);
        out.push(token);
    }

    /// Cut `sentence` in search mode (also emitting shorter dictionary sub-words).
    #[inline]
    pub fn cut_for_search<'a>(&self, sentence: &'a str, hmm: bool) -> Vec<Token<'a>> {
        let mut out = Vec::with_capacity(output_capacity(sentence));
        self.cut_each(sentence, hmm, |token, _, matched| {
            if let Some(pos) = matched
                && (pos.block.has_ascii || token.end - token.start > 2)
            {
                self.emit_search_token(token, pos, &mut out);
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
        self.cut_each(sentence, hmm, |t, hint, matched| {
            tags.push(Tag {
                word: t.word,
                tag: self.resolve_tag(t.word, hint, matched.is_none()),
                start: t.start,
                end: t.end,
                byte_start: t.byte_start,
                byte_end: t.byte_end,
            });
        });
        tags
    }

    #[inline(always)]
    pub(crate) fn resolve_tag<'a>(&'a self, word: &str, hint: TagHint, is_unmatched: bool) -> &'a str {
        self.dict.resolve_tag(word, hint, is_unmatched, |w| self.guess_tag(w))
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
        if !word.is_ascii() && word.chars().any(unicode::is_cjk) {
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
        assert_eq!(jieba.has_word("运维"), cfg!(feature = "extra-dict"));
        assert!(!jieba.has_word("不存在的词"));
    }

    #[test]
    fn test_split_matches() {
        let mut buf = BlockBuf::new();
        let mut splitter = FastSplitter::new("👪 PS: 我觉得开源有一个好处，就是能够敦促自己不断改进 👪，避免敞帚自珍");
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
        let mut splitter = FastSplitter::new("讥䶯䶰䶱䶲䶳䶴䶵𦡦");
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
        let words: Vec<&str> = jieba.cut_all("a\n\nb\r\nc").iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["a", "\n", "\n", "b", "\r\n", "c"]);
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

    fn token_tuples<'a>(tokens: Vec<super::Token<'a>>) -> Vec<(&'a str, usize, usize, usize, usize)> {
        tokens
            .into_iter()
            .map(|t| (t.word, t.start, t.end, t.byte_start, t.byte_end))
            .collect()
    }

    #[test]
    fn test_cut_all_empty_dict_and_mixed_ascii_cjk() {
        let empty = Jieba::empty();
        assert_eq!(
            token_tuples(empty.cut_all("中国")),
            vec![("中", 0, 1, 0, 3), ("国", 1, 2, 3, 6)]
        );
        assert_eq!(
            token_tuples(empty.cut_all("abc中国def")),
            vec![
                ("abc", 0, 3, 0, 3),
                ("中", 3, 4, 3, 6),
                ("国", 4, 5, 6, 9),
                ("def", 5, 8, 9, 12),
            ]
        );
        assert_eq!(
            token_tuples(empty.cut_all("abc𦡦中def")),
            vec![
                ("abc", 0, 3, 0, 3),
                ("𦡦", 3, 4, 3, 7),
                ("中", 4, 5, 7, 10),
                ("def", 5, 8, 10, 13),
            ]
        );

        let mut partial = Jieba::empty();
        partial.add_word("中国", Some(10), None);
        assert_eq!(token_tuples(partial.cut_all("中国")), vec![("中国", 0, 2, 0, 6)]);
        assert_eq!(
            token_tuples(partial.cut_all("我中国啊")),
            vec![("我", 0, 1, 0, 3), ("中国", 1, 3, 3, 9), ("啊", 3, 4, 9, 12)]
        );
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_all_words_mixing_ascii_and_cjk() {
        let mut jieba = Jieba::new();
        assert_eq!(
            token_tuples(jieba.cut_all("一件T恤")),
            vec![
                ("一", 0, 1, 0, 3),
                ("一件", 0, 2, 0, 6),
                ("件", 1, 2, 3, 6),
                ("T恤", 2, 4, 6, 10),
                ("恤", 3, 4, 7, 10),
            ]
        );
        assert_eq!(
            token_tuples(jieba.cut_all("AT&T的IP地址, ok")),
            vec![
                ("AT&T", 0, 4, 0, 4),
                ("的", 4, 5, 4, 7),
                ("IP地址", 5, 9, 7, 15),
                ("地", 7, 8, 9, 12),
                ("地址", 7, 9, 9, 15),
                ("址", 8, 9, 12, 15),
                (",", 9, 10, 15, 16),
                (" ", 10, 11, 16, 17),
                ("ok", 11, 13, 17, 19),
            ]
        );

        jieba.add_word("超敏C反应蛋白", None, None);
        let tokens = jieba.cut_all("超敏C反应蛋白是什么, java好学吗?,小潘老板都学Python");
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["超", "超敏", "超敏C反应蛋白", "敏", "反", "反应", "应", "蛋", "蛋白", "白", "是", "什", "什么", "么", ",", " ", "java", "好", "好学", "学", "吗", "?", ",", "小", "潘", "老", "老板", "板", "都", "学", "Python"]"#]]
            .assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_cut_all_keeps_ascii_words_and_numbers_whole() {
        let mut jieba = Jieba::empty();
        for word in ["T恤", "小S", "1号店", "ai"] {
            jieba.add_word(word, Some(10), None);
        }
        for (sentence, expected) in [
            ("小SUV", vec!["小", "SUV"]),
            ("小S", vec!["小S"]),
            ("11号店", vec!["11", "号", "店"]),
            ("ABCT恤", vec!["ABCT", "恤"]),
            ("裤+T恤", vec!["裤", "+", "T恤"]),
            ("shirt+T恤", vec!["shirt", "+", "T恤"]),
            ("1+1号店", vec!["1", "+", "1号店"]),
            ("email ai", vec!["email", " ", "ai"]),
        ] {
            let tokens = jieba.cut_all(sentence);
            let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
            assert_eq!(words, expected, "{sentence}");
        }
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_all_oov_rare_cjk() {
        let jieba = Jieba::new();
        assert_eq!(token_tuples(jieba.cut_all("龘")), vec![("龘", 0, 1, 0, 3)]);
        assert_eq!(
            token_tuples(jieba.cut_all("我龘你")),
            vec![("我", 0, 1, 0, 3), ("龘", 1, 2, 3, 6), ("你", 2, 3, 6, 9)]
        );
        assert_eq!(
            token_tuples(jieba.cut_all("你好𦡦世界")),
            vec![
                ("你", 0, 1, 0, 3),
                ("你好", 0, 2, 0, 6),
                ("好", 1, 2, 3, 6),
                ("𦡦", 2, 3, 6, 10),
                ("世", 3, 4, 10, 13),
                ("世界", 3, 5, 10, 16),
                ("界", 4, 5, 13, 16),
            ]
        );
        assert_eq!(
            token_tuples(jieba.cut_all("abc我龘𦡦你def")),
            vec![
                ("abc", 0, 3, 0, 3),
                ("我", 3, 4, 3, 6),
                ("龘", 4, 5, 6, 9),
                ("𦡦", 5, 6, 9, 13),
                ("你", 6, 7, 13, 16),
                ("def", 7, 10, 16, 19),
            ]
        );
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_hmm_rare_cjk_apart() {
        // Ideographs outside the HMM range: U+3400, U+9FF0, U+F900, U+26866.
        let jieba = Jieba::new();
        for s in [
            "我㐀𦡦你",
            "\u{3400}\u{9FF0}\u{F900}",
            "a-㐀𦡦.b",
            "_𦡦",
            "\u{9FD6}\u{9FD7}\u{9FD8}\u{9FD9}",
            "䶯䶰䶱䶲䶳䶴䶵",
            "𠀀𠀁𠀂𦡦𦡦",
        ] {
            let hmm: Vec<&str> = jieba.cut(s, true).iter().map(|t| t.word).collect();
            let no_hmm: Vec<&str> = jieba.cut(s, false).iter().map(|t| t.word).collect();
            assert_eq!(hmm, no_hmm, "{s}");
        }
        assert_eq!(
            token_tuples(jieba.cut("a-㐀𦡦.b", true)),
            vec![
                ("a", 0, 1, 0, 1),
                ("-", 1, 2, 1, 2),
                ("㐀", 2, 3, 2, 5),
                ("𦡦", 3, 4, 5, 9),
                (".", 4, 5, 9, 10),
                ("b", 5, 6, 10, 11),
            ]
        );
        assert_eq!(
            token_tuples(jieba.cut("䶯+#&䶰---䶱", true)),
            vec![
                ("䶯", 0, 1, 0, 3),
                ("+#&", 1, 4, 3, 6),
                ("䶰", 4, 5, 6, 9),
                ("---", 5, 8, 9, 12),
                ("䶱", 8, 9, 12, 15),
            ]
        );
    }

    #[test]
    #[cfg(feature = "extra-dict")]
    fn test_extra_dict_compound_boundaries() {
        let jieba = Jieba::new();
        for (sentence, expected) in [
            ("发短视频", vec!["发", "短视频"]),
            ("缩短视频", vec!["缩短", "视频"]),
            ("智能体能调用工具", vec!["智能体", "能", "调用", "工具"]),
            ("智能体温计", vec!["智能", "体温计"]),
            ("大模型提示词", vec!["大模型", "提示词"]),
            ("系统提示词库尚未加载", vec!["系统", "提示", "词库", "尚未", "加载"]),
            ("非遗传承人", vec!["非遗", "传承人"]),
            ("非遗传因素", vec!["非", "遗传", "因素"]),
            ("播客网站", vec!["播客", "网站"]),
            ("直播客服", vec!["直播", "客服"]),
            ("想吐槽一下", vec!["想", "吐槽", "一下"]),
            ("成立了电竞社团", vec!["成立", "了", "电竞", "社团"]),
            ("央企入职培训", vec!["央企", "入职", "培训"]),
            ("进入职场", vec!["进入", "职场"]),
            ("移动端应用", vec!["移动端", "应用"]),
            ("请移动端点", vec!["请", "移动", "端点"]),
            ("博主打出租车", vec!["博主", "打", "出租车"]),
            ("碎片化阅读", vec!["碎片化", "阅读"]),
            ("沉浸式体验", vec!["沉浸式", "体验"]),
            ("很淡定", vec!["很", "淡定"]),
            ("常态化管理", vec!["常态化", "管理"]),
            ("定制化服务", vec!["定制化", "服务"]),
            ("熊孩子捣乱", vec!["熊孩子", "捣乱"]),
            ("运维而不是开发", vec!["运维", "而", "不是", "开发"]),
            ("做运维", vec!["做", "运维"]),
            ("春运维护交通秩序", vec!["春运", "维护", "交通秩序"]),
        ] {
            for hmm in [false, true] {
                let words: Vec<_> = jieba.cut(sentence, hmm).into_iter().map(|t| t.word).collect();
                assert_eq!(words, expected, "{sentence}, hmm={hmm}");
            }
        }

        // HMM may join 微 and 博, but 博主 must not cross the boundary before 主页.
        for hmm in [false, true] {
            let tokens = jieba.cut("微博主页", hmm);
            assert!(!tokens.iter().any(|t| t.word == "博主"), "微博主页, hmm={hmm}");
        }
    }

    #[test]
    #[cfg(feature = "extra-dict")]
    fn test_extra_dict_entries_are_disjoint_and_well_formed() {
        let default_words: rustc_hash::FxHashSet<&str> = crate::DEFAULT_DICT
            .lines()
            .filter_map(|line| line.split_ascii_whitespace().next())
            .collect();

        let mut prev_word = "";
        for line in crate::EXTRA_DICT.lines() {
            let parts: Vec<&str> = line.split_ascii_whitespace().collect();
            assert_eq!(parts.len(), 3, "{line}");
            let [word, freq_str, tag] = [parts[0], parts[1], parts[2]];
            assert!(freq_str.bytes().all(|b| b.is_ascii_digit()), "{line}");
            let freq: u32 = freq_str.parse().expect("valid u32 frequency");
            assert!(freq > 0 && !tag.is_empty(), "{line}");
            assert!(
                word.chars().all(|c| u16::try_from(c as u32).is_ok()) && word.chars().count() <= usize::from(u8::MAX),
                "{line}"
            );
            assert!(prev_word < word && !default_words.contains(word), "{line}");
            prev_word = word;
        }
        assert!(!prev_word.is_empty());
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
    fn test_cut_for_search_no_duplicate_connector_subwords_default_dict() {
        let mut jieba = Jieba::new();
        jieba.add_word("C++-11", Some(100), None);
        jieba.add_word("C++-C#", Some(100), None);
        for hmm in [false, true] {
            let cpp11: Vec<(&str, usize, usize, usize, usize)> = jieba
                .cut_for_search("C++-11", hmm)
                .into_iter()
                .map(|t| (t.word, t.start, t.end, t.byte_start, t.byte_end))
                .collect();
            assert_eq!(cpp11, vec![("C++", 0, 3, 0, 3), ("C++-11", 0, 6, 0, 6)], "hmm={hmm}");

            let cpp_cs: Vec<(&str, usize, usize, usize, usize)> = jieba
                .cut_for_search("C++-C#", hmm)
                .into_iter()
                .map(|t| (t.word, t.start, t.end, t.byte_start, t.byte_end))
                .collect();
            assert_eq!(
                cpp_cs,
                vec![("C++", 0, 3, 0, 3), ("C#", 4, 6, 4, 6), ("C++-C#", 0, 6, 0, 6)],
                "hmm={hmm}"
            );
        }
    }

    #[test]
    fn test_cut_for_search_no_duplicate_connector_subwords_custom_dict() {
        let mut jieba = Jieba::empty();
        jieba.add_word("ai", Some(100), None);
        jieba.add_word("ai-agent", Some(100), None);
        jieba.add_word("ai-ai", Some(100), None);
        jieba.add_word("12", Some(100), None);
        jieba.add_word("ai-12", Some(100), None);
        jieba.add_word("中a", Some(100), None);
        jieba.add_word("中a-bc", Some(100), None);
        jieba.add_word("we", Some(100), None);
        jieba.add_word("well-known", Some(100), None);
        jieba.add_word("a-b", Some(100), None);
        jieba.add_word("b-c", Some(100), None);
        jieba.add_word("a-b-c", Some(100), None);
        jieba.add_word("go", Some(100), None);
        jieba.add_word("py", Some(100), None);
        jieba.add_word("rs", Some(100), None);
        jieba.add_word("ai.go_py-rs", Some(100), None);
        jieba.add_word("ab", Some(100), None);
        jieba.add_word("ab.cd_ef-ab.cd_ef", Some(100), None);

        fn spans<'a>(jieba: &Jieba, sentence: &'a str, hmm: bool) -> Vec<(&'a str, usize, usize, usize, usize)> {
            jieba
                .cut_for_search(sentence, hmm)
                .into_iter()
                .map(|t| (t.word, t.start, t.end, t.byte_start, t.byte_end))
                .collect()
        }

        for hmm in [false, true] {
            // Exact reproducer from custom dict: "ai" must appear once.
            assert_eq!(
                spans(&jieba, "ai-agent", hmm),
                vec![("ai", 0, 2, 0, 2), ("agent", 3, 8, 3, 8), ("ai-agent", 0, 8, 0, 8)],
                "ai-agent hmm={hmm}"
            );
            // Same word at distinct offsets must keep both occurrences once each.
            assert_eq!(
                spans(&jieba, "ai-ai", hmm),
                vec![("ai", 0, 2, 0, 2), ("ai", 3, 5, 3, 5), ("ai-ai", 0, 5, 0, 5)],
                "ai-ai hmm={hmm}"
            );
            // Purely numeric dict part is skipped by connector split, so subgram still emits it once.
            assert_eq!(
                spans(&jieba, "ai-12", hmm),
                vec![("ai", 0, 2, 0, 2), ("12", 3, 5, 3, 5), ("ai-12", 0, 5, 0, 5)],
                "ai-12 hmm={hmm}"
            );
            // Multi-byte UTF-8 mixed with ASCII alpha and connector; "中a" is not duplicated,
            // while the distinct connector-containing subgram "a-b" is retained.
            assert_eq!(
                spans(&jieba, "中a-bc", hmm),
                vec![
                    ("中a", 0, 2, 0, 4),
                    ("bc", 3, 5, 5, 7),
                    ("a-b", 1, 4, 3, 6),
                    ("中a-bc", 0, 5, 0, 7),
                ],
                "中a-bc hmm={hmm}"
            );
            // Proper 2-char subgram inside a longer part is retained.
            assert_eq!(
                spans(&jieba, "well-known", hmm),
                vec![
                    ("well", 0, 4, 0, 4),
                    ("known", 5, 10, 5, 10),
                    ("we", 0, 2, 0, 2),
                    ("well-known", 0, 10, 0, 10),
                ],
                "well-known hmm={hmm}"
            );
            // 3-char subgrams containing connectors are retained once.
            assert_eq!(
                spans(&jieba, "a-b-c", hmm),
                vec![("a-b", 0, 3, 0, 3), ("b-c", 2, 5, 2, 5), ("a-b-c", 0, 5, 0, 5)],
                "a-b-c hmm={hmm}"
            );
            // Mixed connectors ('.', '_', '-').
            assert_eq!(
                spans(&jieba, "ai.go_py-rs", hmm),
                vec![
                    ("ai", 0, 2, 0, 2),
                    ("go", 3, 5, 3, 5),
                    ("py", 6, 8, 6, 8),
                    ("rs", 9, 11, 9, 11),
                    ("ai.go_py-rs", 0, 11, 0, 11),
                ],
                "ai.go_py-rs hmm={hmm}"
            );
            // Repeated part across a longer token with multiple connectors.
            assert_eq!(
                spans(&jieba, "ab.cd_ef-ab.cd_ef", hmm),
                vec![
                    ("ab", 0, 2, 0, 2),
                    ("cd", 3, 5, 3, 5),
                    ("ef", 6, 8, 6, 8),
                    ("ab", 9, 11, 9, 11),
                    ("cd", 12, 14, 12, 14),
                    ("ef", 15, 17, 15, 17),
                    ("ab.cd_ef-ab.cd_ef", 0, 17, 0, 17),
                ],
                "ab.cd_ef-ab.cd_ef hmm={hmm}"
            );
        }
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

    /// A failed `load_dict` must leave the dictionary completely untouched:
    /// no entry from the successfully parsed prefix may be applied.
    #[test]
    fn test_load_dict_failure_leaves_empty_dict_untouched() {
        let mut jieba = Jieba::empty();
        let before = jieba.dict.stats();
        let ret = jieba.load_dict(&mut BufReader::new("foo 100\nbar bad\n".as_bytes()));
        assert!(ret.is_err());
        // The first line parsed fine, but the whole load failed, so nothing
        // may have been applied.
        assert!(!jieba.has_word("foo"));
        assert!(!jieba.has_word("bar"));
        assert_eq!(jieba.dict.stats(), before);
        // Segmentation must be identical to a dictionary that was never loaded.
        assert_eq!(jieba.cut("foo bar", false), Jieba::empty().cut("foo bar", false));
        // A later `add_word` must not panic and must see consistent totals.
        jieba.add_word("foo", Some(1), None);
        assert!(jieba.has_word("foo"));
        assert_eq!(jieba.dict.stats(), (1, 1));
    }

    /// Same as above, but starting from the default dictionary: the first line
    /// has a frequency exceeding the default dictionary total, which used to
    /// underflow the running total in `add_word`.
    #[test]
    #[cfg(feature = "default-dict")]
    fn test_load_dict_failure_leaves_default_dict_untouched() {
        let mut jieba = Jieba::new();
        let before = jieba.dict.stats();
        let userdict = format!("foo {}\nbar bad\n", before.1 * 2);
        let ret = jieba.load_dict(&mut BufReader::new(userdict.as_bytes()));
        assert!(ret.is_err());
        assert!(!jieba.has_word("foo"));
        assert!(!jieba.has_word("bar"));
        assert_eq!(jieba.dict.stats(), before);
        // Must not panic (used to underflow `total` in `add_word`).
        jieba.add_word("foo", Some(1), None);
        assert!(jieba.has_word("foo"));
        assert_eq!(jieba.dict.stats(), (before.0 + 1, before.1 + 1));
    }

    #[test]
    fn test_add_word_overflow_raise_and_lower_freq() {
        let mut jieba = Jieba::empty();
        jieba.add_word("alpha", Some(usize::MAX), None);
        assert_eq!(jieba.dict.stats(), (1, usize::MAX as u128));

        // Lowering an existing word's frequency used to panic in debug on
        // `d.total + freq - old_freq` even though the total was decreasing.
        jieba.add_word("alpha", Some(usize::MAX / 2), None);
        assert_eq!(jieba.dict.stats(), (1, (usize::MAX / 2) as u128));

        // Raising back to `usize::MAX` and adding more words pushes total past
        // `usize::MAX` without panicking in debug or wrapping in release.
        jieba.add_word("alpha", Some(usize::MAX), None);
        assert_eq!(jieba.suggest_freq("alpha"), usize::MAX);
        assert_eq!(jieba.add_word("alpha", None, None), usize::MAX);

        jieba.add_word("beta", Some(1), None);
        assert_eq!(jieba.dict.stats(), (2, usize::MAX as u128 + 1));

        jieba.add_word("gamma", Some(usize::MAX), None);
        assert_eq!(jieba.dict.stats(), (3, usize::MAX as u128 * 2 + 1));

        // Lowering / deleting high-frequency words restores the exact remaining total.
        jieba.add_word("alpha", Some(0), None);
        assert_eq!(jieba.dict.stats(), (3, usize::MAX as u128 + 1));
        jieba.add_word("gamma", Some(0), None);
        assert_eq!(jieba.dict.stats(), (3, 1));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_add_word_max_freq_on_default_dict() {
        let mut jieba = Jieba::new();
        let before = jieba.dict.stats();
        jieba.add_word("huge_word", Some(usize::MAX), None);
        assert_eq!(jieba.dict.stats(), (before.0 + 1, before.1 + usize::MAX as u128));

        jieba.add_word("huge_word", Some(10), None);
        assert_eq!(jieba.dict.stats(), (before.0 + 1, before.1 + 10));
    }

    /// When total frequency exceeds `usize::MAX`, `total` must not wrap in release
    /// builds and invert word vs. split-character route probabilities.
    #[test]
    fn test_add_word_large_total_preserves_segmentation() {
        let mut jieba = Jieba::empty();
        jieba.add_word("甲", Some(20), None);
        jieba.add_word("乙", Some(20), None);
        jieba.add_word("甲乙", Some(100), None);
        jieba.add_word("filler", Some(usize::MAX - 138), None);
        assert_eq!(jieba.dict.stats(), (4, usize::MAX as u128 + 2));

        let words: Vec<&str> = jieba.cut("甲乙", false).into_iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["甲乙"]);
    }

    /// Loading entries whose frequencies sum past `usize::MAX` must neither panic
    /// in `finish_load` (breaking Phase-2 atomicity) nor wrap `total` in release.
    #[test]
    fn test_load_dict_sum_exceeding_usize_max() {
        let mut jieba = Jieba::empty();
        let userdict = format!("foo {}\nbar 1\n", usize::MAX);
        jieba.load_dict(&mut BufReader::new(userdict.as_bytes())).unwrap();
        assert!(jieba.has_word("foo"));
        assert!(jieba.has_word("bar"));
        assert_eq!(jieba.dict.stats(), (2, usize::MAX as u128 + 1));

        // Subsequent updates keep the exact total without underflow or wrap.
        jieba.add_word("foo", Some(0), None);
        assert!(!jieba.has_word("foo"));
        assert_eq!(jieba.dict.stats(), (2, 1));
    }

    /// An entry whose frequency overflows `usize` must fail in Phase 1 and leave
    /// the dictionary completely untouched (preserving PR #180 atomicity).
    #[test]
    fn test_load_dict_overflow_entry_is_atomic() {
        let over_usize = usize::MAX as u128 + 1;

        let mut empty = Jieba::empty();
        let userdict = format!("foo {}\nbar {over_usize}\n", usize::MAX);
        let ret = empty.load_dict(&mut BufReader::new(userdict.as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(!empty.has_word("foo"));
        assert!(!empty.has_word("bar"));
        assert_eq!(empty.dict.stats(), (0, 0));

        let mut existing = Jieba::empty();
        existing.add_word("existing", Some(42), None);
        let before = existing.dict.stats();
        let userdict = format!("foo {}\nbar 1\nbaz {over_usize}\n", usize::MAX);
        let ret = existing.load_dict(&mut BufReader::new(userdict.as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(existing.has_word("existing"));
        assert!(!existing.has_word("foo"));
        assert!(!existing.has_word("bar"));
        assert!(!existing.has_word("baz"));
        assert_eq!(existing.dict.stats(), before);
    }

    /// A word-only line (omitted frequency) must fail with `InvalidDictEntry`
    /// rather than defaulting to frequency 0, leaving the dictionary untouched.
    #[test]
    fn test_load_dict_word_only_line_is_error_and_atomic() {
        let mut empty = Jieba::empty();
        let ret = empty.load_dict(&mut BufReader::new("云计算平台\n".as_bytes()));
        assert!(
            matches!(&ret, Err(crate::Error::InvalidDictEntry(msg)) if msg.contains("line 1") && msg.contains("missing frequency"))
        );
        assert!(!empty.has_word("云计算平台"));
        assert_eq!(empty.dict.stats(), (0, 0));

        let ret = Jieba::with_dict(&mut BufReader::new("云计算平台\n".as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));

        // Atomicity: a valid prefix must not be applied when a later line omits frequency.
        let mut empty = Jieba::empty();
        let ret = empty.load_dict(&mut BufReader::new("foo 100\nbar\n".as_bytes()));
        assert!(
            matches!(&ret, Err(crate::Error::InvalidDictEntry(msg)) if msg.contains("line 2") && msg.contains("missing frequency"))
        );
        assert!(!empty.has_word("foo"));
        assert!(!empty.has_word("bar"));
        assert_eq!(empty.dict.stats(), (0, 0));

        // Existing word in a dynamic dict must not be deleted by a word-only line.
        let mut existing = Jieba::empty();
        existing.add_word("existing", Some(42), None);
        let before = existing.dict.stats();
        let ret = existing.load_dict(&mut BufReader::new("foo 100\nexisting\n".as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(existing.has_word("existing"));
        assert!(!existing.has_word("foo"));
        assert_eq!(existing.dict.stats(), before);

        // Blank/whitespace-only lines are still ignored, and explicit freq 0 still works as deletion.
        let mut jieba = Jieba::empty();
        jieba
            .load_dict(&mut BufReader::new("\n   \nfoo 100\n".as_bytes()))
            .unwrap();
        assert!(jieba.has_word("foo"));
        assert_eq!(jieba.dict.stats(), (1, 100));

        jieba.load_dict(&mut BufReader::new("foo 0\n".as_bytes())).unwrap();
        assert!(!jieba.has_word("foo"));
        assert_eq!(jieba.dict.stats(), (1, 0));
    }

    /// On the default dictionary, word-only lines must error without inserting
    /// zero-frequency entries or silently deleting existing words.
    #[test]
    #[cfg(feature = "default-dict")]
    fn test_load_dict_word_only_line_does_not_delete_default_word() {
        let mut j = Jieba::new();
        let before = j.dict.stats();
        let ret = j.load_dict(&mut BufReader::new("云计算平台\n".as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(!j.has_word("云计算平台"));
        let words: Vec<&str> = j.cut("云计算平台", false).into_iter().map(|t| t.word).collect();
        #[cfg(not(feature = "extra-dict"))]
        assert_eq!(words, vec!["云", "计算", "平台"]);
        #[cfg(feature = "extra-dict")]
        assert_eq!(words, vec!["云计算", "平台"]);
        assert_eq!(j.dict.stats(), before);

        let mut j2 = Jieba::new();
        let before2 = j2.dict.stats();
        let ret = j2.load_dict(&mut BufReader::new("中国\n".as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(j2.has_word("中国"));
        let words: Vec<&str> = j2.cut("中国人民", false).into_iter().map(|t| t.word).collect();
        assert_eq!(words, vec!["中国", "人民"]);
        assert_eq!(j2.dict.stats(), before2);

        let mut j3 = Jieba::new();
        let before3 = j3.dict.stats();
        let ret = j3.load_dict(&mut BufReader::new("云计算平台 100\n中国\n".as_bytes()));
        assert!(matches!(ret, Err(crate::Error::InvalidDictEntry(_))));
        assert!(!j3.has_word("云计算平台"));
        assert!(j3.has_word("中国"));
        assert_eq!(j3.dict.stats(), before3);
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
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_is_not_present() {
        let mut jieba = Jieba::new();
        // A frequency of 0 deletes the word, so it is no longer in the dictionary.
        jieba.add_word("南京", Some(0), None);
        assert!(!jieba.has_word("南京"));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_is_not_emitted_by_cut_all() {
        let mut jieba = Jieba::new();
        jieba.add_word("南京", Some(0), None);
        let tokens = jieba.cut_all("南京");
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["南", "京"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_cut_all_deleted_single_char_word() {
        let mut jieba = Jieba::new();
        jieba.add_word("我", Some(0), None);
        assert_eq!(token_tuples(jieba.cut_all("我")), vec![("我", 0, 1, 0, 3)]);
        assert_eq!(
            token_tuples(jieba.cut_all("我们")),
            vec![("我们", 0, 2, 0, 6), ("们", 1, 2, 3, 6)]
        );
        assert_eq!(
            token_tuples(jieba.cut_all("我来了")),
            vec![("我", 0, 1, 0, 3), ("来", 1, 2, 3, 6), ("了", 2, 3, 6, 9)]
        );

        let mut jieba2 = Jieba::new();
        jieba2.add_word("们", Some(0), None);
        assert_eq!(
            token_tuples(jieba2.cut_all("我们")),
            vec![("我", 0, 1, 0, 3), ("我们", 0, 2, 0, 6)]
        );
        assert_eq!(token_tuples(jieba2.cut_all("们")), vec![("们", 0, 1, 0, 3)]);
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_is_not_emitted_as_search_subgram() {
        let mut jieba = Jieba::new();
        jieba.add_word("南京", Some(0), None);
        let tokens = jieba.cut_for_search("南京市", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["京市", "南京市"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_behaves_like_an_oov_word_for_hmm() {
        let mut jieba = Jieba::new();
        // A deleted word must not suppress the HMM fallback, so it is segmented
        // exactly like a word that was never in the dictionary.
        jieba.add_word("小明", Some(0), None);
        let tokens = jieba.cut("小明", true);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["小明"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_cut_without_hmm_is_unchanged() {
        let mut jieba = Jieba::new();
        jieba.add_word("南京", Some(0), None);
        let tokens = jieba.cut("南京", false);
        let words: Vec<&str> = tokens.iter().map(|t| t.word).collect();
        expect![[r#"["南", "京"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_word_hmm_tag_falls_back_to_guess_tag() {
        let baseline = Jieba::new();
        let mut mutated = Jieba::new();
        mutated.add_word("张尧", Some(100), Some("FAKE"));
        mutated.add_word("张尧", Some(0), None);
        assert!(!mutated.has_word("张尧"));

        let expected: Vec<(&str, &str)> = baseline
            .tag("张尧", true)
            .into_iter()
            .map(|t| (t.word, t.tag))
            .collect();
        let actual: Vec<(&str, &str)> = mutated.tag("张尧", true).into_iter().map(|t| (t.word, t.tag)).collect();
        assert_eq!(expected, [("张尧", "nr")]);
        assert_eq!(actual, expected);
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_zero_freq_default_char_tag_falls_back_to_guess_tag() {
        let empty = Jieba::empty();
        let mut jieba = Jieba::new();
        jieba.add_word("啊", Some(0), None);
        assert!(!jieba.has_word("啊"));

        let expected: Vec<(&str, &str)> = empty.tag("啊", false).into_iter().map(|t| (t.word, t.tag)).collect();
        let actual: Vec<(&str, &str)> = jieba.tag("啊", false).into_iter().map(|t| (t.word, t.tag)).collect();
        assert_eq!(expected, [("啊", "y")]);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_zero_freq_word_tag_ignores_stale_tag() {
        let mut jieba = Jieba::empty();
        jieba.add_word("龘", Some(100), Some("FAKE"));
        jieba.add_word("龘", Some(0), None);
        assert!(!jieba.has_word("龘"));

        let empty = Jieba::empty();
        let expected_tag = empty.tag("龘", false)[0].tag;
        let tags: Vec<(&str, &str)> = jieba.tag("龘", false).into_iter().map(|t| (t.word, t.tag)).collect();
        assert_ne!(tags[0].1, "FAKE");
        assert_eq!(tags, [("龘", expected_tag)]);

        jieba.add_word("foo", Some(100), Some("FAKE"));
        jieba.add_word("foo", Some(0), None);
        assert!(!jieba.has_word("foo"));
        let ascii_tags: Vec<(&str, &str)> = jieba.tag("foo", false).into_iter().map(|t| (t.word, t.tag)).collect();
        assert_eq!(ascii_tags, [("foo", "eng")]);
    }

    fn tag_pairs<'a>(j: &'a Jieba, s: &'a str) -> Vec<(&'a str, &'a str)> {
        j.tag(s, false).into_iter().map(|t| (t.word, t.tag)).collect()
    }

    #[test]
    fn test_add_word_updates_tag_on_existing_word() {
        let mut jieba = Jieba::empty();
        jieba.add_word("量子", Some(10), None);
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "")]);

        // Updating with Some(tag) replaces the stored tag.
        jieba.add_word("量子", Some(10), Some("n"));
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "n")]);

        // Updating with None preserves the existing tag while updating freq.
        jieba.add_word("量子", Some(20), None);
        assert_eq!(jieba.get_word_freq("量子", 0), 20);
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "n")]);

        // Explicitly passing Some("") clears the tag.
        jieba.add_word("量子", Some(30), Some(""));
        assert_eq!(jieba.get_word_freq("量子", 0), 30);
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "")]);

        // Deleting (freq=0) and re-adding with a new tag applies the new tag.
        jieba.add_word("量子", Some(10), Some("n"));
        jieba.add_word("量子", Some(0), None);
        jieba.add_word("量子", Some(15), Some("v"));
        assert_eq!(jieba.get_word_freq("量子", 0), 15);
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "v")]);
    }

    #[test]
    fn test_load_dict_skips_byte_order_mark() {
        let mut jieba = Jieba::empty();
        jieba
            .load_dict(&mut BufReader::new("\u{feff}云计算 5 n\n量子 10\n".as_bytes()))
            .unwrap();
        assert!(jieba.has_word("云计算"));
        assert!(jieba.has_word("量子"));
        assert_eq!(tag_pairs(&jieba, "云计算"), [("云计算", "n")]);

        // A file with nothing but the mark is empty.
        let mut empty = Jieba::empty();
        empty.load_dict(&mut BufReader::new("\u{feff}".as_bytes())).unwrap();
        assert_eq!(empty.dict.stats(), (0, 0));
    }

    #[test]
    fn test_load_dict_updates_tag_on_duplicate_lines() {
        let mut jieba = Jieba::empty();
        jieba
            .load_dict(&mut BufReader::new("量子 10 n\n量子 20 v\n".as_bytes()))
            .unwrap();
        assert_eq!(jieba.get_word_freq("量子", 0), 20);
        assert_eq!(tag_pairs(&jieba, "量子"), [("量子", "v")]);

        let mut jieba2 = Jieba::empty();
        jieba2
            .load_dict(&mut BufReader::new("量子 10\n量子 20 v\n".as_bytes()))
            .unwrap();
        assert_eq!(jieba2.get_word_freq("量子", 0), 20);
        assert_eq!(tag_pairs(&jieba2, "量子"), [("量子", "v")]);

        let mut jieba3 = Jieba::empty();
        jieba3
            .load_dict(&mut BufReader::new("量子 10 n\n量子 20\n".as_bytes()))
            .unwrap();
        assert_eq!(jieba3.get_word_freq("量子", 0), 20);
        assert_eq!(tag_pairs(&jieba3, "量子"), [("量子", "n")]);
    }

    #[test]
    #[cfg(feature = "default-dict")]
    fn test_add_word_and_load_dict_override_default_dict_tag() {
        // add_word overrides default-dict tag when Some(tag) is provided.
        let mut j1 = Jieba::new();
        assert_eq!(tag_pairs(&j1, "中国"), [("中国", "ns")]);
        j1.add_word("中国", Some(1000), Some("custom"));
        assert_eq!(j1.get_word_freq("中国", 0), 1000);
        assert_eq!(tag_pairs(&j1, "中国"), [("中国", "custom")]);

        // add_word with None preserves default-dict tag.
        let mut j2 = Jieba::new();
        j2.add_word("中国", Some(1000), None);
        assert_eq!(j2.get_word_freq("中国", 0), 1000);
        assert_eq!(tag_pairs(&j2, "中国"), [("中国", "ns")]);

        // add_word with Some("") explicitly clears default-dict tag.
        j2.add_word("中国", Some(1000), Some(""));
        assert_eq!(tag_pairs(&j2, "中国"), [("中国", "")]);

        // load_dict overrides default-dict tag when present.
        let mut j3 = Jieba::new();
        j3.load_dict(&mut BufReader::new("中国 1000 custom\n".as_bytes()))
            .unwrap();
        assert_eq!(j3.get_word_freq("中国", 0), 1000);
        assert_eq!(tag_pairs(&j3, "中国"), [("中国", "custom")]);

        // load_dict without tag preserves default-dict tag.
        let mut j4 = Jieba::new();
        j4.load_dict(&mut BufReader::new("中国 1000\n".as_bytes())).unwrap();
        assert_eq!(j4.get_word_freq("中国", 0), 1000);
        assert_eq!(tag_pairs(&j4, "中国"), [("中国", "ns")]);

        // load_default_dict restores both freq and tag after add_word(..., None).
        let mut j5 = Jieba::empty();
        j5.add_word("中国", Some(10), None);
        assert_eq!(tag_pairs(&j5, "中国"), [("中国", "")]);
        j5.load_default_dict();
        assert_eq!(j5.get_word_freq("中国", 0), 129470);
        assert_eq!(tag_pairs(&j5, "中国"), [("中国", "ns")]);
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
    fn test_cut_with_custom_hmm_model_non_builtin_cjk() {
        use crate::hmm::HmmModel;

        // Assign BE emissions to 中 (U+4E2D), 䶯 (U+4DAF), and 鿖 (U+9FD6).
        let model_data = "\
0.0 -3.14e100 -3.14e100 -3.14e100
-3.14e100 0.0 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
中:0.0,䶯:0.0,鿖:0.0
中:0.0,䶯:0.0,鿖:0.0
中:-3.14e100,䶯:-3.14e100,鿖:-3.14e100
中:-3.14e100,䶯:-3.14e100,鿖:-3.14e100
";
        let mut jieba = Jieba::empty();
        jieba.set_hmm_model(HmmModel::load(&mut BufReader::new(model_data.as_bytes())).unwrap());

        assert_eq!(token_tuples(jieba.cut("鿖鿖", true)), vec![("鿖鿖", 0, 2, 0, 6)]);
        assert_eq!(token_tuples(jieba.cut("䶯䶯", true)), vec![("䶯䶯", 0, 2, 0, 6)]);
        assert_eq!(
            token_tuples(jieba.cut("中䶯鿖中", true)),
            vec![("中䶯", 0, 2, 0, 6), ("鿖中", 2, 4, 6, 12)]
        );
        // Unmodeled non-builtin CJK (Ext A 䶰, non-BMP 𠀀) stay single chars.
        assert_eq!(
            token_tuples(jieba.cut("䶯䶰𠀀鿖鿖", true)),
            vec![
                ("䶯", 0, 1, 0, 3),
                ("䶰", 1, 2, 3, 6),
                ("𠀀", 2, 3, 6, 10),
                ("鿖鿖", 3, 5, 10, 16),
            ]
        );
    }

    #[test]
    fn test_cut_with_custom_hmm_model_ascii_stays_on_skip_path() {
        use crate::hmm::HmmModel;

        // Corpus-trained models commonly contain ASCII letters, digits, and connectors in
        // `emit_probs`. Force BE pairs (with S fallback) so routing ASCII through Viterbi
        // would shred `1.2.3`, `50%`, and `well-known` and merge them with adjacent CJK.
        let model_data = "\
0.0 -3.14e100 -3.14e100 -1.0
-3.14e100 0.0 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 0.0
-3.14e100 -3.14e100 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 0.0
中:0.0,1:0.0,2:0.0,3:0.0,5:0.0,0:0.0,w:0.0,e:0.0,l:0.0,k:0.0,n:0.0,o:0.0,.:0.0,-:0.0,%:0.0
中:0.0,1:0.0,2:0.0,3:0.0,5:0.0,0:0.0,w:0.0,e:0.0,l:0.0,k:0.0,n:0.0,o:0.0,.:0.0,-:0.0,%:0.0
中:-3.14e100,1:-3.14e100,2:-3.14e100,3:-3.14e100,5:-3.14e100,0:-3.14e100,w:-3.14e100,e:-3.14e100,l:-3.14e100,k:-3.14e100,n:-3.14e100,o:-3.14e100,.:-3.14e100,-:-3.14e100,%:-3.14e100
中:-1.0,1:-1.0,2:-1.0,3:-1.0,5:-1.0,0:-1.0,w:-1.0,e:-1.0,l:-1.0,k:-1.0,n:-1.0,o:-1.0,.:-1.0,-:-1.0,%:-1.0
";
        let mut jieba = Jieba::empty();
        jieba.set_hmm_model(HmmModel::load(&mut BufReader::new(model_data.as_bytes())).unwrap());

        assert_eq!(token_tuples(jieba.cut("1.2.3", true)), vec![("1.2.3", 0, 5, 0, 5)]);
        assert_eq!(token_tuples(jieba.cut("50%", true)), vec![("50%", 0, 3, 0, 3)]);
        assert_eq!(
            token_tuples(jieba.cut("well-known", true)),
            vec![("well-known", 0, 10, 0, 10)]
        );
        assert_eq!(
            token_tuples(jieba.cut("中1.2.3中50%well-known中中", true)),
            vec![
                ("中", 0, 1, 0, 3),
                ("1.2.3", 1, 6, 3, 8),
                ("中", 6, 7, 8, 11),
                ("50%", 7, 10, 11, 14),
                ("well-known", 10, 20, 14, 24),
                ("中中", 20, 22, 24, 30),
            ]
        );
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
            "运维而不是开发",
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
        for line in crate::default_dicts().flat_map(str::lines) {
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
