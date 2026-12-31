//! Dictionary storage seam unifying the read-only [`StaticDict`] and mutable [`DynamicDict`].
//!
//! `Jieba::new()` starts on a shared `Arc<StaticDict>` (zero copy, cache-compact)
//! and lazily promotes to a `DynamicDict` on the first mutating operation
//! (`add_word`, `load_dict`).

use std::cell::Cell;
use std::io::BufRead;
#[cfg(feature = "default-dict")]
use std::mem::MaybeUninit;
#[cfg(feature = "default-dict")]
use std::sync::Arc;

use crate::FxHashMap;
use crate::errors::Error;
use crate::scratch::{Pooled, ScratchBuf, release_if_huge};
use crate::splitter::MatchedBlock;
#[cfg(feature = "default-dict")]
use crate::static_dict::{D2Slot, D3Val, NO_TAG, RouteStep as StaticRouteStep, StaticDict, default_static_dict};
use crate::trie::{self, CharTrie};

/// Opaque dictionary tag lookup hint produced during segmentation and consumed
/// by [`Dict::resolve_tag`].
///
/// Internally encodes either a `StaticDict` tag index or a `DynamicDict` word id
/// (or [`TagHint::NONE`] when the token was not matched in the dictionary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct TagHint(i32);

impl TagHint {
    pub(crate) const NONE: Self = Self(i32::MIN);

    #[inline(always)]
    pub(crate) fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    #[inline(always)]
    pub(crate) fn as_raw(self) -> Option<i32> {
        (self.0 != i32::MIN).then_some(self.0)
    }

    #[cfg(feature = "default-dict")]
    #[inline(always)]
    pub(crate) fn from_static_tag(tag_id: u8) -> Self {
        if tag_id == NO_TAG {
            Self::NONE
        } else {
            Self(tag_id as i32)
        }
    }
}

impl Default for TagHint {
    #[inline(always)]
    fn default() -> Self {
        Self::NONE
    }
}

/// One step of the best segmentation of a block for [`DynamicDict`].
#[derive(Clone, Copy)]
pub(crate) struct DynRouteEntry {
    /// Log-probability of the rest of the block from this character.
    pub(crate) prob: f64,
    /// Index of the character after the chosen word.
    pub(crate) end: usize,
    /// The chosen word's dictionary id, or [`TagHint::NONE`] for an unknown character.
    pub(crate) hint: TagHint,
}

#[cfg(feature = "default-dict")]
#[derive(Default)]
struct StaticRouteHeap {
    probs: Vec<MaybeUninit<f64>>,
    steps: Vec<MaybeUninit<StaticRouteStep>>,
}

#[cfg(feature = "default-dict")]
impl ScratchBuf for StaticRouteHeap {
    fn trim(&mut self, max_bytes: usize) {
        release_if_huge(&mut self.probs, max_bytes);
        release_if_huge(&mut self.steps, max_bytes);
    }
}

#[cfg(feature = "default-dict")]
thread_local! {
    static STATIC_ROUTE_HEAP: Cell<Option<Box<StaticRouteHeap>>> = const { Cell::new(None) };
}

/// Stack-first spill handle for [`StaticDict`] DP routing on blocks longer than `BLOCK_STACK_CAP`.
#[cfg(feature = "default-dict")]
pub(crate) struct StaticRouteScratch {
    heap: Option<Pooled<StaticRouteHeap>>,
}

#[cfg(feature = "default-dict")]
impl StaticRouteScratch {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self { heap: None }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn calc_route_heap<'r>(&'r mut self, sd: &StaticDict, chars: &[u16]) -> &'r [StaticRouteStep] {
        let n = chars.len();
        let heap = self.heap.get_or_insert_with(|| Pooled::take_cold(&STATIC_ROUTE_HEAP));
        if heap.probs.len() < n + 1 {
            heap.probs.resize(n + 1, MaybeUninit::uninit());
        }
        if heap.steps.len() < n {
            heap.steps.resize(n, MaybeUninit::uninit());
        }
        let StaticRouteHeap { probs, steps } = &mut **heap;
        // SAFETY: `probs.len() > n` and `steps.len() >= n`.
        unsafe { sd.calc_route_u16_slice(chars, &mut probs[..=n], &mut steps[..n]) }
    }
}

#[derive(Default)]
pub(crate) struct DynScratch {
    pub(crate) route: Vec<DynRouteEntry>,
    pub(crate) chars: Vec<(u32, char)>,
}

impl ScratchBuf for DynScratch {
    fn trim(&mut self, max_bytes: usize) {
        release_if_huge(&mut self.route, max_bytes);
        release_if_huge(&mut self.chars, max_bytes);
    }
}

thread_local! {
    static DYN_SCRATCH: Cell<Option<Box<DynScratch>>> = const { Cell::new(None) };
}

#[inline(always)]
pub(crate) fn take_dyn_scratch() -> Pooled<DynScratch> {
    Pooled::take(&DYN_SCRATCH)
}

#[derive(Debug, Clone, Copy)]
struct Record {
    freq: usize,
    /// Index into `DynamicDict::tags`.
    tag: u32,
}

/// A dictionary entry that has been parsed but not yet applied to a [`DynamicDict`].
///
/// Collected in a first pass by [`Dict::load_dict`] so that a malformed entry
/// cannot leave the dictionary half-applied.
struct PendingEntry {
    word: Box<str>,
    freq: usize,
    tag: Option<Box<str>>,
}

#[derive(Clone)]
pub(crate) struct DynamicDict {
    records: Vec<Record>,
    log_freqs: Vec<f64>,
    tags: Vec<Box<str>>,
    tag_ids: FxHashMap<Box<str>, u32>,
    pub(crate) trie: CharTrie,
    /// Sum of all record frequencies, stored in `u128` so neither `add_word`
    /// nor `finish_load` can overflow regardless of individual `usize` frequencies.
    total: u128,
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

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Whether the word with `word_id` is still present, i.e. has a non-zero frequency.
    ///
    /// A word added with frequency 0 is treated as deleted, like `del_word` in
    /// Python jieba. This mirrors how [`DynamicDict::calc`] skips zero-frequency
    /// words, so every dynamic-dict path agrees on what "present" means.
    #[inline(always)]
    pub(crate) fn is_live_id(&self, word_id: i32) -> bool {
        self.records[word_id as usize].freq > 0
    }

    /// Look up `word` in this dictionary, returning its id only if its frequency is non-zero.
    #[inline(always)]
    fn live_id(&self, word: &str) -> Option<i32> {
        self.trie.get(word).filter(|&word_id| self.is_live_id(word_id))
    }

    /// Whether `word` is present in this dictionary with a non-zero frequency.
    #[inline(always)]
    pub(crate) fn contains_live(&self, word: &str) -> bool {
        self.live_id(word).is_some()
    }

    #[inline]
    fn set_freq(&mut self, word_id: usize, freq: usize) {
        self.records[word_id].freq = freq;
        self.log_freqs[word_id] = (freq as f64).ln();
    }

    #[inline]
    fn set_tag(&mut self, word_id: usize, tag: &str) {
        let tag_id = self.intern_tag(tag);
        self.records[word_id].tag = tag_id;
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
    fn load_entry(&mut self, word: &str, freq: usize, tag: Option<&str>, check_duplicates: bool) {
        if check_duplicates && let Some(word_id) = self.trie.get(word) {
            let word_id = word_id as usize;
            self.set_freq(word_id, freq);
            if let Some(tag) = tag {
                self.set_tag(word_id, tag);
            }
        } else {
            self.push_record(word, freq, tag.unwrap_or(""));
        }
    }

    /// Parse one line of a user dictionary into a pending entry.
    ///
    /// Parsing is deliberately separated from applying: a malformed line must
    /// not be able to leave the dictionary half-loaded.
    #[inline]
    fn parse_line(line: &str, line_no: usize) -> Result<Option<PendingEntry>, Error> {
        // Editors may start a file with a byte order mark, which is not whitespace.
        let line = line.trim_start_matches('\u{feff}');
        let mut iter = line.split_whitespace();
        let Some(word) = iter.next() else {
            return Ok(None);
        };
        let Some(freq_str) = iter.next() else {
            return Err(Error::InvalidDictEntry(format!(
                "line {line_no} `{line}` missing frequency"
            )));
        };
        let freq = freq_str.parse::<usize>().map_err(|e| {
            Error::InvalidDictEntry(format!(
                "line {line_no} `{line}` frequency {freq_str} is not a valid integer: {e}"
            ))
        })?;
        let tag = iter.next().map(Into::into);
        Ok(Some(PendingEntry {
            word: word.into(),
            freq,
            tag,
        }))
    }

    #[inline]
    fn update_log_total(&mut self) {
        self.log_total = (self.total as f64).ln();
    }

    fn finish_load(&mut self) {
        self.total = self.records.iter().map(|n| n.freq as u128).sum();
        self.update_log_total();
    }

    #[cfg(feature = "default-dict")]
    fn load_default_dict(&mut self) {
        let check_duplicates = !self.records.is_empty();
        let lines: usize = crate::default_dicts()
            .map(|dict| bytecount::count(dict.as_bytes(), b'\n') + 1)
            .sum();
        let extra = lines.saturating_sub(self.records.len());
        if extra > 0 {
            self.records.reserve(extra);
            self.log_freqs.reserve(extra);
            self.trie.reserve(extra);
        }
        for line in crate::default_dicts().flat_map(str::lines) {
            let mut iter = line.split_ascii_whitespace();
            let Some(word) = iter.next() else { continue };
            let freq = iter
                .next()
                .expect("missing frequency in default dict")
                .parse::<usize>()
                .expect("invalid frequency in default dict");
            let tag = iter.next();
            self.load_entry(word, freq, tag, check_duplicates);
        }
        self.finish_load();
    }

    pub(crate) fn calc(&self, chars: &[(u32, char)], route: &mut Vec<DynRouteEntry>) {
        let n = chars.len();
        let end_entry = |end| DynRouteEntry {
            prob: 0.0,
            end,
            hint: TagHint::NONE,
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
                    best = Some(DynRouteEntry {
                        prob,
                        end,
                        hint: TagHint::from_raw(word_id),
                    });
                }
            });
            route[idx] = best.unwrap_or(DynRouteEntry {
                prob: log1 + route[idx + 1].prob,
                end: idx + 1,
                hint: TagHint::NONE,
            });
        }
    }
}

#[derive(Clone)]
pub(crate) enum Dict {
    #[cfg(feature = "default-dict")]
    Static(Arc<StaticDict>),
    Dynamic(Box<DynamicDict>),
}

impl Dict {
    pub(crate) fn empty() -> Self {
        Dict::Dynamic(Box::new(DynamicDict::empty()))
    }

    #[cfg(feature = "default-dict")]
    pub(crate) fn default_static() -> Self {
        Dict::Static(Arc::clone(default_static_dict()))
    }

    pub(crate) fn stats(&self) -> (usize, u128) {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => (s.records_len, s.total as u128),
            Dict::Dynamic(d) => (d.records.len(), d.total),
        }
    }

    fn dynamic_mut(&mut self) -> &mut DynamicDict {
        #[cfg(feature = "default-dict")]
        if matches!(self, Dict::Static(_)) {
            let mut d = Box::new(DynamicDict::empty());
            d.load_default_dict();
            *self = Dict::Dynamic(d);
        }
        match self {
            Dict::Dynamic(d) => d,
            #[cfg(feature = "default-dict")]
            Dict::Static(_) => unreachable!(),
        }
    }

    #[cfg(feature = "default-dict")]
    pub(crate) fn load_default_dict(&mut self) {
        match self {
            Dict::Static(_) => return,
            Dict::Dynamic(d) if d.is_empty() => {
                *self = Self::default_static();
                return;
            }
            _ => {}
        }
        self.dynamic_mut().load_default_dict();
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::empty();
    }

    pub(crate) fn add_word(&mut self, word: &str, freq: usize, tag: Option<&str>) {
        let d = self.dynamic_mut();
        match d.trie.get(word) {
            Some(word_id) => {
                let word_id = word_id as usize;
                let old_freq = d.records[word_id].freq;
                d.set_freq(word_id, freq);
                if let Some(tag) = tag {
                    d.set_tag(word_id, tag);
                }
                d.total = d.total - old_freq as u128 + freq as u128;
            }
            None => {
                d.push_record(word, freq, tag.unwrap_or(""));
                d.total += freq as u128;
            }
        }
        d.update_log_total();
    }

    /// Load dictionary entries from `dict`, merging them into the current dictionary.
    ///
    /// The load is atomic: every line is parsed before any entry is applied, so
    /// a malformed line leaves the dictionary exactly as it was.
    pub(crate) fn load_dict<R: BufRead>(&mut self, dict: &mut R) -> Result<(), Error> {
        // Phase 1: parse every line, without touching the dictionary.
        let mut entries: Vec<PendingEntry> = Vec::new();
        let mut buf = String::new();
        let mut line_no = 0;
        while dict.read_line(&mut buf)? > 0 {
            line_no += 1;
            if let Some(entry) = DynamicDict::parse_line(&buf, line_no)? {
                entries.push(entry);
            }
            buf.clear();
        }
        // Phase 2: all lines parsed, apply them to the dictionary.
        let d = self.dynamic_mut();
        for entry in &entries {
            d.load_entry(&entry.word, entry.freq, entry.tag.as_deref(), true);
        }
        d.finish_load();
        Ok(())
    }

    pub(crate) fn has_word(&self, word: &str) -> bool {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.get_str(word).is_some(),
            Dict::Dynamic(d) => d.contains_live(word),
        }
    }

    pub(crate) fn word_freq(&self, word: &str, default: usize) -> usize {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s
                .get_str(word)
                .map_or(default, |(lp, _)| (lp + s.log_total).exp().round() as usize),
            Dict::Dynamic(d) => d.trie.get(word).map_or(default, |id| d.records[id as usize].freq),
        }
    }

    pub(crate) fn log_total(&self) -> f64 {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(s) => s.log_total,
            Dict::Dynamic(d) => d.log_total,
        }
    }

    #[inline(always)]
    pub(crate) fn resolve_tag<'a>(
        &'a self,
        word: &str,
        hint: TagHint,
        #[cfg_attr(not(feature = "default-dict"), allow(unused_variables))] is_unmatched: bool,
        fallback: impl FnOnce(&str) -> &'static str,
    ) -> &'a str {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => {
                if let Some(tid) = hint.as_raw() {
                    &sd.tags[tid as usize]
                } else if is_unmatched {
                    "x"
                } else {
                    sd.get_str(word)
                        .map_or_else(|| fallback(word), |(_, tid)| &sd.tags[tid as usize])
                }
            }
            Dict::Dynamic(dd) => hint
                .as_raw()
                .or_else(|| dd.live_id(word))
                .map_or_else(|| fallback(word), |i| &dd.tags[dd.records[i as usize].tag as usize]),
        }
    }

    #[cold]
    #[inline(never)]
    fn cut_all_dyn_block(
        dd: &DynamicDict,
        b: &MatchedBlock<'_, '_>,
        push: &mut impl FnMut(usize, usize, usize, usize),
    ) {
        let mut scratch = take_dyn_scratch();
        scratch.chars.clear();
        scratch.chars.extend(b.text.char_indices().map(|(o, c)| (o as u32, c)));
        dd.trie.for_each_prefix_at_every_char(&scratch.chars, |i, e, word_id| {
            // A word with frequency 0 is deleted; it must not be emitted.
            if dd.is_live_id(word_id) {
                push(i, e, b.byte_at(i), b.byte_at(e));
            }
        });
    }

    /// Emit `(char_start, char_end, byte_start, byte_end)` for every dictionary word inside `b`,
    /// ordered by non-decreasing `char_start`.
    #[inline(always)]
    pub(crate) fn for_each_prefix_in_block(
        &self,
        b: &MatchedBlock<'_, '_>,
        push: &mut impl FnMut(usize, usize, usize, usize),
    ) {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) if b.offsets.is_empty() => {
                sd.for_each_prefix_u16(b.chars, |i, e| push(i, e, i * 3, e * 3))
            }
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => {
                sd.for_each_prefix_u16(b.chars, |i, e| push(i, e, b.offsets[i] as usize, b.offsets[e] as usize))
            }
            Dict::Dynamic(dd) if !dd.is_empty() => Self::cut_all_dyn_block(dd, b, push),
            Dict::Dynamic(_) => {}
        }
    }

    /// Emit `(offset_within_token, gram_len)` for 2-char and 3-char dictionary sub-words
    /// inside `b.chars[x..x + n]` (used by search mode when `n > 2`).
    #[inline(always)]
    pub(crate) fn for_each_search_subgram(
        &self,
        b: &MatchedBlock<'_, '_>,
        x: usize,
        n: usize,
        push_gram: &mut impl FnMut(usize, usize),
    ) {
        match self {
            #[cfg(feature = "default-dict")]
            Dict::Static(sd) => {
                let sub = &b.chars[x..x + n];
                let mut d2_cache = [None::<D2Slot>; 16];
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
                            if found.is_some_and(D3Val::is_word) {
                                push_gram(i, 3);
                            }
                        }
                    }
                }
            }
            Dict::Dynamic(dd) if !dd.is_empty() => {
                for len in [2, 3] {
                    if n > len {
                        for i in 0..=n - len {
                            if dd.contains_live(b.slice(x + i, x + i + len)) {
                                push_gram(i, len);
                            }
                        }
                    }
                }
            }
            Dict::Dynamic(_) => {}
        }
    }
}
