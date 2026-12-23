use crate::{Jieba, TagHint};

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::LazyLock;

use ordered_float::OrderedFloat;

use crate::unicode::{is_cjk_main, is_cjk_main_utf8};

#[cfg(feature = "textrank")]
pub mod textrank;
#[cfg(feature = "tfidf")]
pub mod tfidf;

#[inline(always)]
pub(crate) fn hash_str(s: &str) -> u64 {
    let mut h = rustc_hash::FxBuildHasher.build_hasher();
    h.write(s.as_bytes());
    h.finish()
}

pub(crate) type SmallEntry<'a, V> = (&'a str, V);

pub(crate) struct SmallWordTable<'a, V: Copy + Default, const CAP: usize, const SLOTS: usize> {
    slots: [u8; SLOTS],
    entries: [SmallEntry<'a, V>; CAP],
    len: usize,
}

impl<'a, V: Copy + Default, const CAP: usize, const SLOTS: usize> SmallWordTable<'a, V, CAP, SLOTS> {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            slots: [u8::MAX; SLOTS],
            entries: [("", V::default()); CAP],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn get_or_insert(
        &mut self,
        word: &'a str,
        make: impl FnOnce() -> V,
    ) -> Result<&mut SmallEntry<'a, V>, ()> {
        let mut slot = (hash_str(word) as usize) & (SLOTS - 1);
        loop {
            let idx = self.slots[slot];
            if idx == u8::MAX {
                if self.len >= CAP {
                    return Err(());
                }
                let i = self.len;
                self.slots[slot] = i as u8;
                self.len = i + 1;
                self.entries[i] = (word, make());
                return Ok(&mut self.entries[i]);
            }
            if self.entries[idx as usize].0 == word {
                return Ok(&mut self.entries[idx as usize]);
            }
            slot = (slot + 1) & (SLOTS - 1);
        }
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[SmallEntry<'a, V>] {
        &self.entries[..self.len]
    }

    #[cfg(feature = "tfidf")]
    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [SmallEntry<'a, V>] {
        &mut self.entries[..self.len]
    }
}

/// Ranked candidate for top-k extraction (higher `weight` first; ties broken by `tie` ascending).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Ranked<T: Copy>(pub(crate) Reverse<OrderedFloat<f64>>, pub(crate) T, pub(crate) u32);

impl<T: Copy + Ord> PartialEq for Ranked<T> {
    fn eq(&self, o: &Self) -> bool {
        (self.0, &self.1) == (o.0, &o.1)
    }
}
impl<T: Copy + Ord> Eq for Ranked<T> {}
impl<T: Copy + Ord> PartialOrd for Ranked<T> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl<T: Copy + Ord> Ord for Ranked<T> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.0, &self.1).cmp(&(o.0, &o.1))
    }
}

#[inline(always)]
pub(crate) fn collect_top_keywords<'a, T: Copy + Ord + Default>(
    jieba: &Jieba,
    top_k: usize,
    iter: impl ExactSizeIterator<Item = Ranked<T>>,
    word_and_hint: impl Fn(usize) -> (&'a str, TagHint),
) -> Vec<Keyword> {
    let to_kw = |r: Ranked<T>| {
        let (word, hint) = word_and_hint(r.2 as usize);
        Keyword {
            keyword: String::from(word),
            weight: r.0.0.into_inner(),
            tag: String::from(jieba.resolve_tag(word, hint, false)),
        }
    };
    const SMALL_TOP: usize = 16;
    if top_k <= SMALL_TOP {
        let mut buf = [Ranked(Reverse(OrderedFloat(0.0)), T::default(), 0); SMALL_TOP];
        let mut len = 0usize;
        for node in iter {
            let mut i = if len < top_k {
                let pos = len;
                len += 1;
                pos
            } else if node < buf[len - 1] {
                len - 1
            } else {
                continue;
            };
            while i > 0 && node < buf[i - 1] {
                buf[i] = buf[i - 1];
                i -= 1;
            }
            buf[i] = node;
        }
        buf[..len].iter().copied().map(to_kw).collect()
    } else {
        let mut nodes: Vec<Ranked<T>> = iter.collect();
        if nodes.len() > top_k {
            nodes.select_nth_unstable(top_k - 1);
            nodes.truncate(top_k);
        }
        nodes.sort_unstable();
        nodes.into_iter().map(to_kw).collect()
    }
}

/// Default English stop-word set.
pub static DEFAULT_STOP_WORDS: LazyLock<BTreeSet<String>> = LazyLock::new(|| {
    "the of is and to in that we for an are by be as on with can if from which you it this then at have all not one has or"
        .split(' ')
        .map(String::from)
        .collect()
});

/// Keyword with weight and POS tag.
#[derive(Debug, Clone, PartialEq)]
pub struct Keyword {
    pub keyword: String,
    pub weight: f64,
    pub tag: String,
}

/// Filter and segmentation configuration for keyword extractors.
///
/// ```
/// use jieba_rs::KeywordExtractConfig;
/// let config = KeywordExtractConfig::default();
/// assert!(config.stop_words().contains("the"));
/// assert_eq!(config, KeywordExtractConfig::builder().build());
/// let changed = KeywordExtractConfig::builder()
///     .add_stop_word("FakeWord").remove_stop_word("the").use_hmm(true).min_keyword_length(10).build();
/// assert!(!changed.stop_words().contains("the") && changed.stop_words().contains("FakeWord"));
/// assert!(changed.use_hmm() && changed.min_keyword_length() == 10);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordExtractConfig {
    stop_words: BTreeSet<String>,
    stop_words_lookup: HashSet<String, rustc_hash::FxBuildHasher>,
    all_stop_words_ascii: bool,
    min_keyword_length: usize,
    use_hmm: bool,
}

impl Default for KeywordExtractConfig {
    fn default() -> Self {
        Self::builder().build()
    }
}

impl KeywordExtractConfig {
    /// Creates a new `KeywordExtractConfigBuilder` with default values.
    pub fn builder() -> KeywordExtractConfigBuilder {
        KeywordExtractConfigBuilder::default()
    }

    /// Gets the current set of stop words.
    pub fn stop_words(&self) -> &BTreeSet<String> {
        &self.stop_words
    }

    /// Returns whether HMM is used during segmentation.
    pub fn use_hmm(&self) -> bool {
        self.use_hmm
    }

    /// Gets the minimum number of Unicode scalar values required per keyword.
    pub fn min_keyword_length(&self) -> usize {
        self.min_keyword_length
    }

    #[inline(always)]
    pub(crate) fn is_keyword_with_len(&self, s: &str, char_len: usize) -> bool {
        if char_len < self.min_keyword_length {
            return false;
        }
        // The segmenter gives "\r\n" as one token of two characters
        if !s.is_empty() && s.trim_start().is_empty() {
            return false;
        }
        // Main-block CJK ideographs never lowercase to ASCII (unlike e.g. U+212A 'K' -> 'k'),
        // so when every stop word is ASCII, any token starting with a CJK main-block char cannot match.
        let b = s.as_bytes();
        if self.all_stop_words_ascii && b.len() >= 2 && is_cjk_main_utf8(b[0], b[1]) {
            return true;
        }
        self.is_keyword_checked_len(s)
    }

    #[inline]
    fn is_keyword_checked_len(&self, s: &str) -> bool {
        if self.stop_words_lookup.is_empty() {
            return true;
        }
        if self.stop_words_lookup.contains(s) {
            return false;
        }
        if s.is_ascii() {
            if !s.bytes().any(|b| b.is_ascii_uppercase()) {
                return true;
            }
            if s.len() <= 64 {
                let mut lower = [0u8; 64];
                lower[..s.len()].copy_from_slice(s.as_bytes());
                lower[..s.len()].make_ascii_lowercase();
                // SAFETY: `s` is ASCII, so lowercased bytes are valid UTF-8.
                return !self
                    .stop_words_lookup
                    .contains(unsafe { std::str::from_utf8_unchecked(&lower[..s.len()]) });
            }
        }
        !s.chars()
            .any(|c| !is_cjk_main(c) && (c.is_ascii_uppercase() || (!c.is_ascii() && c.to_lowercase().ne([c]))))
            || !self.stop_words_lookup.contains(&s.to_lowercase())
    }
}

/// Builder for [`KeywordExtractConfig`].
#[derive(Debug, Clone)]
pub struct KeywordExtractConfigBuilder {
    stop_words: BTreeSet<String>,
    min_keyword_length: usize,
    use_hmm: bool,
}

impl Default for KeywordExtractConfigBuilder {
    fn default() -> Self {
        Self {
            stop_words: DEFAULT_STOP_WORDS.clone(),
            min_keyword_length: 2,
            use_hmm: false,
        }
    }
}

impl KeywordExtractConfigBuilder {
    /// Builds the [`KeywordExtractConfig`].
    pub fn build(self) -> KeywordExtractConfig {
        KeywordExtractConfig {
            all_stop_words_ascii: self.stop_words.iter().all(|w| w.is_ascii()),
            stop_words_lookup: self.stop_words.iter().cloned().collect(),
            stop_words: self.stop_words,
            min_keyword_length: self.min_keyword_length,
            use_hmm: self.use_hmm,
        }
    }

    /// Enable or disable HMM fallback during segmentation.
    pub fn use_hmm(mut self, yes: bool) -> Self {
        self.use_hmm = yes;
        self
    }

    /// Set the minimum character length required for a keyword.
    pub fn min_keyword_length(mut self, length: usize) -> Self {
        self.min_keyword_length = length;
        self
    }

    /// Add a stop word.
    pub fn add_stop_word(mut self, word: impl Into<String>) -> Self {
        self.stop_words.insert(word.into());
        self
    }

    /// Remove a stop word (no-op if absent).
    pub fn remove_stop_word(mut self, word: impl AsRef<str>) -> Self {
        self.stop_words.remove(word.as_ref());
        self
    }

    /// Replace all stop words with `stop_words`.
    pub fn set_stop_words(mut self, stop_words: BTreeSet<String>) -> Self {
        self.stop_words = stop_words;
        self
    }
}

/// Extracts keywords from a sentence using a [`Jieba`] instance.
pub trait KeywordExtract {
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword>;
}

#[cfg(test)]
mod tests {
    use super::KeywordExtractConfig;
    #[cfg(all(feature = "default-dict", feature = "tfidf", feature = "textrank"))]
    use super::{KeywordExtract, textrank::TextRank, tfidf::TfIdf};
    #[cfg(all(feature = "default-dict", feature = "tfidf", feature = "textrank"))]
    use crate::Jieba;

    fn is_kw(c: &KeywordExtractConfig, s: &str) -> bool {
        c.is_keyword_with_len(s, s.chars().count())
    }

    #[test]
    fn test_is_keyword() {
        let config = KeywordExtractConfig::builder()
            .add_stop_word("ελλάδα")
            .add_stop_word("北京")
            .build();
        // Too short, by characters rather than bytes.
        assert!(!is_kw(&config, "中"));
        assert!(!is_kw(&config, "a"));
        assert!(is_kw(&config, "中国"));
        assert!(is_kw(&config, "ab"));
        // Whitespace, however long.
        assert!(!is_kw(&config, "\r\n"));
        assert!(!is_kw(&config, "\u{3000}\u{3000}"));
        // Stop words, as given and in upper or mixed case.
        assert!(!is_kw(&config, "北京"));
        assert!(!is_kw(&config, "the"));
        assert!(!is_kw(&config, "The"));
        assert!(!is_kw(&config, "THE"));
        assert!(!is_kw(&config, "ΕΛΛΆΔΑ"));
        assert!(!is_kw(&config, "Ελλάδα"));
        // Upper case that does not lower to a stop word.
        assert!(is_kw(&config, "Theory"));
        assert!(is_kw(&config, "ΑΘΉΝΑ"));
        assert!(is_kw(&config, "中THE"));

        let config = KeywordExtractConfig::builder().min_keyword_length(0).build();
        assert!(is_kw(&config, ""));
        assert!(!is_kw(&config, "AND"));
        assert!(is_kw(&config, &"A".repeat(70)));

        let empty_sw = KeywordExtractConfig::builder()
            .set_stop_words(std::collections::BTreeSet::new())
            .build();
        assert!(is_kw(&empty_sw, "the"));

        // Non-ASCII characters that lowercase to ASCII (e.g. U+212A Kelvin sign 'K' -> 'k')
        // must still be matched against ASCII-only stop-word sets on both entry points.
        let kelvin_cfg = KeywordExtractConfig::builder()
            .min_keyword_length(1)
            .add_stop_word("k")
            .add_stop_word("ok")
            .build();
        assert!(!is_kw(&kelvin_cfg, "\u{212A}"));
        assert!(!kelvin_cfg.is_keyword_with_len("\u{212A}", 1));
        assert!(!is_kw(&kelvin_cfg, "o\u{212A}"));
        assert!(!kelvin_cfg.is_keyword_with_len("o\u{212A}", 2));
        assert!(kelvin_cfg.is_keyword_with_len("中国", 2));
    }

    #[test]
    #[cfg(all(feature = "default-dict", feature = "tfidf", feature = "textrank"))]
    fn test_line_ends_are_not_keywords() {
        let jieba = Jieba::new();
        let lf = "今天天气很好\n明天天气也很好\n后天天气很好\n";
        let crlf = lf.replace('\n', "\r\n");
        for extractor in [&TfIdf::default() as &dyn KeywordExtract, &TextRank::default()] {
            let keywords = extractor.extract_keywords(&jieba, &crlf, 5, vec![]);
            assert_eq!(keywords[0].keyword, "天气");
            assert_eq!(keywords, extractor.extract_keywords(&jieba, lf, 5, vec![]));
        }
    }
}
