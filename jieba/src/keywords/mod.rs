use crate::{FxHashSet, Jieba};

use std::collections::BTreeSet;
use std::hash::{BuildHasher, Hasher};
use std::sync::LazyLock;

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

/// Inserts `node` into a tiny stack-allocated sorted top-k buffer (`buf[0]` is best,
/// `buf[len - 1]` is worst according to `T::Ord` where smaller means better).
#[inline(always)]
pub(crate) fn insert_top_small<T: Ord + Copy>(buf: &mut [T], len: &mut usize, top_k: usize, node: T) {
    debug_assert!(top_k > 0 && top_k <= buf.len());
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

pub static DEFAULT_STOP_WORDS: LazyLock<BTreeSet<String>> = LazyLock::new(|| {
    BTreeSet::from_iter(
        [
            "the", "of", "is", "and", "to", "in", "that", "we", "for", "an", "are", "by", "be", "as", "on", "with",
            "can", "if", "from", "which", "you", "it", "this", "then", "at", "have", "all", "not", "one", "has", "or",
        ]
        .into_iter()
        .map(ToString::to_string),
    )
});

/// Keyword with weight.
#[derive(Debug, Clone, PartialEq)]
pub struct Keyword {
    pub keyword: String,
    pub weight: f64,
    pub tag: String,
}

/// Creates a KeywordExtractConfig state that contains filter criteria as well as segmentation
/// configuration for use by keyword extraction implementations.
///
/// Use [`KeywordExtractConfigBuilder`] to change the defaults.
///
/// # Examples
///
/// ```
/// use jieba_rs::KeywordExtractConfig;
///
/// let mut config = KeywordExtractConfig::default();
/// assert!(config.stop_words().contains("the"));
/// assert!(!config.stop_words().contains("FakeWord"));
/// assert!(!config.use_hmm());
/// assert_eq!(2, config.min_keyword_length());
///
/// let built_default = KeywordExtractConfig::builder().build();
/// assert_eq!(config, built_default);
///
/// let changed = KeywordExtractConfig::builder()
///     .add_stop_word("FakeWord".to_string())
///     .remove_stop_word("the")
///     .use_hmm(true)
///     .min_keyword_length(10)
///     .build();
///
/// assert!(!changed.stop_words().contains("the"));
/// assert!(changed.stop_words().contains("FakeWord"));
/// assert!(changed.use_hmm());
/// assert_eq!(10, changed.min_keyword_length());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeywordExtractConfig {
    stop_words: BTreeSet<String>,
    stop_words_lookup: FxHashSet<String>,
    all_stop_words_ascii: bool,
    min_keyword_length: usize,
    use_hmm: bool,
}

impl Default for KeywordExtractConfig {
    fn default() -> KeywordExtractConfig {
        KeywordExtractConfig::builder().build()
    }
}

/// Fast byte check for whether a valid UTF-8 slice begins with a main-block
/// CJK Unified Ideograph (`U+4E00..=U+9FFF`), which is guaranteed case-invariant
/// under Unicode lowercasing and can never lowercase to an ASCII stop word.
#[inline(always)]
fn starts_with_cjk_main(bytes: &[u8]) -> bool {
    matches!(bytes.first(), Some(0xE5..=0xE9)) || (bytes.len() >= 2 && bytes[0] == 0xE4 && bytes[1] >= 0xB8)
}

impl KeywordExtractConfig {
    /// Creates a new [`KeywordExtractConfigBuilder`] with default values.
    pub fn builder() -> KeywordExtractConfigBuilder {
        KeywordExtractConfigBuilder::default()
    }

    /// Gets the current set of stop words.
    pub fn stop_words(&self) -> &BTreeSet<String> {
        &self.stop_words
    }

    /// Returns whether HMM is used during segmentation in `extract_tags`.
    pub fn use_hmm(&self) -> bool {
        self.use_hmm
    }

    /// Gets the minimum number of Unicode Scalar Values required per keyword.
    pub fn min_keyword_length(&self) -> usize {
        self.min_keyword_length
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_keyword(&self, s: &str) -> bool {
        if s.chars().take(self.min_keyword_length).count() < self.min_keyword_length {
            return false;
        }
        self.is_keyword_checked_len(s)
    }

    /// Fast variant when the caller already knows `s`'s character length
    /// (e.g. `token.end - token.start`).
    #[inline(always)]
    pub(crate) fn is_keyword_with_len(&self, s: &str, char_len: usize) -> bool {
        if char_len < self.min_keyword_length {
            return false;
        }
        if self.all_stop_words_ascii && starts_with_cjk_main(s.as_bytes()) {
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
            let bytes = s.as_bytes();
            if !bytes.iter().any(|b| b.is_ascii_uppercase()) {
                return true;
            }
            if bytes.len() <= 64 {
                let mut lower = [0u8; 64];
                for (dst, &b) in lower[..bytes.len()].iter_mut().zip(bytes) {
                    *dst = b.to_ascii_lowercase();
                }
                // SAFETY: ASCII lowercase of valid ASCII is valid UTF-8.
                let lower_str = unsafe { std::str::from_utf8_unchecked(&lower[..bytes.len()]) };
                return !self.stop_words_lookup.contains(lower_str);
            }
            return !self.stop_words_lookup.contains(&s.to_ascii_lowercase());
        }

        let changes_under_lowercase = s.chars().any(|ch| {
            if ch.is_ascii() {
                ch.is_ascii_uppercase()
            } else if crate::is_cjk_main(ch) {
                false
            } else {
                let mut lower = ch.to_lowercase();
                lower.next() != Some(ch) || lower.next().is_some()
            }
        });
        !changes_under_lowercase || !self.stop_words_lookup.contains(&s.to_lowercase())
    }
}

#[derive(Debug, Clone)]
pub struct KeywordExtractConfigBuilder {
    stop_words: BTreeSet<String>,
    min_keyword_length: usize,
    use_hmm: bool,
}

impl Default for KeywordExtractConfigBuilder {
    fn default() -> Self {
        KeywordExtractConfigBuilder {
            stop_words: DEFAULT_STOP_WORDS.clone(),
            min_keyword_length: 2,
            use_hmm: false,
        }
    }
}

impl KeywordExtractConfigBuilder {
    /// Builds the [`KeywordExtractConfig`] with the current configuration.
    pub fn build(self) -> KeywordExtractConfig {
        let mut stop_words_lookup =
            FxHashSet::with_capacity_and_hasher(self.stop_words.len(), rustc_hash::FxBuildHasher);
        let all_stop_words_ascii = self.stop_words.iter().all(|w| w.is_ascii());
        stop_words_lookup.extend(self.stop_words.iter().cloned());
        KeywordExtractConfig {
            stop_words: self.stop_words,
            stop_words_lookup,
            all_stop_words_ascii,
            min_keyword_length: self.min_keyword_length,
            use_hmm: self.use_hmm,
        }
    }

    /// If set, when segment cannot be found in the dictionary, fall back to HMM model.
    pub fn use_hmm(mut self, yes: bool) -> Self {
        self.use_hmm = yes;
        self
    }

    /// Sets the length that any segments less than it will not be considered as a keyword.
    pub fn min_keyword_length(mut self, length: usize) -> Self {
        self.min_keyword_length = length;
        self
    }

    /// Add a new stop word.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::KeywordExtractConfig;
    /// use std::collections::BTreeSet;
    ///
    /// let populates_default = KeywordExtractConfig::builder()
    ///     .add_stop_word("FakeWord")
    ///     .build();
    ///
    /// assert!(populates_default.stop_words().contains("the"));
    /// assert!(populates_default.stop_words().contains("FakeWord"));
    ///
    /// let multiple_adds_stack = KeywordExtractConfig::builder()
    ///     .add_stop_word("FakeWord")
    ///     .add_stop_word("MoarFakeWord")
    ///     .build();
    ///
    /// assert!(multiple_adds_stack.stop_words().contains("the"));
    /// assert!(multiple_adds_stack.stop_words().contains("FakeWord"));
    /// assert!(multiple_adds_stack.stop_words().contains("MoarFakeWord"));
    ///
    /// let no_default_if_set = KeywordExtractConfig::builder()
    ///     .set_stop_words(BTreeSet::from(["boo".to_string()]))
    ///     .add_stop_word("FakeWord".to_string())
    ///     .build();
    ///
    /// assert!(!no_default_if_set.stop_words().contains("the"));
    /// assert!(no_default_if_set.stop_words().contains("boo"));
    /// assert!(no_default_if_set.stop_words().contains("FakeWord"));
    /// ```
    pub fn add_stop_word(mut self, word: impl Into<String>) -> Self {
        self.stop_words.insert(word.into());
        self
    }

    /// Remove a stop word.
    ///
    /// If the word is not in the set, this is no op.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::KeywordExtractConfig;
    /// use std::collections::BTreeSet;
    ///
    /// let populates_default = KeywordExtractConfig::builder()
    ///     .remove_stop_word("the")
    ///     .build();
    ///
    /// assert!(!populates_default.stop_words().contains("the"));
    /// assert!(populates_default.stop_words().contains("of"));
    ///
    /// let no_default_if_set = KeywordExtractConfig::builder()
    ///     .set_stop_words(BTreeSet::from(["boo".to_string()]))
    ///     // removing non-existent word is okay
    ///     .remove_stop_word("the")
    ///     .build();
    ///
    /// assert!(!no_default_if_set.stop_words().contains("the"));
    /// assert!(!no_default_if_set.stop_words().contains("of"));
    /// assert!(no_default_if_set.stop_words().contains("boo"));
    /// ```
    pub fn remove_stop_word(mut self, word: impl AsRef<str>) -> Self {
        self.stop_words.remove(word.as_ref());
        self
    }

    /// Replace all stop words with new stop words set.
    ///
    /// # Examples
    ///
    /// ```
    /// use jieba_rs::KeywordExtractConfig;
    /// use std::collections::BTreeSet;
    ///
    /// let no_default_if_set = KeywordExtractConfig::builder()
    ///     .set_stop_words(BTreeSet::from(["boo".to_string()]))
    ///     .build();
    ///
    /// assert!(!no_default_if_set.stop_words().contains("the"));
    /// assert!(no_default_if_set.stop_words().contains("boo"));
    ///
    /// let overwrites = KeywordExtractConfig::builder()
    ///     .add_stop_word("FakeWord".to_string())
    ///     .set_stop_words(BTreeSet::from(["boo".to_string()]))
    ///     .build();
    ///
    /// assert!(!no_default_if_set.stop_words().contains("FakeWord"));
    /// assert!(no_default_if_set.stop_words().contains("boo"));
    /// ```
    pub fn set_stop_words(mut self, stop_words: BTreeSet<String>) -> Self {
        self.stop_words = stop_words;
        self
    }
}

/// Extracts keywords from a given sentence with the Jieba instance.
pub trait KeywordExtract {
    fn extract_keywords(&self, jieba: &Jieba, sentence: &str, top_k: usize, allowed_pos: Vec<String>) -> Vec<Keyword>;
}

#[cfg(test)]
mod tests {
    use super::KeywordExtractConfig;

    #[test]
    fn test_is_keyword() {
        let config = KeywordExtractConfig::builder()
            .add_stop_word("ελλάδα")
            .add_stop_word("北京")
            .build();
        // Too short, by characters rather than bytes.
        assert!(!config.is_keyword("中"));
        assert!(!config.is_keyword("a"));
        assert!(config.is_keyword("中国"));
        assert!(config.is_keyword("ab"));
        // Stop words, as given and in upper or mixed case.
        assert!(!config.is_keyword("北京"));
        assert!(!config.is_keyword("the"));
        assert!(!config.is_keyword("The"));
        assert!(!config.is_keyword("THE"));
        assert!(!config.is_keyword("ΕΛΛΆΔΑ"));
        assert!(!config.is_keyword("Ελλάδα"));
        // Upper case that does not lower to a stop word.
        assert!(config.is_keyword("Theory"));
        assert!(config.is_keyword("ΑΘΉΝΑ"));
        assert!(config.is_keyword("中THE"));

        let config = KeywordExtractConfig::builder().min_keyword_length(0).build();
        assert!(config.is_keyword(""));
        assert!(!config.is_keyword("AND"));
        assert!(config.is_keyword(&"A".repeat(70)));

        let empty_sw = KeywordExtractConfig::builder()
            .set_stop_words(std::collections::BTreeSet::new())
            .build();
        assert!(empty_sw.is_keyword("the"));

        // Non-ASCII characters that lowercase to ASCII (e.g. U+212A Kelvin sign 'K' -> 'k')
        // must still be matched against ASCII-only stop-word sets on both entry points.
        let kelvin_cfg = KeywordExtractConfig::builder()
            .min_keyword_length(1)
            .add_stop_word("k")
            .add_stop_word("ok")
            .build();
        assert!(!kelvin_cfg.is_keyword("\u{212A}"));
        assert!(!kelvin_cfg.is_keyword_with_len("\u{212A}", 1));
        assert!(!kelvin_cfg.is_keyword("o\u{212A}"));
        assert!(!kelvin_cfg.is_keyword_with_len("o\u{212A}", 2));
        assert!(kelvin_cfg.is_keyword_with_len("中国", 2));
    }
}
