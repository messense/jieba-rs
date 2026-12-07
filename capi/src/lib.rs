use c_fixed_string::CFixedStr;
use jieba_rs::{Jieba, KeywordExtract, TextRank, TfIdf};
use std::borrow::Cow;
use std::os::raw::c_char;
use std::ptr;

type PhantomUnsend = core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>;

#[repr(C)]
pub struct CJieba {
    jieba: Jieba,
    _marker: PhantomUnsend,
}

#[repr(C)]
pub struct CJiebaTFIDF {
    cjieba: *mut CJieba,
    tfidf: TfIdf,
    _marker: PhantomUnsend,
}

#[repr(C)]
pub struct CJiebaWords {
    pub words: *mut FfiStr,
    pub len: usize,
}

#[repr(C)]
pub struct CJiebaToken {
    pub word: FfiStr,
    pub start: usize,
    pub end: usize,
}

#[repr(C)]
pub struct CJiebaTokens {
    pub tokens: *mut CJiebaToken,
    pub len: usize,
}

/// Tokenize mode.
#[repr(C)]
pub enum TokenizeMode {
    /// Default mode.
    Default = 0,
    /// Search mode.
    Search = 1,
}

impl From<TokenizeMode> for jieba_rs::TokenizeMode {
    fn from(mode: TokenizeMode) -> Self {
        match mode {
            TokenizeMode::Default => jieba_rs::TokenizeMode::Default,
            TokenizeMode::Search => jieba_rs::TokenizeMode::Search,
        }
    }
}

#[repr(C)]
pub struct CJiebaTag {
    pub word: FfiStr,
    pub tag: FfiStr,
}

#[repr(C)]
pub struct CJiebaTags {
    pub tags: *mut CJiebaTag,
    pub len: usize,
}

/// Represents an FFI string.
#[repr(C)]
pub struct FfiStr {
    pub data: *mut c_char,
    pub len: usize,
    pub owned: bool,
}

impl Default for FfiStr {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            owned: false,
        }
    }
}

impl FfiStr {
    pub fn from_string(s: String) -> Self {
        // A boxed `str` is allocated with exact capacity == `len`, so `free` can
        // reconstruct the exact layout from `(data, len)` alone. `shrink_to_fit`
        // gives no such guarantee and would risk freeing with the wrong layout (UB).
        let s: Box<str> = s.into_boxed_str();
        let len = s.len();
        Self {
            data: Box::into_raw(s) as *mut c_char,
            len,
            owned: true,
        }
    }

    /// Free the underlying string if owned, clearing the pointer.
    ///
    /// # Safety
    /// If `owned` is true, `(data, len)` must have been allocated by `FfiStr::from_string` and not yet freed.
    pub unsafe fn free(&mut self) {
        if self.owned && !self.data.is_null() {
            // SAFETY: allocated as `Box<str>` of exact length `self.len` in `from_string`.
            unsafe {
                drop(Box::from_raw(
                    ptr::slice_from_raw_parts_mut(self.data as *mut u8, self.len) as *mut str,
                ))
            };
            self.data = ptr::null_mut();
            self.len = 0;
            self.owned = false;
        }
    }
}

impl Drop for FfiStr {
    fn drop(&mut self) {
        // SAFETY: `FfiStr` owns its allocation when `owned` is true.
        unsafe { self.free() };
    }
}

fn box_raw<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

fn c_box_slice<T, U, B>(
    items: impl IntoIterator<Item = T>,
    map: impl FnMut(T) -> U,
    wrap: impl FnOnce(*mut U, usize) -> B,
) -> *mut B {
    let slice: Box<[U]> = items.into_iter().map(map).collect::<Vec<_>>().into_boxed_slice();
    let len = slice.len();
    box_raw(wrap(Box::into_raw(slice) as *mut U, len))
}

/// # Safety
/// `p` must be null or allocated via `box_raw`.
unsafe fn free_box<T>(p: *mut T) {
    if !p.is_null() {
        // SAFETY: caller guarantees `p` was allocated by `Box::into_raw`.
        unsafe { drop(Box::from_raw(p)) };
    }
}

/// # Safety
/// `p` must be null or a `Box<B>` from `box_raw` whose slice came from `c_box_slice`.
unsafe fn free_boxed_slice<B, T>(p: *mut B, parts: impl FnOnce(&B) -> (*mut T, usize)) {
    if !p.is_null() {
        // SAFETY: caller guarantees `p` was allocated by `Box::into_raw` and its slice by `c_box_slice`.
        unsafe {
            let b = Box::from_raw(p);
            let (sp, len) = parts(&b);
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(sp, len)));
        }
    }
}

/// # Safety
/// `s` must point to at least `len` readable bytes.
unsafe fn str_arg<'a>(s: *const c_char, len: usize) -> Cow<'a, str> {
    // SAFETY: caller guarantees `(s, len)` is valid for reads.
    String::from_utf8_lossy(unsafe { CFixedStr::from_ptr(s, len) }.as_bytes_full())
}

fn into_c_words<S: Into<String>>(iter: impl IntoIterator<Item = S>) -> *mut CJiebaWords {
    c_box_slice(
        iter,
        |s| FfiStr::from_string(s.into()),
        |words, len| CJiebaWords { words, len },
    )
}

/// # Safety
/// `jieba`, `(s, len)`, and `(allowed_pos, allowed_pos_len)` must be valid.
unsafe fn extract_kw(
    jieba: &Jieba,
    s: *const c_char,
    len: usize,
    top_k: usize,
    allowed_pos: *const *const c_char,
    allowed_pos_len: usize,
    extractor: &impl KeywordExtract,
) -> *mut CJiebaWords {
    // SAFETY: caller guarantees `(s, len)` and `(allowed_pos, allowed_pos_len)` are valid for reads.
    let (text, pos) = unsafe {
        let pos = if allowed_pos_len == 0 || allowed_pos.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(allowed_pos, allowed_pos_len)
                .iter()
                .map(|&p| std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
                .collect()
        };
        (str_arg(s, len), pos)
    };
    into_c_words(
        extractor
            .extract_keywords(jieba, &text, top_k, pos)
            .into_iter()
            .map(|k| k.keyword),
    )
}

/// Free an `FfiStr` if owned.
///
/// # Safety
/// `s` must be null or a valid pointer to an `FfiStr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_str_free(s: *mut FfiStr) {
    if !s.is_null() {
        // SAFETY: `s` is non-null and valid per caller contract.
        unsafe { (*s).free() };
    }
}

/// Create a `CJieba` instance with the default dictionary.
///
/// The returned handle must be freed with `jieba_free`.
#[unsafe(no_mangle)]
pub extern "C" fn jieba_new() -> *mut CJieba {
    box_raw(CJieba {
        jieba: Jieba::new(),
        _marker: Default::default(),
    })
}

/// Create a `CJieba` instance with an empty dictionary.
///
/// The returned handle must be freed with `jieba_free`.
#[unsafe(no_mangle)]
pub extern "C" fn jieba_empty() -> *mut CJieba {
    box_raw(CJieba {
        jieba: Jieba::empty(),
        _marker: Default::default(),
    })
}

/// Free a `CJieba` instance.
///
/// # Safety
/// `c` must be null or returned by `jieba_new` or `jieba_empty`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_free(c: *mut CJieba) {
    // SAFETY: allocated by `box_raw` in `jieba_new` or `jieba_empty`.
    unsafe { free_box(c) };
}

/// Segment `s`.
///
/// The returned result must be freed with `jieba_words_free`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(s, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_cut(c: *mut CJieba, s: *const c_char, len: usize, hmm: bool) -> *mut CJiebaWords {
    // SAFETY: caller guarantees `c` and `(s, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(s, len)) };
    into_c_words(j.cut(&s, hmm).into_iter().map(|t| t.word))
}

/// Segment `s` in cut-all mode.
///
/// The returned result must be freed with `jieba_words_free`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(s, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_cut_all(c: *mut CJieba, s: *const c_char, len: usize) -> *mut CJiebaWords {
    // SAFETY: caller guarantees `c` and `(s, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(s, len)) };
    into_c_words(j.cut_all(&s).into_iter().map(|t| t.word))
}

/// Segment `s` in search mode.
///
/// The returned result must be freed with `jieba_words_free`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(s, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_cut_for_search(
    c: *mut CJieba,
    s: *const c_char,
    len: usize,
    hmm: bool,
) -> *mut CJiebaWords {
    // SAFETY: caller guarantees `c` and `(s, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(s, len)) };
    into_c_words(j.cut_for_search(&s, hmm).into_iter().map(|t| t.word))
}

/// Create a `CJiebaTFIDF` extractor borrowing `cjieba`.
///
/// `cjieba` must outlive the returned instance, which must be freed with `jieba_tfidf_free`.
#[unsafe(no_mangle)]
pub extern "C" fn jieba_tfidf_new(cjieba: *mut CJieba) -> *mut CJiebaTFIDF {
    box_raw(CJiebaTFIDF {
        cjieba,
        tfidf: TfIdf::default(),
        _marker: Default::default(),
    })
}

/// Free a `CJiebaTFIDF` instance.
///
/// # Safety
/// `c` must be null or returned by `jieba_tfidf_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tfidf_free(c: *mut CJiebaTFIDF) {
    // SAFETY: allocated by `box_raw` in `jieba_tfidf_new`.
    unsafe { free_box(c) };
}

/// Extract keywords using TF-IDF.
///
/// The returned result must be freed with `jieba_words_free`.
///
/// # Safety
/// `c`, `(s, len)`, and `(allowed_pos, allowed_pos_len)` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tfidf_extract(
    c: *mut CJiebaTFIDF,
    s: *const c_char,
    len: usize,
    top_k: usize,
    allowed_pos: *const *const c_char,
    allowed_pos_len: usize,
) -> *mut CJiebaWords {
    // SAFETY: caller guarantees pointers and lengths are valid.
    unsafe {
        extract_kw(
            &(*(*c).cjieba).jieba,
            s,
            len,
            top_k,
            allowed_pos,
            allowed_pos_len,
            &(*c).tfidf,
        )
    }
}

/// Extract keywords using TextRank.
///
/// The returned result must be freed with `jieba_words_free`.
///
/// # Safety
/// `c`, `(s, len)`, and `(allowed_pos, allowed_pos_len)` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_textrank_extract(
    c: *mut CJieba,
    s: *const c_char,
    len: usize,
    top_k: usize,
    allowed_pos: *const *const c_char,
    allowed_pos_len: usize,
) -> *mut CJiebaWords {
    // SAFETY: caller guarantees pointers and lengths are valid.
    unsafe {
        extract_kw(
            &(*c).jieba,
            s,
            len,
            top_k,
            allowed_pos,
            allowed_pos_len,
            &TextRank::default(),
        )
    }
}

/// Free a `CJiebaWords` result.
///
/// # Safety
/// `w` must be null or returned by a words-producing `jieba_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_words_free(w: *mut CJiebaWords) {
    // SAFETY: `w` is null or allocated by `into_c_words`.
    unsafe { free_boxed_slice(w, |w| (w.words, w.len)) };
}

/// Tokenize `s` in `mode`.
///
/// The returned result must be freed with `jieba_tokens_free`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(s, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tokenize(
    c: *mut CJieba,
    s: *const c_char,
    len: usize,
    mode: TokenizeMode,
    hmm: bool,
) -> *mut CJiebaTokens {
    // SAFETY: caller guarantees `c` and `(s, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(s, len)) };
    c_box_slice(
        j.tokenize(&s, mode.into(), hmm),
        |x| CJiebaToken {
            word: FfiStr::from_string(x.word.into()),
            start: x.start,
            end: x.end,
        },
        |tokens, len| CJiebaTokens { tokens, len },
    )
}

/// Free a `CJiebaTokens` result.
///
/// # Safety
/// `t` must be null or returned by `jieba_tokenize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tokens_free(t: *mut CJiebaTokens) {
    // SAFETY: `t` is null or allocated by `jieba_tokenize`.
    unsafe { free_boxed_slice(t, |t| (t.tokens, t.len)) };
}

/// POS-tag `s`.
///
/// The returned result must be freed with `jieba_tags_free`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(s, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tag(c: *mut CJieba, s: *const c_char, len: usize, hmm: bool) -> *mut CJiebaTags {
    // SAFETY: caller guarantees `c` and `(s, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(s, len)) };
    c_box_slice(
        j.tag(&s, hmm),
        |x| CJiebaTag {
            word: FfiStr::from_string(x.word.into()),
            tag: FfiStr::from_string(x.tag.into()),
        },
        |tags, len| CJiebaTags { tags, len },
    )
}

/// Free a `CJiebaTags` result.
///
/// # Safety
/// `t` must be null or returned by `jieba_tag`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_tags_free(t: *mut CJiebaTags) {
    // SAFETY: `t` is null or allocated by `jieba_tag`.
    unsafe { free_boxed_slice(t, |t| (t.tags, t.len)) };
}

/// Add `word` to `c`'s dictionary.
///
/// # Safety
/// `c` must be a valid, exclusively accessed `CJieba` pointer and `(word, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_add_word(c: *mut CJieba, word: *const c_char, len: usize) -> usize {
    // SAFETY: caller guarantees exclusive access to `c` and readable `(word, len)`.
    let (j, s) = unsafe { (&mut (*c).jieba, str_arg(word, len)) };
    j.add_word(&s, None, None)
}

/// Suggest a word frequency for `seg`.
///
/// # Safety
/// `c` must be a valid `CJieba` pointer and `(seg, len)` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jieba_suggest_freq(c: *mut CJieba, seg: *const c_char, len: usize) -> usize {
    // SAFETY: caller guarantees `c` and `(seg, len)` are valid.
    let (j, s) = unsafe { (&(*c).jieba, str_arg(seg, len)) };
    j.suggest_freq(&s)
}

#[cfg(test)]
mod test {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::ffi::CString;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An allocator that remembers the size of every live allocation and
    /// aborts when one is freed with a different size, which the system
    /// allocator would silently accept. Every test in this crate runs on
    /// it, so a result freed through the wrong layout fails the test run.
    struct CheckedAlloc;

    /// Open-addressed table from allocation address to size. TfIdf::default
    /// alone holds ~270k allocations, so it is sized well above that, and
    /// a freed slot becomes a tombstone that a later insert may reuse.
    const SLOTS: usize = 1 << 20;
    const EMPTY: usize = 0;
    const TOMBSTONE: usize = usize::MAX;
    /// Probes before giving up on an address, so a pathological run can
    /// never hang the tests; an untracked address is simply not checked.
    const MAX_PROBES: usize = 128;
    static PTRS: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(EMPTY) }; SLOTS];
    static SIZES: [AtomicUsize; SLOTS] = [const { AtomicUsize::new(0) }; SLOTS];

    fn slot(ptr: usize) -> usize {
        (ptr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) & (SLOTS - 1)
    }

    fn record(ptr: *mut u8, size: usize) {
        let key = ptr as usize;
        let mut i = slot(key);
        for _ in 0..MAX_PROBES {
            let stored = PTRS[i].load(Ordering::Acquire);
            if (stored == EMPTY || stored == TOMBSTONE)
                && PTRS[i]
                    .compare_exchange(stored, key, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                SIZES[i].store(size, Ordering::Release);
                return;
            }
            i = (i + 1) & (SLOTS - 1);
        }
    }

    fn check_and_forget(ptr: *mut u8, size: usize) {
        let key = ptr as usize;
        let mut i = slot(key);
        for _ in 0..MAX_PROBES {
            let stored = PTRS[i].load(Ordering::Acquire);
            if stored == key {
                let recorded = SIZES[i].load(Ordering::Acquire);
                if recorded != size {
                    eprintln!("freeing {size} bytes at {ptr:p} that were allocated as {recorded} bytes");
                    std::process::abort();
                }
                PTRS[i].store(TOMBSTONE, Ordering::Release);
                return;
            }
            if stored == EMPTY {
                return; // never tracked
            }
            i = (i + 1) & (SLOTS - 1);
        }
    }

    unsafe impl GlobalAlloc for CheckedAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let p = unsafe { System.alloc(layout) };
            if !p.is_null() {
                record(p, layout.size());
            }
            p
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            check_and_forget(ptr, layout.size());
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            check_and_forget(ptr, layout.size());
            let p = unsafe { System.realloc(ptr, layout, new_size) };
            if !p.is_null() {
                record(p, new_size);
            }
            p
        }
    }

    #[global_allocator]
    static ALLOC: CheckedAlloc = CheckedAlloc;

    const SENTENCE: &str = "我是拖拉机学院手扶拖拉机专业的。不用多久，我就会升职加薪，当上CEO，走上人生巅峰。";

    fn c_sentence() -> CString {
        CString::new(SENTENCE).unwrap()
    }

    unsafe fn words_to_vec(c_words: *mut CJiebaWords) -> Vec<String> {
        let c_words = unsafe { &*c_words };
        let words = unsafe { std::slice::from_raw_parts(c_words.words, c_words.len) };
        words
            .iter()
            .map(|w| {
                let bytes = unsafe { std::slice::from_raw_parts(w.data as *const u8, w.len) };
                String::from_utf8(bytes.to_vec()).unwrap()
            })
            .collect()
    }

    #[test]
    fn test_jieba_new_and_free() {
        let jieba = jieba_new();
        unsafe { jieba_free(jieba) };
    }

    #[test]
    fn test_jieba_empty_and_free() {
        let jieba = jieba_empty();
        unsafe { jieba_free(jieba) };
    }

    #[test]
    fn test_jieba_add_word() {
        let jieba = jieba_empty();
        let word = "今天";
        let c_word = CString::new(word).unwrap();
        unsafe {
            jieba_add_word(jieba, c_word.as_ptr(), word.len());
            jieba_free(jieba)
        };
    }

    #[test]
    fn test_ffi_str_round_trip() {
        for s in ["", "a", "拖拉机", &"x".repeat(1000)] {
            let mut f = FfiStr::from_string(s.to_string());
            assert_eq!(f.len, s.len());
            unsafe { f.free() };
            assert!(f.data.is_null());
            assert!(!f.owned);
        }
        unsafe { jieba_str_free(ptr::null_mut()) };
    }

    #[test]
    fn test_cut_results_free_with_their_own_layout() {
        let jieba = jieba_new();
        let s = c_sentence();
        unsafe {
            for hmm in [false, true] {
                let words = jieba_cut(jieba, s.as_ptr(), SENTENCE.len(), hmm);
                let got = words_to_vec(words);
                assert_eq!(got[..3], ["我", "是", "拖拉机"]);
                jieba_words_free(words);

                let words = jieba_cut_for_search(jieba, s.as_ptr(), SENTENCE.len(), hmm);
                assert!(!words_to_vec(words).is_empty());
                jieba_words_free(words);
            }
            let words = jieba_cut_all(jieba, s.as_ptr(), SENTENCE.len());
            assert!(words_to_vec(words).contains(&"拖拉机".to_string()));
            jieba_words_free(words);

            let empty = jieba_cut(jieba, s.as_ptr(), 0, true);
            assert_eq!((*empty).len, 0);
            jieba_words_free(empty);
            jieba_words_free(ptr::null_mut());
            jieba_free(jieba);
        }
    }

    #[test]
    fn test_tokens_and_tags_free_with_their_own_layout() {
        let jieba = jieba_new();
        let s = c_sentence();
        unsafe {
            for mode in [TokenizeMode::Default, TokenizeMode::Search] {
                let tokens = jieba_tokenize(jieba, s.as_ptr(), SENTENCE.len(), mode, true);
                let first = &*(*tokens).tokens;
                assert_eq!((first.start, first.end), (0, 1));
                jieba_tokens_free(tokens);
            }
            let tags = jieba_tag(jieba, s.as_ptr(), SENTENCE.len(), true);
            let first = &*(*tags).tags;
            let tag = std::slice::from_raw_parts(first.tag.data as *const u8, first.tag.len);
            assert_eq!(tag, b"r");
            jieba_tags_free(tags);
            jieba_tokens_free(ptr::null_mut());
            jieba_tags_free(ptr::null_mut());
            jieba_free(jieba);
        }
    }

    #[test]
    fn test_keyword_results_leave_allowed_pos_to_the_caller() {
        let jieba = jieba_new();
        let tfidf = jieba_tfidf_new(jieba);
        let s = c_sentence();
        let allowed: Vec<CString> = ["n", "v"].iter().map(|p| CString::new(*p).unwrap()).collect();
        let allowed_ptrs: Vec<*const c_char> = allowed.iter().map(|p| p.as_ptr()).collect();
        unsafe {
            for (ptrs, len) in [(allowed_ptrs.as_ptr(), allowed_ptrs.len()), (ptr::null(), 0)] {
                let words = jieba_tfidf_extract(tfidf, s.as_ptr(), SENTENCE.len(), 3, ptrs, len);
                assert_eq!(words_to_vec(words).len(), 3);
                jieba_words_free(words);

                let words = jieba_textrank_extract(jieba, s.as_ptr(), SENTENCE.len(), 3, ptrs, len);
                assert_eq!(words_to_vec(words).len(), 3);
                jieba_words_free(words);
            }
            jieba_tfidf_free(tfidf);
            jieba_free(jieba);
        }
        // The caller's strings are still intact and still the caller's to free.
        assert_eq!(allowed[0].to_str().unwrap(), "n");
        drop(allowed);
    }
}
