use std::cell::Cell;
use std::io::BufRead;
use std::mem::MaybeUninit;

use crate::FxHashMap;
use crate::errors::Error;
use crate::scratch::{Pooled, ScratchBuf, assume_init_slice, release_if_huge};
use crate::unicode::{char_count, is_skip_connector};
use jieba_macros::generate_hmm_f32_data;

pub const NUM_STATES: usize = 4;

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone, Copy)]
pub enum State {
    Begin = 0,
    End = 1,
    Middle = 2,
    Single = 3,
}

/// Allowed predecessor states for each state `(Begin=0, End=1, Middle=2, Single=3)`.
///
/// The first entry (`PREV_STATE_0`) has the lower state index (`End`/`Begin`)
/// and the second (`PREV_STATE_1`) has the higher (`Single`/`Middle`).
/// Strict `p0 > p1` comparisons in Viterbi therefore break ties toward the
/// higher state, matching Python jieba.
static ALLOWED_PREV_STATUS: [[State; 2]; NUM_STATES] = [
    [State::End, State::Single],
    [State::Begin, State::Middle],
    [State::Begin, State::Middle],
    [State::End, State::Single],
];

/// First predecessor index per state, aligned with `TRANS0` and SIMD shuffle lanes.
pub(crate) const PREV_STATE_0: [usize; NUM_STATES] = [
    ALLOWED_PREV_STATUS[0][0] as usize,
    ALLOWED_PREV_STATUS[1][0] as usize,
    ALLOWED_PREV_STATUS[2][0] as usize,
    ALLOWED_PREV_STATUS[3][0] as usize,
];

/// Second predecessor index per state, aligned with `TRANS1` and SIMD shuffle lanes.
pub(crate) const PREV_STATE_1: [usize; NUM_STATES] = [
    ALLOWED_PREV_STATUS[0][1] as usize,
    ALLOWED_PREV_STATUS[1][1] as usize,
    ALLOWED_PREV_STATUS[2][1] as usize,
    ALLOWED_PREV_STATUS[3][1] as usize,
];

generate_hmm_f32_data!();

const MIN_FLOAT: f32 = -1.0e20;
const MIN_FLOAT_F64: f64 = -3.14e100;

#[inline(always)]
fn is_hmm_han_u16(c: u16) -> bool {
    (HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16).contains(&c)
}

/// Splits an ASCII slice into connected alphanumeric tokens and single-character
/// symbol tokens.
fn for_each_skip_part<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    debug_assert!(text.is_ascii());
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let cur = pos
            + bytes[pos..]
                .iter()
                .position(u8::is_ascii_alphanumeric)
                .unwrap_or(bytes.len() - pos);
        for p in pos..cur {
            emit(&text[p..p + 1]);
        }
        if cur == bytes.len() {
            break;
        }
        let mut end = cur;
        loop {
            end += bytes[end..]
                .iter()
                .position(|b| !b.is_ascii_alphanumeric())
                .unwrap_or(bytes.len() - end);
            if end + 1 < bytes.len() && is_skip_connector(bytes[end]) && bytes[end + 1].is_ascii_alphanumeric() {
                end += 1;
            } else {
                break;
            }
        }
        end += usize::from(bytes.get(end) == Some(&b'%'));
        emit(&text[cur..end]);
        pos = end;
    }
}

pub(crate) trait HmmParams {
    const IS_BUILTIN: bool = false;

    /// Whether `ch` is in the character domain decoded by Viterbi.
    fn is_hmm_char(&self, ch: u16) -> bool;

    /// Forward pass writing 4-bit predecessor masks into `prev_bits[1..chars.len()]`.
    ///
    /// Bit `s` is set iff predecessor `PREV_STATE_0[s]` strictly beat `PREV_STATE_1[s]`.
    ///
    /// # Safety
    /// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and every char satisfies
    /// `self.is_hmm_char` (for `IS_BUILTIN`, `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`).
    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State;
}

pub(crate) struct BuiltinHmm;

impl BuiltinHmm {
    #[inline(always)]
    pub(crate) fn emit_probs_u16(ch: u16) -> [f32; NUM_STATES] {
        let off = ch.wrapping_sub(HMM_HAN_MIN_U16) as usize;
        if off < EMIT_TABLE.0.len() {
            // SAFETY: `off < EMIT_TABLE.0.len()`.
            unsafe { *EMIT_TABLE.0.get_unchecked(off) }
        } else {
            [MIN_FLOAT; NUM_STATES]
        }
    }
}

impl HmmParams for BuiltinHmm {
    const IS_BUILTIN: bool = true;

    #[inline(always)]
    fn is_hmm_char(&self, ch: u16) -> bool {
        is_hmm_han_u16(ch)
    }

    #[inline(always)]
    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        // SAFETY: caller upholds `HmmParams::viterbi_forward_u16` preconditions.
        unsafe { crate::simd::viterbi_forward_u16(chars, prev_bits) }
    }
}

/// Run forward+backward Viterbi decoding into `prev_bits[..n]` and `path[..n]`.
///
/// # Safety
/// `!chars.is_empty()`, `prev_bits.len() == chars.len()`, `path.len() == chars.len()`, and `chars` satisfies `P`.
#[inline(always)]
unsafe fn viterbi_decode_into<'p, P: HmmParams>(
    chars: &[u16],
    params: &P,
    prev_bits: &mut [MaybeUninit<u8>],
    path: &'p mut [MaybeUninit<State>],
) -> &'p [State] {
    let n = chars.len();
    // SAFETY: caller guarantees bounds and `params` preconditions; backward pass initializes `path[..n]`.
    unsafe {
        let mut curr = params.viterbi_forward_u16(chars, prev_bits);
        path.get_unchecked_mut(n - 1).write(curr);
        for t in (1..n).rev() {
            let mask = prev_bits.get_unchecked(t).assume_init();
            curr = ALLOWED_PREV_STATUS[curr as usize][usize::from((mask & (1u8 << (curr as u8))) == 0)];
            path.get_unchecked_mut(t - 1).write(curr);
        }
        assume_init_slice(&path[..n])
    }
}

#[derive(Default)]
struct HmmScratch {
    prev_bits: Vec<MaybeUninit<u8>>,
    path: Vec<MaybeUninit<State>>,
}

impl ScratchBuf for HmmScratch {
    fn trim(&mut self, max_bytes: usize) {
        release_if_huge(&mut self.prev_bits, max_bytes);
        release_if_huge(&mut self.path, max_bytes);
    }
}

thread_local! {
    static HMM_SCRATCH: Cell<Option<Box<HmmScratch>>> = const { Cell::new(None) };
}

/// Heap-backed Viterbi decode for long Han runs (`> 64` chars), reusing per-thread scratch buffers.
///
/// # Safety
/// `!chars.is_empty()` and every char satisfies `P`.
#[cold]
#[inline(never)]
unsafe fn viterbi_decode_and_emit_heap<'a, P: HmmParams>(
    text: &'a str,
    chars: &[u16],
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
) {
    let mut scratch = Pooled::take(&HMM_SCRATCH);
    let n = chars.len();
    if scratch.prev_bits.len() < n {
        scratch.prev_bits.resize(n, MaybeUninit::uninit());
    }
    if scratch.path.len() < n {
        scratch.path.resize(n, MaybeUninit::uninit());
    }
    let HmmScratch { prev_bits, path } = &mut *scratch;
    // SAFETY: `prev_bits[..n]` and `path[..n]` have length `chars.len()`; caller upholds `params` preconditions.
    let decoded = unsafe { viterbi_decode_into(chars, params, &mut prev_bits[..n], &mut path[..n]) };
    emit_path(text, decoded, byte_at, words);
}

#[inline(always)]
fn emit_path<'a>(
    text: &'a str,
    path: &[State],
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
) {
    let n = path.len();
    let mut begin = 0usize;
    let mut next = 0usize;
    for (i, &st) in path.iter().enumerate() {
        match st {
            State::Begin => begin = i,
            State::End => {
                words(&text[byte_at(begin)..byte_at(i + 1)], i + 1 - begin);
                next = i + 1;
            }
            State::Single => {
                words(&text[byte_at(i)..byte_at(i + 1)], 1);
                next = i + 1;
            }
            State::Middle => {}
        }
    }
    if next < n {
        words(&text[byte_at(next)..byte_at(n)], n - next);
    }
}

/// Cut a Han run (`chars.len() >= 2`) using `params`.
///
/// Most out-of-vocabulary Han runs in real text are 2–3 characters (unknown
/// bigrams, names, short terms), so `n == 2` and `n == 3` evaluate the 2 or 4
/// legal state paths directly for the builtin `f32` model without writing
/// backpointers.
///
/// # Safety
/// `chars.len() >= 2` and every char satisfies `params.is_hmm_char`
/// (for `IS_BUILTIN`, `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`).
#[inline(always)]
unsafe fn cut_han_run_u16<'a, P: HmmParams>(
    text: &'a str,
    chars: &[u16],
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
) {
    let n = chars.len();
    if P::IS_BUILTIN && n == 2 {
        let em0 = BuiltinHmm::emit_probs_u16(chars[0]);
        let em1 = BuiltinHmm::emit_probs_u16(chars[1]);
        let o0 = byte_at(0);
        let o2 = byte_at(2);
        // Only two valid 2-char paths exist: BE (one 2-char word) vs SS (two 1-char words).
        if (INITIAL_PROBS[0] + em0[0]) + TRANS_PROBS[0][1] + em1[1]
            > (INITIAL_PROBS[3] + em0[3]) + TRANS_PROBS[3][3] + em1[3]
        {
            words(&text[o0..o2], 2);
        } else {
            let mid = byte_at(1);
            words(&text[o0..mid], 1);
            words(&text[mid..o2], 1);
        }
        return;
    }
    if P::IS_BUILTIN && n == 3 {
        let e0 = BuiltinHmm::emit_probs_u16(chars[0]);
        let e1 = BuiltinHmm::emit_probs_u16(chars[1]);
        let e2 = BuiltinHmm::emit_probs_u16(chars[2]);
        let b0 = INITIAL_PROBS[0] + e0[0];
        let s0 = INITIAL_PROBS[3] + e0[3];
        // Four valid 3-char paths: SBE, BME, BES, SSS.
        let s_sbe = ((s0 + TRANS_PROBS[3][0] + e1[0]) + TRANS_PROBS[0][1]) + e2[1];
        let s_bme = ((b0 + TRANS_PROBS[0][2] + e1[2]) + TRANS_PROBS[2][1]) + e2[1];
        let s_bes = ((b0 + TRANS_PROBS[0][1] + e1[1]) + TRANS_PROBS[1][3]) + e2[3];
        let s_sss = ((s0 + TRANS_PROBS[3][3] + e1[3]) + TRANS_PROBS[3][3]) + e2[3];
        let o0 = byte_at(0);
        let o3 = byte_at(3);
        if s_sbe.max(s_bme) > s_bes.max(s_sss) {
            if s_sbe > s_bme {
                let o1 = byte_at(1);
                words(&text[o0..o1], 1);
                words(&text[o1..o3], 2);
            } else {
                words(&text[o0..o3], 3);
            }
        } else if s_bes > s_sss {
            let o2 = byte_at(2);
            words(&text[o0..o2], 2);
            words(&text[o2..o3], 1);
        } else {
            let o1 = byte_at(1);
            let o2 = byte_at(2);
            words(&text[o0..o1], 1);
            words(&text[o1..o2], 1);
            words(&text[o2..o3], 1);
        }
        return;
    }

    const STACK_MAX: usize = 64;
    if n <= STACK_MAX {
        let mut prev_bits = [MaybeUninit::uninit(); STACK_MAX];
        let mut path = [MaybeUninit::uninit(); STACK_MAX];
        // SAFETY: `2 <= n <= STACK_MAX`, caller guarantees Han range.
        let decoded = unsafe { viterbi_decode_into(chars, params, &mut prev_bits[..n], &mut path[..n]) };
        emit_path(text, decoded, byte_at, words);
    } else {
        // SAFETY: `n > STACK_MAX >= 2`, caller guarantees Han range.
        unsafe { viterbi_decode_and_emit_heap(text, chars, byte_at, words, params) };
    }
}

#[inline(always)]
fn cut_block_with<'a, P: HmmParams>(
    b: &crate::splitter::MatchedBlock<'a, '_>,
    x: usize,
    y: usize,
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
) {
    let mut i = x;
    while i < y {
        let matched = params.is_hmm_char(b.chars[i]);
        let mut j = i + 1;
        while j < y && params.is_hmm_char(b.chars[j]) == matched {
            j += 1;
        }
        let start = byte_at(i);
        let end = byte_at(j);
        if matched && j - i > 1 {
            // SAFETY: `j - i >= 2` and every char in `b.chars[i..j]` passed `params.is_hmm_char`.
            unsafe { cut_han_run_u16(b.text, &b.chars[i..j], |k| byte_at(i + k), words, params) };
        } else if matched {
            words(&b.text[start..end], 1);
        } else {
            // A non-ASCII char here is a CJK ideograph outside `params`' HMM
            // domain (e.g. Ext A, compatibility, non-BMP, or U+9FD6..=U+9FFF).
            // Emit each on its own, as `hmm == false` does, instead of joining
            // it to its neighbours.
            let mut k = i;
            while k < j {
                let mut m = k + 1;
                if b.chars[k] < 0x80 {
                    while m < j && b.chars[m] < 0x80 {
                        m += 1;
                    }
                    for_each_skip_part(&b.text[byte_at(k)..byte_at(m)], |part| words(part, char_count(part)));
                } else {
                    words(&b.text[byte_at(k)..byte_at(m)], 1);
                }
                k = m;
            }
        }
        i = j;
    }
}

#[inline(always)]
pub(crate) fn cut_block<'a, P: HmmParams>(
    b: &crate::splitter::MatchedBlock<'a, '_>,
    x: usize,
    y: usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
) {
    if b.offsets.is_empty() {
        cut_block_with(b, x, y, |k| k * 3, words, params);
    } else {
        // SAFETY: `b.offsets.len() == b.chars.len() + 1` and `k <= y <= b.chars.len()`.
        let at = |k| unsafe { *b.offsets.get_unchecked(k) as usize };
        cut_block_with(b, x, y, at, words, params);
    }
}

/// A runtime-loadable HMM model for custom segmentation.
#[derive(Debug, Clone)]
pub struct HmmModel {
    initial_probs: [f64; NUM_STATES],
    trans_probs: [[f64; NUM_STATES]; NUM_STATES],
    emit_probs: FxHashMap<u16, [f64; NUM_STATES]>,
}

impl HmmParams for HmmModel {
    #[inline(always)]
    fn is_hmm_char(&self, ch: u16) -> bool {
        is_hmm_han_u16(ch) || (ch >= 0x80 && self.emit_probs.contains_key(&ch))
    }

    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        let t = &self.trans_probs;
        let t0: [f64; NUM_STATES] = std::array::from_fn(|s| t[PREV_STATE_0[s]][s]);
        let t1: [f64; NUM_STATES] = std::array::from_fn(|s| t[PREV_STATE_1[s]][s]);
        let emit = |ch: u16| self.emit_probs.get(&ch).copied().unwrap_or([MIN_FLOAT_F64; NUM_STATES]);
        let em0 = emit(chars[0]);
        let mut v = std::array::from_fn(|i| self.initial_probs[i] + em0[i]);
        for step in 1..chars.len() {
            let em = emit(chars[step]);
            let mut mask = 0u8;
            let mut next = [0.0f64; NUM_STATES];
            for s in 0..NUM_STATES {
                let p0 = (v[PREV_STATE_0[s]] + t0[s]) + em[s];
                let p1 = (v[PREV_STATE_1[s]] + t1[s]) + em[s];
                next[s] = if p0 > p1 { p0 } else { p1 };
                mask |= u8::from(p0 > p1) << s;
            }
            v = next;
            prev_bits[step].write(mask);
        }
        if v[State::End as usize] > v[State::Single as usize] {
            State::End
        } else {
            State::Single
        }
    }
}

impl HmmModel {
    /// Load an HMM model from a reader in the `hmm.model` file format.
    pub fn load<R: BufRead>(reader: &mut R) -> Result<Self, Error> {
        let mut lines = Vec::new();
        for line in reader.lines() {
            let l = line?;
            let t = l.trim();
            if !t.is_empty() && !t.starts_with('#') {
                lines.push(t.to_string());
            }
        }
        let err = Error::InvalidHmmModel;
        if lines.len() < 9 {
            return Err(err(format!("expected >= 9 lines, got {}", lines.len())));
        }
        let row = |s: &str| -> Result<[f64; NUM_STATES], Error> {
            s.split_whitespace()
                .map(|v| v.parse().map_err(|e| err(format!("invalid `{v}`: {e}"))))
                .collect::<Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|v: Vec<_>| err(format!("expected {NUM_STATES} values, got {}", v.len())))
        };
        let initial_probs = row(&lines[0])?;
        let mut trans_probs = [[0.0; NUM_STATES]; NUM_STATES];
        let mut emit_probs = FxHashMap::default();
        for i in 0..NUM_STATES {
            trans_probs[i] = row(&lines[1 + i])?;
            for pair in lines[5 + i].split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let (ch_s, prob_s) = pair
                    .rsplit_once(':')
                    .ok_or_else(|| err(format!("invalid pair `{pair}`")))?;
                let mut cs = ch_s.chars();
                let ch = cs
                    .next()
                    .filter(|_| cs.next().is_none())
                    .ok_or_else(|| err(format!("bad key `{pair}`")))?;
                let prob: f64 = prob_s.parse().map_err(|e| err(format!("invalid emit: {e}")))?;
                if let Ok(c16) = u16::try_from(ch as u32) {
                    emit_probs.entry(c16).or_insert([MIN_FLOAT_F64; NUM_STATES])[i] = prob;
                }
            }
        }
        Ok(HmmModel {
            initial_probs,
            trans_probs,
            emit_probs,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use expect_test::expect;

    use super::{BuiltinHmm, HmmParams, State, cut_block, viterbi_decode_into};

    fn cut_with<'a>(sentence: &'a str, words: &mut Vec<&'a str>, params: &impl HmmParams) {
        let mut offsets: Vec<u32> = sentence.char_indices().map(|(i, _)| i as u32).collect();
        offsets.push(sentence.len() as u32);
        let chars: Vec<u16> = sentence
            .chars()
            .map(|c| u16::try_from(c as u32).unwrap_or(crate::splitter::NON_BMP_CHAR))
            .collect();
        let b = crate::splitter::MatchedBlock {
            text: sentence,
            chars: &chars,
            offsets: &offsets,
            has_ascii: true,
        };
        cut_block(&b, 0, chars.len(), &mut |word, _| words.push(word), params);
    }

    fn cut<'a>(sentence: &'a str, words: &mut Vec<&'a str>) {
        cut_with(sentence, words, &BuiltinHmm);
    }

    #[test]
    #[allow(non_snake_case)]
    fn test_viterbi() {
        let sentence = "小明硕士毕业于中国科学院计算所";
        let chars: Vec<u16> = sentence.chars().map(|c| c as u16).collect();
        let c_len = chars.len();
        let mut prev_bits = vec![MaybeUninit::new(0u8); c_len];
        let mut best_path = vec![MaybeUninit::<State>::uninit(); c_len];
        // SAFETY: `chars` is non-empty, all chars are CJK (`U+4E00..=U+9FD5`), and slice lengths match `c_len`.
        let best_path = unsafe { viterbi_decode_into(&chars, &BuiltinHmm, &mut prev_bits, &mut best_path) };
        expect![[
            r#"[Begin, End, Begin, End, Begin, Middle, End, Begin, End, Begin, Middle, End, Begin, End, Single]"#
        ]]
        .assert_eq(&format!("{:?}", best_path));
    }

    #[test]
    fn test_hmm_cut_ties_go_to_the_higher_state() {
        let mut words = Vec::new();
        cut("龘龘龘", &mut words);
        expect![[r#"["龘", "龘", "龘"]"#]].assert_eq(&format!("{:?}", words));
        words.clear();
        cut("龘龘龘龘龘", &mut words);
        expect![[r#"["龘", "龘", "龘", "龘", "龘"]"#]].assert_eq(&format!("{:?}", words));
        words.clear();
        // Missing emission on 龘 collapses predecessor scores to a tie; higher state (S) wins.
        cut("一一龘", &mut words);
        expect![[r#"["一", "一", "龘"]"#]].assert_eq(&format!("{:?}", words));
        words.clear();
        cut("一一一龘", &mut words);
        expect![[r#"["一一", "一", "龘"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_custom_hmm_model_preserves_f64_precision() {
        use std::io::BufReader;

        use super::HmmModel;

        // Differences beyond f32 precision (-0.69314718 vs -0.69314719) must remain distinct.
        let model_data = "\
-0.69314718 -3.14e100 -3.14e100 -0.69314719
-3.14e100 0.0 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 0.0
中:0.0
中:0.0
中:-3.14e100
中:0.0
";
        let model = HmmModel::load(&mut BufReader::new(model_data.as_bytes())).unwrap();
        let mut words = Vec::new();
        cut_with("中中", &mut words, &model);
        assert_eq!(words, vec!["中中"]);
    }

    #[test]
    fn test_hmm_cut() {
        let sentence = "小明硕士毕业于中国科学院计算所";
        let mut words = Vec::with_capacity(sentence.chars().count() / 2);
        cut(sentence, &mut words);
        expect![[r#"["小明", "硕士", "毕业于", "中国", "科学院", "计算", "所"]"#]].assert_eq(&format!("{:?}", words));
    }

    #[test]
    fn test_hmm_cut_keeps_connected_alphanumerics_together() {
        let mut got = Vec::new();
        for sentence in [
            "1.0",
            "1.2.3",
            "WES-5.4.5",
            "G260911-0711",
            "ISU-CNS24093",
            "E4850B-I",
            "OPENSSL_1_1_1",
            "well-known",
            "3.14",
            "50%",
            "abc-",
            "-abc",
        ] {
            let mut words = Vec::new();
            cut(sentence, &mut words);
            got.push(format!("{} -> {:?}", sentence, words));
        }
        expect![[r#"
            1.0 -> ["1.0"]
            1.2.3 -> ["1.2.3"]
            WES-5.4.5 -> ["WES-5.4.5"]
            G260911-0711 -> ["G260911-0711"]
            ISU-CNS24093 -> ["ISU-CNS24093"]
            E4850B-I -> ["E4850B-I"]
            OPENSSL_1_1_1 -> ["OPENSSL_1_1_1"]
            well-known -> ["well-known"]
            3.14 -> ["3.14"]
            50% -> ["50%"]
            abc- -> ["abc", "-"]
            -abc -> ["-", "abc"]"#]]
        .assert_eq(&got.join("\n"));
    }

    #[test]
    fn test_legacy_generate_hmm_data_macro_compat() {
        #[allow(dead_code)]
        mod legacy {
            const MIN_FLOAT: f64 = -3.14e100;
            jieba_macros::generate_hmm_data!();
        }
        let _: &[f64; 4] = &legacy::INITIAL_PROBS;
        let _: &[[f64; 4]; 4] = &legacy::TRANS_PROBS;
        assert_eq!(legacy::EMIT_NONE, u16::MAX);
        const { assert!(legacy::EMIT_MIN_CHAR >= 0x4E00) };
        assert!(!legacy::EMIT_INDEX.is_empty());
        assert!(!legacy::EMIT_PROBS.is_empty());
    }

    #[test]
    fn test_hmm_cut_splits_ascii_symbol_runs() {
        let cases = [
            ("+#&", vec!["+", "#", "&"]),
            ("---", vec!["-", "-", "-"]),
            ("abc+#&def", vec!["abc", "+", "#", "&", "def"]),
            ("a---b", vec!["a", "-", "-", "-", "b"]),
            ("foo--bar", vec!["foo", "-", "-", "bar"]),
            ("50%%", vec!["50%", "%"]),
        ];
        for (input, expected) in cases {
            let mut words = Vec::new();
            cut(input, &mut words);
            assert_eq!(words, expected, "{input}");
        }
    }

    #[test]
    fn test_custom_hmm_model_runs_on_non_builtin_cjk_chars() {
        use std::io::BufReader;

        use super::HmmModel;

        // Force BE pairs on 中 (U+4E2D), 䶯 (U+4DAF, Ext A), 鿖 (U+9FD6, > U+9FD5), and 豈 (U+F900, Compat).
        let model_data = "\
0.0 -3.14e100 -3.14e100 -3.14e100
-3.14e100 0.0 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 -3.14e100
-3.14e100 -3.14e100 -3.14e100 -3.14e100
中:0.0,䶯:0.0,鿖:0.0,豈:0.0
中:0.0,䶯:0.0,鿖:0.0,豈:0.0
中:-3.14e100,䶯:-3.14e100,鿖:-3.14e100,豈:-3.14e100
中:-3.14e100,䶯:-3.14e100,鿖:-3.14e100,豈:-3.14e100
";
        let model = HmmModel::load(&mut BufReader::new(model_data.as_bytes())).unwrap();
        for (input, expected) in [
            ("中中", vec!["中中"]),
            ("䶯䶯", vec!["䶯䶯"]),
            ("鿖鿖", vec!["鿖鿖"]),
            ("豈豈", vec!["豈豈"]),
            ("中䶯", vec!["中䶯"]),
            ("䶯鿖", vec!["䶯鿖"]),
            ("中䶯鿖中", vec!["中䶯", "鿖中"]),
            // Characters absent from both the builtin range and the custom model stay separate.
            ("䶯䶰", vec!["䶯", "䶰"]),
            ("䶰䶱", vec!["䶰", "䶱"]),
        ] {
            let mut words = Vec::new();
            cut_with(input, &mut words, &model);
            assert_eq!(words, expected, "{input}");
        }
    }

    #[test]
    fn test_custom_hmm_model_ignores_ascii_emit_probs() {
        use std::io::BufReader;

        use super::HmmModel;

        // Include ASCII letters, digits, and connectors in `emit_probs` with strong B/M/E
        // probabilities that would merge/shred tokens if `is_hmm_char` matched `ch < 0x80`.
        let ascii_chars = [
            '0', '1', '2', '3', '5', 'a', 'b', 'c', 'e', 'k', 'l', 'n', 'o', 'w', '.', '-', '%',
        ];
        let emit_zero = ascii_chars
            .iter()
            .map(|c| format!("{c}:0.0"))
            .collect::<Vec<_>>()
            .join(",");
        let emit_single = ascii_chars
            .iter()
            .map(|c| format!("{c}:-1.0"))
            .collect::<Vec<_>>()
            .join(",");
        let emit_min = ascii_chars
            .iter()
            .map(|c| format!("{c}:-3.14e100"))
            .collect::<Vec<_>>()
            .join(",");
        // Force BE pairs (with S as a lower-scoring fallback for odd lengths), so routing
        // ASCII through Viterbi would shred `1.2.3`, `50%`, and `well-known` and merge
        // them across adjacent CJK chars.
        let model_data = format!(
            "\
0.0 -3.14e100 -3.14e100 -1.0
-3.14e100 0.0 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 0.0
-3.14e100 -3.14e100 -3.14e100 -3.14e100
0.0 -3.14e100 -3.14e100 0.0
中:0.0,{emit_zero}
中:0.0,{emit_zero}
中:-3.14e100,{emit_min}
中:-1.0,{emit_single}
"
        );
        let model = HmmModel::load(&mut BufReader::new(model_data.as_bytes())).unwrap();
        for (input, expected) in [
            ("1.2.3", vec!["1.2.3"]),
            ("50%", vec!["50%"]),
            ("well-known", vec!["well-known"]),
            ("abc50%well-known1.2.3", vec!["abc50%", "well-known1.2.3"]),
            ("中1.2.3中", vec!["中", "1.2.3", "中"]),
            ("中50%well-known中中", vec!["中", "50%", "well-known", "中中"]),
        ] {
            let mut words = Vec::new();
            cut_with(input, &mut words, &model);
            assert_eq!(words, expected, "{input}");
        }
    }
}
