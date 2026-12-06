use std::io::BufRead;
use std::mem::MaybeUninit;

use crate::FxHashMap;
use crate::errors::Error;
use jieba_macros::generate_hmm_f32_data;

/// HMM-specific CJK range `[\u{4E00}-\u{9FD5}]`, the range the generated
/// emission table covers.
#[inline(always)]
fn is_hmm_han(c: char) -> bool {
    matches!(c, HMM_HAN_MIN..=HMM_HAN_MAX)
}

#[inline(always)]
fn is_hmm_han_u16(c: u16) -> bool {
    (HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16).contains(&c)
}

/// Characters that join two alphanumeric runs into one token.
#[inline(always)]
pub(crate) fn is_skip_connector(b: u8) -> bool {
    matches!(b, b'.' | b'_' | b'-')
}

/// [`is_skip_connector`] over a `char`, for callers that iterate characters.
#[inline(always)]
pub(crate) fn is_skip_connector_char(c: char) -> bool {
    matches!(c, '.' | '_' | '-')
}

/// Length of the alphanumeric token starting at `start`, which must be an ASCII
/// alphanumeric byte.
#[inline]
fn skip_match_len(bytes: &[u8], start: usize) -> usize {
    debug_assert!(bytes[start].is_ascii_alphanumeric());
    let mut end = start;
    loop {
        while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
            end += 1;
        }
        if end + 1 < bytes.len() && is_skip_connector(bytes[end]) && bytes[end + 1].is_ascii_alphanumeric() {
            end += 1;
        } else {
            break;
        }
    }
    if end < bytes.len() && bytes[end] == b'%' {
        end += 1;
    }
    end - start
}

/// Splits a non-CJK block into the same alternating sequence of unmatched gaps
/// and matched runs that `Regex::find_iter` produced for `re_skip`.
struct HmmSkipSplitter<'t> {
    text: &'t str,
    pos: usize,
    pending: Option<&'t str>,
}

impl<'t> HmmSkipSplitter<'t> {
    #[inline]
    fn new(text: &'t str) -> Self {
        HmmSkipSplitter {
            text,
            pos: 0,
            pending: None,
        }
    }
}

impl<'t> Iterator for HmmSkipSplitter<'t> {
    type Item = &'t str;

    fn next(&mut self) -> Option<&'t str> {
        if let Some(matched) = self.pending.take() {
            return Some(matched);
        }
        if self.pos >= self.text.len() {
            return None;
        }
        let bytes = self.text.as_bytes();
        let gap_start = self.pos;
        let mut cursor = self.pos;
        while cursor < bytes.len() && !bytes[cursor].is_ascii_alphanumeric() {
            cursor += 1;
        }
        if cursor == bytes.len() {
            self.pos = bytes.len();
            return Some(&self.text[gap_start..]);
        }
        let len = skip_match_len(bytes, cursor);
        let matched = &self.text[cursor..cursor + len];
        self.pos = cursor + len;
        if cursor == gap_start {
            return Some(matched);
        }
        self.pending = Some(matched);
        Some(&self.text[gap_start..cursor])
    }
}

pub const NUM_STATES: usize = 4;

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone, Copy)]
pub enum State {
    Begin = 0,
    End = 1,
    Middle = 2,
    Single = 3,
}

static ALLOWED_PREV_STATUS: [[State; 2]; NUM_STATES] = [
    // Can precede State::Begin
    [State::End, State::Single],
    // Can precede State::End
    [State::Begin, State::Middle],
    // Can precede State::Middle
    [State::Begin, State::Middle],
    // Can precede State::Single
    [State::End, State::Single],
];

generate_hmm_f32_data!();

const MIN_FLOAT: f32 = -1.0e20;
const MIN_FLOAT_F64: f64 = -3.14e100;

pub(crate) trait HmmParams {
    const IS_BUILTIN: bool = false;
    /// Forward pass of Viterbi writing 4-bit packed predecessor masks into `prev_bits[1..chars.len()]`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and
    /// for `IS_BUILTIN == true` every `ch` in `chars` is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State;
}

/// The compile-time embedded HMM parameters.
pub(crate) struct BuiltinHmm;

impl BuiltinHmm {
    #[inline(always)]
    pub(crate) fn emit_probs_u16(ch: u16) -> [f32; NUM_STATES] {
        let offset = ch.wrapping_sub(HMM_HAN_MIN_U16) as usize;
        if offset < EMIT_TABLE.0.len() {
            // SAFETY: `offset < EMIT_TABLE.0.len()`.
            unsafe { *EMIT_TABLE.0.get_unchecked(offset) }
        } else {
            [MIN_FLOAT; NUM_STATES]
        }
    }
}

impl HmmParams for BuiltinHmm {
    const IS_BUILTIN: bool = true;

    #[inline(always)]
    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        // SAFETY: caller guarantees `chars` / `prev_bits` invariants per `HmmParams::viterbi_forward_u16`.
        unsafe { crate::simd::viterbi_forward_u16(chars, prev_bits) }
    }
}

#[derive(Default)]
pub(crate) struct HmmContext {
    /// Bit-packed predecessor choices (4 bits per step: bit `y` == 1 means `y0`, else `y1`).
    prev_bits: Vec<MaybeUninit<u8>>,
    best_path: Vec<State>,
}

impl HmmContext {
    pub(crate) fn release_if_huge(&mut self) {
        crate::release_if_huge(&mut self.prev_bits, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.best_path, crate::SCRATCH_BUDGET);
    }
}

#[inline(always)]
fn prev_state_from_mask(mask: u8, curr: State) -> State {
    let pair = ALLOWED_PREV_STATUS[curr as usize];
    if (mask & (1u8 << (curr as u8))) != 0 {
        pair[0]
    } else {
        pair[1]
    }
}

/// Emit spans decoded from a `best_path` with byte offsets given by `byte_at`.
#[inline(always)]
fn emit_path<'a>(
    text: &'a str,
    best_path: &[State],
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
) {
    let c_len = best_path.len();
    let mut begin_char = 0usize;
    let mut begin_byte = byte_at(0);
    let mut next_char = 0usize;
    let mut next_byte = begin_byte;

    for (i, &state) in best_path.iter().enumerate() {
        match state {
            State::Begin => {
                begin_char = i;
                begin_byte = byte_at(i);
            }
            State::End => {
                let end_byte = byte_at(i + 1);
                words(&text[begin_byte..end_byte], i + 1 - begin_char);
                next_char = i + 1;
                next_byte = end_byte;
            }
            State::Single => {
                let start_byte = byte_at(i);
                let end_byte = byte_at(i + 1);
                words(&text[start_byte..end_byte], 1);
                next_char = i + 1;
                next_byte = end_byte;
            }
            State::Middle => {}
        }
    }

    let run_end = byte_at(c_len);
    if next_byte < run_end {
        words(&text[next_byte..run_end], c_len - next_char);
    }
}

/// Forward pass + backtrack into caller-provided uninitialized stack `best_path[..chars.len()]`,
/// returning the initialized slice.
///
/// # Safety
///
/// Caller must ensure `1 <= chars.len() <= 64`, `best_path.len() == chars.len()`, and
/// every `ch` in `chars` is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
unsafe fn viterbi_decode_stack_u16<'a, P: HmmParams>(
    chars: &[u16],
    params: &P,
    best_path: &'a mut [MaybeUninit<State>],
) -> &'a [State] {
    const STACK_MAX: usize = 64;
    let c_len = chars.len();
    debug_assert!(!chars.is_empty() && c_len <= STACK_MAX && best_path.len() == c_len);
    let mut prev_bits = [MaybeUninit::<u8>::uninit(); STACK_MAX];
    // SAFETY: caller guarantees non-empty Han run in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`,
    // and `prev_bits[..c_len].len() == c_len`.
    let mut curr = unsafe { params.viterbi_forward_u16(chars, &mut prev_bits[..c_len]) };
    unsafe { best_path.get_unchecked_mut(c_len - 1).write(curr) };
    for t in (1..c_len).rev() {
        // SAFETY: `viterbi_forward_u16` writes every element in `prev_bits[1..c_len]`.
        let mask = unsafe { prev_bits.get_unchecked(t).assume_init() };
        curr = prev_state_from_mask(mask, curr);
        unsafe { best_path.get_unchecked_mut(t - 1).write(curr) };
    }
    // SAFETY: every element in `best_path[0..c_len]` has been initialized above.
    unsafe { std::slice::from_raw_parts(best_path.as_ptr() as *const State, c_len) }
}

/// Heap-backed Viterbi forward pass + backtrack for long Han runs (`> 64` chars).
///
/// # Safety
///
/// Caller must ensure `!chars.is_empty()` and every `ch` in `chars` is in
/// `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[cold]
#[inline(never)]
unsafe fn viterbi_decode_heap_u16<P: HmmParams>(chars: &[u16], params: &P, hmm_context: &mut HmmContext) {
    let c_len = chars.len();
    debug_assert!(!chars.is_empty());
    if hmm_context.prev_bits.len() < c_len {
        hmm_context.prev_bits.resize(c_len, MaybeUninit::uninit());
    }
    if hmm_context.best_path.len() < c_len {
        hmm_context.best_path.resize(c_len, State::Begin);
    }
    // SAFETY: caller guarantees non-empty Han run in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`,
    // and `prev_bits[..c_len].len() == c_len`.
    let mut curr = unsafe { params.viterbi_forward_u16(chars, &mut hmm_context.prev_bits[..c_len]) };
    hmm_context.best_path[c_len - 1] = curr;
    for t in (1..c_len).rev() {
        // SAFETY: `viterbi_forward_u16` writes every element in `prev_bits[1..c_len]`.
        let mask = unsafe { hmm_context.prev_bits[t].assume_init() };
        curr = prev_state_from_mask(mask, curr);
        hmm_context.best_path[t - 1] = curr;
    }
}

/// Cut a Han run `chars` (`len >= 2`) of `text` with byte offset mapper `byte_at`.
///
/// # Safety
///
/// Caller must ensure `chars.len() >= 2` and every `ch` in `chars` is in
/// `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline]
unsafe fn cut_han_run_u16<'a, P: HmmParams>(
    text: &'a str,
    chars: &[u16],
    byte_at: impl Fn(usize) -> usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
    hmm_context: &mut HmmContext,
) {
    let c_len = chars.len();
    debug_assert!(c_len >= 2);

    // Ultra-fast register-only paths for 2-char and 3-char runs (the vast majority
    // of OOV runs in real Chinese text) on BuiltinHmm where INIT[E] == INIT[M] == MIN_FLOAT.
    if P::IS_BUILTIN && c_len == 2 {
        let em0 = BuiltinHmm::emit_probs_u16(chars[0]);
        let em1 = BuiltinHmm::emit_probs_u16(chars[1]);
        let score_be = (INITIAL_PROBS[0] + em0[0]) + TRANS_PROBS[0][1] + em1[1];
        let score_ss = (INITIAL_PROBS[3] + em0[3]) + TRANS_PROBS[3][3] + em1[3];
        if score_be > score_ss {
            words(&text[byte_at(0)..byte_at(2)], 2);
        } else {
            let mid = byte_at(1);
            words(&text[byte_at(0)..mid], 1);
            words(&text[mid..byte_at(2)], 1);
        }
        return;
    }

    if P::IS_BUILTIN && c_len == 3 {
        let em0 = BuiltinHmm::emit_probs_u16(chars[0]);
        let em1 = BuiltinHmm::emit_probs_u16(chars[1]);
        let em2 = BuiltinHmm::emit_probs_u16(chars[2]);
        let b0 = INITIAL_PROBS[0] + em0[0];
        let s0 = INITIAL_PROBS[3] + em0[3];
        // At t=1:
        //   B from S0: s0 + T[S][B] + em1[B]
        //   E from B0: b0 + T[B][E] + em1[E]
        //   M from B0: b0 + T[B][M] + em1[M]
        //   S from S0: s0 + T[S][S] + em1[S]
        let b1 = s0 + TRANS_PROBS[3][0] + em1[0];
        let e1 = b0 + TRANS_PROBS[0][1] + em1[1];
        let m1 = b0 + TRANS_PROBS[0][2] + em1[2];
        let s1 = s0 + TRANS_PROBS[3][3] + em1[3];

        // At t=2: End from {B1, M1} (M1 wins ties), Single from {E1, S1} (S1 wins ties).
        // Add em2 BEFORE comparing so missing emissions (MIN_FLOAT) collapse ties identically
        // to the full Viterbi recurrence.
        let s_sbe = (b1 + TRANS_PROBS[0][1]) + em2[1];
        let s_bme = (m1 + TRANS_PROBS[2][1]) + em2[1];
        let end_from_b = s_sbe > s_bme;
        let best_end = if end_from_b { s_sbe } else { s_bme };

        let s_bes = (e1 + TRANS_PROBS[1][3]) + em2[3];
        let s_sss = (s1 + TRANS_PROBS[3][3]) + em2[3];
        let single_from_e = s_bes > s_sss;
        let best_single = if single_from_e { s_bes } else { s_sss };

        let b0_off = byte_at(0);
        let b3_off = byte_at(3);
        if best_end > best_single {
            if end_from_b {
                // S, B, E
                let b1_off = byte_at(1);
                words(&text[b0_off..b1_off], 1);
                words(&text[b1_off..b3_off], 2);
            } else {
                // B, M, E
                words(&text[b0_off..b3_off], 3);
            }
        } else if single_from_e {
            // B, E, S
            let b2_off = byte_at(2);
            words(&text[b0_off..b2_off], 2);
            words(&text[b2_off..b3_off], 1);
        } else {
            // S, S, S
            let b1_off = byte_at(1);
            let b2_off = byte_at(2);
            words(&text[b0_off..b1_off], 1);
            words(&text[b1_off..b2_off], 1);
            words(&text[b2_off..b3_off], 1);
        }
        return;
    }

    // Stack-allocated path for runs up to 64 chars (avoids touching HmmContext Vecs
    // and avoids zero-initializing unused stack bytes).
    const STACK_MAX: usize = 64;
    if c_len <= STACK_MAX {
        let mut best_path = [MaybeUninit::<State>::uninit(); STACK_MAX];
        // SAFETY: `2 <= c_len <= STACK_MAX`, `best_path[..c_len].len() == c_len`, and
        // caller guarantees every char is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
        let path_slice = unsafe { viterbi_decode_stack_u16(chars, params, &mut best_path[..c_len]) };
        emit_path(text, path_slice, byte_at, words);
        return;
    }

    // SAFETY: `c_len > STACK_MAX >= 1` and caller guarantees every char is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
    unsafe { viterbi_decode_heap_u16(chars, params, hmm_context) };
    emit_path(text, &hmm_context.best_path[..c_len], byte_at, words);
}

/// Cut a pure 3-byte BMP slice `chars` (where character `k` starts at byte
/// `base_byte + k * 3` inside `text`) with the HMM.
pub(crate) fn cut_u16_pure3<'a, P: HmmParams>(
    text: &'a str,
    chars: &[u16],
    base_byte: usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
    hmm_context: &mut HmmContext,
) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let matched = is_hmm_han_u16(chars[i]);
        let mut j = i + 1;
        while j < n && is_hmm_han_u16(chars[j]) == matched {
            j += 1;
        }
        let start = base_byte + i * 3;
        let end = base_byte + j * 3;
        if matched {
            if j - i > 1 {
                // SAFETY: `j - i >= 2` and every char in `chars[i..j]` passed `is_hmm_han_u16`.
                unsafe {
                    cut_han_run_u16(text, &chars[i..j], |k| start + k * 3, words, params, hmm_context);
                }
            } else {
                words(&text[start..end], 1);
            }
        } else {
            // Pure3Byte chars are all non-ASCII (3 bytes each), so HmmSkipSplitter
            // finds no ASCII alphanumeric and emits the whole gap as one slice!
            words(&text[start..end], j - i);
        }
        i = j;
    }
}

/// Cut a BMP slice `chars` with explicit byte `offsets` (relative to `text`) and
/// block end byte `run_end` with the HMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_u16_offsets<'a, P: HmmParams>(
    text: &'a str,
    chars: &[u16],
    offsets: &[u32],
    run_end: usize,
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
    hmm_context: &mut HmmContext,
) {
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let matched = is_hmm_han_u16(chars[i]);
        let mut j = i + 1;
        while j < n && is_hmm_han_u16(chars[j]) == matched {
            j += 1;
        }
        let start = offsets[i] as usize;
        let end = offsets.get(j).map_or(run_end, |&o| o as usize);
        if matched {
            if j - i > 1 {
                let sub_offsets = &offsets[i..j];
                // SAFETY: `j - i >= 2` and every char in `chars[i..j]` passed `is_hmm_han_u16`.
                unsafe {
                    cut_han_run_u16(
                        text,
                        &chars[i..j],
                        |k| sub_offsets.get(k).map_or(end, |&o| o as usize),
                        words,
                        params,
                        hmm_context,
                    );
                }
            } else {
                words(&text[start..end], 1);
            }
        } else {
            for x in HmmSkipSplitter::new(&text[start..end]) {
                if x.is_empty() {
                    continue;
                }
                words(x, crate::char_count(x));
            }
        }
        i = j;
    }
}

/// Cut general `(u32, char)` characters of `text` (used when a block contains non-BMP chars).
pub(crate) fn cut_with_allocated_memory<'a, P: HmmParams>(
    text: &'a str,
    chars: &[(u32, char)],
    words: &mut impl FnMut(&'a str, usize),
    params: &P,
    hmm_context: &mut HmmContext,
) {
    let n = chars.len();
    let mut i = 0;
    let mut u16_buf = Vec::new();
    while i < n {
        let matched = is_hmm_han(chars[i].1);
        let mut j = i + 1;
        while j < n && is_hmm_han(chars[j].1) == matched {
            j += 1;
        }
        let start = chars[i].0 as usize;
        let end = chars.get(j).map_or_else(
            || chars[j - 1].0 as usize + chars[j - 1].1.len_utf8(),
            |&(offset, _)| offset as usize,
        );
        if matched {
            if j - i > 1 {
                u16_buf.clear();
                u16_buf.extend(chars[i..j].iter().map(|&(_, c)| c as u16));
                let sub = &chars[i..j];
                // SAFETY: `j - i >= 2` and every char in `chars[i..j]` passed `is_hmm_han`.
                unsafe {
                    cut_han_run_u16(
                        text,
                        &u16_buf,
                        |k| sub.get(k).map_or(end, |&(o, _)| o as usize),
                        words,
                        params,
                        hmm_context,
                    );
                }
            } else {
                words(&text[start..end], 1);
            }
        } else {
            for x in HmmSkipSplitter::new(&text[start..end]) {
                if x.is_empty() {
                    continue;
                }
                words(x, crate::char_count(x));
            }
        }
        i = j;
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
    unsafe fn viterbi_forward_u16(&self, chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        let init = self.initial_probs;
        let trans = self.trans_probs;
        let trans0 = [trans[1][0], trans[0][1], trans[0][2], trans[1][3]];
        let trans1 = [trans[3][0], trans[2][1], trans[2][2], trans[3][3]];

        let emit = |ch: u16| self.emit_probs.get(&ch).copied().unwrap_or([MIN_FLOAT_F64; NUM_STATES]);

        let em0 = emit(chars[0]);
        let mut prev_v = [init[0] + em0[0], init[1] + em0[1], init[2] + em0[2], init[3] + em0[3]];

        for t in 1..chars.len() {
            let em = emit(chars[t]);

            let p0_0 = (prev_v[1] + trans0[0]) + em[0];
            let p1_0 = (prev_v[3] + trans1[0]) + em[0];
            let c0 = p0_0 > p1_0;
            let v0 = if c0 { p0_0 } else { p1_0 };

            let p0_1 = (prev_v[0] + trans0[1]) + em[1];
            let p1_1 = (prev_v[2] + trans1[1]) + em[1];
            let c1 = p0_1 > p1_1;
            let v1 = if c1 { p0_1 } else { p1_1 };

            let p0_2 = (prev_v[0] + trans0[2]) + em[2];
            let p1_2 = (prev_v[2] + trans1[2]) + em[2];
            let c2 = p0_2 > p1_2;
            let v2 = if c2 { p0_2 } else { p1_2 };

            let p0_3 = (prev_v[1] + trans0[3]) + em[3];
            let p1_3 = (prev_v[3] + trans1[3]) + em[3];
            let c3 = p0_3 > p1_3;
            let v3 = if c3 { p0_3 } else { p1_3 };

            prev_v = [v0, v1, v2, v3];
            let mask = (c0 as u8) | ((c1 as u8) << 1) | ((c2 as u8) << 2) | ((c3 as u8) << 3);
            prev_bits[t].write(mask);
        }

        if prev_v[1] > prev_v[3] {
            State::End
        } else {
            State::Single
        }
    }
}

impl HmmModel {
    /// Load an HMM model from a reader in the `hmm.model` file format.
    pub fn load<R: BufRead>(reader: &mut R) -> Result<Self, Error> {
        let mut data_lines = Vec::new();
        let mut buf = String::new();
        while reader.read_line(&mut buf)? > 0 {
            {
                let line = buf.trim();
                if !line.is_empty() && !line.starts_with('#') {
                    data_lines.push(line.to_string());
                }
            }
            buf.clear();
        }

        if data_lines.len() < 9 {
            return Err(Error::InvalidHmmModel(format!(
                "expected at least 9 data lines, got {}",
                data_lines.len()
            )));
        }

        let initial_probs = Self::parse_prob_line(&data_lines[0], "initial")?;

        let mut trans_probs = [[0.0f64; NUM_STATES]; NUM_STATES];
        for i in 0..NUM_STATES {
            trans_probs[i] = Self::parse_prob_line(&data_lines[1 + i], "transition")?;
        }

        let mut emit_probs: FxHashMap<u16, [f64; NUM_STATES]> = FxHashMap::default();
        for i in 0..NUM_STATES {
            for pair in data_lines[5 + i].split(',') {
                let pair = pair.trim();
                if pair.is_empty() {
                    continue;
                }
                let colon_pos = pair
                    .rfind(':')
                    .ok_or_else(|| Error::InvalidHmmModel(format!("invalid emit pair (missing ':'): `{pair}`")))?;
                let ch = &pair[..colon_pos];
                let mut chars = ch.chars();
                let ch = chars
                    .next()
                    .ok_or_else(|| Error::InvalidHmmModel(format!("invalid emit char: `{pair}`")))?;
                if chars.next().is_some() {
                    return Err(Error::InvalidHmmModel(format!("emit key must be one char: `{pair}`")));
                }
                let prob: f64 = pair[colon_pos + 1..]
                    .parse()
                    .map_err(|e| Error::InvalidHmmModel(format!("invalid emit prob: {e}")))?;
                if (ch as u32) < 0x1_0000 {
                    emit_probs.entry(ch as u16).or_insert([MIN_FLOAT_F64; NUM_STATES])[i] = prob;
                }
            }
        }

        Ok(HmmModel {
            initial_probs,
            trans_probs,
            emit_probs,
        })
    }

    fn parse_prob_line(line: &str, context: &str) -> Result<[f64; NUM_STATES], Error> {
        let vals: Vec<f64> = line
            .split_whitespace()
            .map(|v| {
                v.parse::<f64>()
                    .map_err(|e| Error::InvalidHmmModel(format!("invalid {context} prob `{v}`: {e}")))
            })
            .collect::<Result<_, _>>()?;
        if vals.len() != NUM_STATES {
            return Err(Error::InvalidHmmModel(format!(
                "expected {NUM_STATES} {context} values, got {}",
                vals.len()
            )));
        }
        Ok([vals[0], vals[1], vals[2], vals[3]])
    }
}

pub(crate) fn builtin_hmm() -> BuiltinHmm {
    BuiltinHmm
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use expect_test::expect;

    use super::{BuiltinHmm, HmmContext, HmmParams, State, cut_with_allocated_memory, prev_state_from_mask};

    fn decode(sentence: &str) -> Vec<(u32, char)> {
        sentence.char_indices().map(|(i, c)| (i as u32, c)).collect()
    }

    fn cut<'a>(sentence: &'a str, words: &mut Vec<&'a str>) {
        let mut hmm_context = HmmContext::default();
        let chars = decode(sentence);
        cut_with_allocated_memory(
            sentence,
            &chars,
            &mut |word, _| words.push(word),
            &BuiltinHmm,
            &mut hmm_context,
        )
    }

    #[test]
    #[allow(non_snake_case)]
    fn test_viterbi() {
        let sentence = "小明硕士毕业于中国科学院计算所";
        let chars: Vec<u16> = sentence.chars().map(|c| c as u16).collect();
        let c_len = chars.len();
        let mut prev_bits = vec![MaybeUninit::new(0u8); c_len];
        let mut best_path = vec![State::Begin; c_len];
        // SAFETY: `chars` is non-empty, all chars are CJK (`U+4E00..=U+9FD5`), and `prev_bits.len() == c_len`.
        let mut curr = unsafe { BuiltinHmm.viterbi_forward_u16(&chars, &mut prev_bits) };
        best_path[c_len - 1] = curr;
        for t in (1..c_len).rev() {
            curr = prev_state_from_mask(unsafe { prev_bits[t].assume_init() }, curr);
            best_path[t - 1] = curr;
        }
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
        let mut hmm_context = HmmContext::default();
        let sentence = "中中";
        let chars = decode(sentence);
        let mut words = Vec::new();
        cut_with_allocated_memory(sentence, &chars, &mut |w, _| words.push(w), &model, &mut hmm_context);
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
}
