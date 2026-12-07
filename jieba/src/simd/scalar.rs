//! Scalar reference backend used on targets without SIMD and in cross-backend tests.

use std::mem::MaybeUninit;

use super::end_state;
use crate::hmm::{BuiltinHmm, INITIAL_PROBS, PREV_STATE_0, PREV_STATE_1, State, TRANS0, TRANS1};

#[allow(dead_code)]
pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = None;

/// No-op scalar CJK chunk decoder (caller falls through to the scalar loop).
///
/// # Safety
/// Matches the SIMD decoder signature; always safe to call.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(_bytes: &[u8], _pos: usize, _dst: *mut u16) -> (usize, usize) {
    (0, 0)
}

/// Scalar 4-state HMM Viterbi forward pass.
///
/// # Safety
/// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and every char is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    // SAFETY: `!chars.is_empty()`.
    let em0 = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(0) });
    let mut v = std::array::from_fn(|i| INITIAL_PROBS[i] + em0[i]);
    for t in 1..chars.len() {
        // SAFETY: `t < chars.len() <= prev_bits.len()`.
        let em = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(t) });
        let mut mask = 0u8;
        let mut next = [0.0f32; 4];
        for s in 0..4 {
            let p0 = (v[PREV_STATE_0[s]] + TRANS0[s]) + em[s];
            let p1 = (v[PREV_STATE_1[s]] + TRANS1[s]) + em[s];
            next[s] = if p0 > p1 { p0 } else { p1 };
            mask |= u8::from(p0 > p1) << s;
        }
        v = next;
        // SAFETY: `t < chars.len() <= prev_bits.len()`.
        unsafe { prev_bits.get_unchecked_mut(t).write(mask) };
    }
    end_state(v[1], v[3])
}
