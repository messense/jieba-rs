//! Portable scalar fallback backend.

use std::mem::MaybeUninit;

use crate::hmm::{BuiltinHmm, INITIAL_PROBS, State, TRANS_PROBS};

/// `None` indicates no SIMD chunk decoder is active; callers compile out the SIMD loop.
#[allow(dead_code)]
pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = None;

/// No-op chunk decoder; callers fall straight into the scalar tail.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(_bytes: &[u8], _pos: usize, _dst: *mut u16) -> (usize, usize) {
    (0, 0)
}

/// Scalar 4-state HMM Viterbi forward pass.
///
/// # Safety
///
/// Caller must ensure `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and
/// every `ch` in `chars` is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    debug_assert!(!chars.is_empty() && prev_bits.len() >= chars.len());
    let init = INITIAL_PROBS;
    let trans = TRANS_PROBS;
    let trans0: [f32; 4] = [trans[1][0], trans[0][1], trans[0][2], trans[1][3]];
    let trans1: [f32; 4] = [trans[3][0], trans[2][1], trans[2][2], trans[3][3]];

    let em0 = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(0) });
    let mut prev_v = [init[0] + em0[0], init[1] + em0[1], init[2] + em0[2], init[3] + em0[3]];

    for t in 1..chars.len() {
        let em = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(t) });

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
        unsafe { prev_bits.get_unchecked_mut(t).write(mask) };
    }

    if prev_v[1] > prev_v[3] {
        State::End
    } else {
        State::Single
    }
}
