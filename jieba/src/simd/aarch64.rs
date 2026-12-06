//! ARM64 NEON SIMD backend.

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS_PROBS};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(24);

/// Decodes 8 main-block 3-byte CJK characters (24 bytes) per step using `vld3_u8`.
///
/// # Safety
/// - `bytes` must be a prefix of valid UTF-8 and `pos` must be on a UTF-8 char boundary.
/// - `dst` must have capacity for at least `(bytes.len() - pos) / 3` `u16`s.
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    unsafe {
        let start = pos;
        let len = bytes.len();
        let mut written = 0usize;

        let v_e4 = vdup_n_u8(0xE4);
        let v_e5 = vdup_n_u8(0xE5);
        let v_e9 = vdup_n_u8(0xE9);
        let v_b8 = vdup_n_u8(0xB8);
        let v_0f = vdup_n_u8(0x0F);
        let v_3f = vdup_n_u8(0x3F);

        while pos + 24 <= len {
            let ptr = bytes.as_ptr().add(pos);
            let lanes = vld3_u8(ptr);
            let b0 = lanes.0;
            let b1 = lanes.1;
            let b2 = lanes.2;

            let ge_e5 = vcge_u8(b0, v_e5);
            let le_e9 = vcle_u8(b0, v_e9);
            let in_e5_e9 = vand_u8(ge_e5, le_e9);
            let is_e4 = vceq_u8(b0, v_e4);
            let ge_b8 = vcge_u8(b1, v_b8);
            let ok = vorr_u8(in_e5_e9, vand_u8(is_e4, ge_b8));

            if vminv_u8(ok) != 0xFF {
                break;
            }

            let n0 = vshlq_n_u16::<12>(vmovl_u8(vand_u8(b0, v_0f)));
            let n1 = vshlq_n_u16::<6>(vmovl_u8(vand_u8(b1, v_3f)));
            let n2 = vmovl_u8(vand_u8(b2, v_3f));
            let cp = vorrq_u16(vorrq_u16(n0, n1), n2);
            vst1q_u16(dst.add(written), cp);

            pos += 24;
            written += 8;
        }

        (pos - start, written)
    }
}

/// NEON 4-wide `float32x4_t` Viterbi forward pass.
///
/// # Safety
///
/// Caller must ensure `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and
/// every `ch` in `chars` is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    debug_assert!(!chars.is_empty() && prev_bits.len() >= chars.len());
    let init = INITIAL_PROBS;
    let trans = TRANS_PROBS;
    let trans0: [f32; 4] = [trans[1][0], trans[0][1], trans[0][2], trans[1][3]];
    let trans1: [f32; 4] = [trans[3][0], trans[2][1], trans[2][2], trans[3][3]];
    let em0 = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(0) });

    unsafe {
        let v_trans0 = vld1q_f32(trans0.as_ptr());
        let v_trans1 = vld1q_f32(trans1.as_ptr());
        let mut v = vaddq_f32(vld1q_f32(init.as_ptr()), vld1q_f32(em0.as_ptr()));
        let bit_weights: [u32; 4] = [1, 2, 4, 8];
        let v_bits = vld1q_u32(bit_weights.as_ptr());

        // v = [v0, v1, v2, v3], rev = [v1, v0, v3, v2]
        // v_y0 = [v1, v0, v0, v1] = [E, B, B, E]
        // v_y1 = [v3, v2, v2, v3] = [S, M, M, S]
        for t in 1..chars.len() {
            let ch = *chars.get_unchecked(t);
            let off = ch.wrapping_sub(HMM_HAN_MIN_U16) as usize;
            debug_assert!(off < EMIT_TABLE.0.len());
            let em = vld1q_f32(EMIT_TABLE.0.as_ptr().add(off) as *const f32);

            let rev = vrev64q_f32(v);
            let v_y0 = vcombine_f32(vget_low_f32(rev), vget_low_f32(v));
            let v_y1 = vcombine_f32(vget_high_f32(rev), vget_high_f32(v));

            let p0 = vaddq_f32(vaddq_f32(v_y0, v_trans0), em);
            let p1 = vaddq_f32(vaddq_f32(v_y1, v_trans1), em);
            let gt = vcgtq_f32(p0, p1);
            v = vbslq_f32(gt, p0, p1);

            let mask = vaddvq_u32(vandq_u32(gt, v_bits)) as u8;
            prev_bits.get_unchecked_mut(t).write(mask);
        }

        let v_end = vgetq_lane_f32::<1>(v);
        let v_single = vgetq_lane_f32::<3>(v);
        if v_end > v_single { State::End } else { State::Single }
    }
}
