//! AArch64 NEON kernels for CJK UTF-8 decoding and 4-state HMM Viterbi.

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use super::end_state;
use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS0, TRANS1};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(24);

/// Decode 8 main-block CJK chars (24 bytes) per NEON step via `vld3_u8` deinterleave.
///
/// Main-block CJK (`U+4E00..=U+9FFF`) corresponds to 3-byte UTF-8 with
/// `b0 in 0xE5..=0xE9` or `(b0 == 0xE4 && b1 >= 0xB8)`.
///
/// # Safety
/// `bytes` is a valid UTF-8 prefix, `pos` is a char boundary, and `dst` holds `(bytes.len() - pos) / 3` `u16`s.
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    let start = pos;
    let len = bytes.len();
    let mut written = 0usize;
    // SAFETY: NEON is enabled via `#[cfg]`, loop checks `pos + 24 <= len`, and `dst` has sufficient capacity.
    unsafe {
        let ve4 = vdup_n_u8(0xE4);
        let ve5 = vdup_n_u8(0xE5);
        let ve9 = vdup_n_u8(0xE9);
        let vb8 = vdup_n_u8(0xB8);
        let v0f = vdup_n_u8(0x0F);
        let v3f = vdup_n_u8(0x3F);

        while pos + 24 <= len {
            let uint8x8x3_t(b0, b1, b2) = vld3_u8(bytes.as_ptr().add(pos));
            let ok = vorr_u8(
                vand_u8(vcge_u8(b0, ve5), vcle_u8(b0, ve9)),
                vand_u8(vceq_u8(b0, ve4), vcge_u8(b1, vb8)),
            );
            if vminv_u8(ok) != 0xFF {
                break;
            }
            let cp = vorrq_u16(
                vorrq_u16(
                    vshlq_n_u16::<12>(vmovl_u8(vand_u8(b0, v0f))),
                    vshlq_n_u16::<6>(vmovl_u8(vand_u8(b1, v3f))),
                ),
                vmovl_u8(vand_u8(b2, v3f)),
            );
            vst1q_u16(dst.add(written), cp);
            pos += 24;
            written += 8;
        }
        (pos - start, written)
    }
}

/// NEON 4-wide Viterbi forward pass.
///
/// `v = [B, E, M, S]`; `vrev64q_f32(v) = [E, B, S, M]`, so combining low halves
/// gives `[E, B, B, E]` (`PREV_STATE_0`) and high halves gives `[S, M, M, S]` (`PREV_STATE_1`).
///
/// # Safety
/// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and every char is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    // SAFETY: NEON is enabled; caller guarantees bounds and `EMIT_TABLE` range for every char.
    unsafe {
        let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
        let vt0 = vld1q_f32(TRANS0.as_ptr());
        let vt1 = vld1q_f32(TRANS1.as_ptr());
        let vbits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let mut v = vaddq_f32(vld1q_f32(INITIAL_PROBS.as_ptr()), vld1q_f32(em0.as_ptr()));

        for t in 1..chars.len() {
            let off = chars.get_unchecked(t).wrapping_sub(HMM_HAN_MIN_U16) as usize;
            let em = vld1q_f32(EMIT_TABLE.0.as_ptr().add(off) as *const f32);
            let rev = vrev64q_f32(v);
            let prev0 = vcombine_f32(vget_low_f32(rev), vget_low_f32(v));
            let prev1 = vcombine_f32(vget_high_f32(rev), vget_high_f32(v));
            let p0 = vaddq_f32(vaddq_f32(prev0, vt0), em);
            let p1 = vaddq_f32(vaddq_f32(prev1, vt1), em);
            let gt = vcgtq_f32(p0, p1);
            v = vbslq_f32(gt, p0, p1);
            prev_bits
                .get_unchecked_mut(t)
                .write(vaddvq_u32(vandq_u32(gt, vbits)) as u8);
        }
        end_state(vgetq_lane_f32::<1>(v), vgetq_lane_f32::<3>(v))
    }
}
