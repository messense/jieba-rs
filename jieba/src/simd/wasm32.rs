//! WebAssembly SIMD128 kernels for CJK UTF-8 decoding and 4-state HMM Viterbi.

use std::arch::wasm32::*;
use std::mem::MaybeUninit;

use super::end_state;
use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS0, TRANS1};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

/// WASM SIMD128 4-char CJK decoder (reads 16 bytes, consumes 12 bytes = 4 chars per step).
///
/// # Safety
/// `bytes` is a valid UTF-8 prefix, `pos` is a char boundary, and `dst` holds `(bytes.len() - pos) / 3` `u16`s.
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    // SAFETY: `simd128` enabled via `#[cfg]`, loop guards `pos + 16 <= len`, and `dst` has capacity.
    unsafe {
        let start = pos;
        let len = bytes.len();
        let mut written = 0usize;
        let shuf_b0 = i8x16(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b1 = i8x16(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b2 = i8x16(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let ve4 = i16x8_splat(0xE4);
        let vea = i16x8_splat(0xEA);
        let vb7 = i16x8_splat(0xB7);
        let v0f = u16x8_splat(0x0F);
        let v3f = u16x8_splat(0x3F);

        while pos + 16 <= len {
            let raw = v128_load(bytes.as_ptr().add(pos) as *const v128);
            let s0 = i8x16_swizzle(raw, shuf_b0);
            let s1 = i8x16_swizzle(raw, shuf_b1);
            let s2 = i8x16_swizzle(raw, shuf_b2);
            let ok = v128_or(
                v128_and(i16x8_gt(s0, ve4), i16x8_gt(vea, s0)),
                v128_and(i16x8_eq(s0, ve4), i16x8_gt(s1, vb7)),
            );
            if (i8x16_bitmask(ok) & 0xFF) != 0xFF {
                break;
            }
            let cp = v128_or(
                v128_or(u16x8_shl(v128_and(s0, v0f), 12), u16x8_shl(v128_and(s1, v3f), 6)),
                v128_and(s2, v3f),
            );
            v128_store64_lane::<0>(cp, dst.add(written) as *mut u64);
            pos += 12;
            written += 4;
        }
        (pos - start, written)
    }
}

/// WASM SIMD128 4-wide Viterbi forward pass.
///
/// Shuffles `v = [B(0), E(1), M(2), S(3)]` into `[E, B, B, E]` (`PREV_STATE_0`)
/// and `[S, M, M, S]` (`PREV_STATE_1`).
///
/// # Safety
/// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    // SAFETY: `simd128` enabled; caller guarantees bounds and `EMIT_TABLE` range for every char.
    unsafe {
        let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
        let vt0 = v128_load(TRANS0.as_ptr() as *const v128);
        let vt1 = v128_load(TRANS1.as_ptr() as *const v128);
        let mut v = f32x4_add(
            v128_load(INITIAL_PROBS.as_ptr() as *const v128),
            v128_load(em0.as_ptr() as *const v128),
        );
        for t in 1..chars.len() {
            let off = chars.get_unchecked(t).wrapping_sub(HMM_HAN_MIN_U16) as usize;
            let em = v128_load(EMIT_TABLE.0.as_ptr().add(off) as *const v128);
            let p0 = f32x4_add(f32x4_add(i32x4_shuffle::<1, 0, 0, 1>(v, v), vt0), em);
            let p1 = f32x4_add(f32x4_add(i32x4_shuffle::<3, 2, 2, 3>(v, v), vt1), em);
            let gt = f32x4_gt(p0, p1);
            v = v128_bitselect(p0, p1, gt);
            prev_bits.get_unchecked_mut(t).write(i32x4_bitmask(gt));
        }
        end_state(f32x4_extract_lane::<1>(v), f32x4_extract_lane::<3>(v))
    }
}
