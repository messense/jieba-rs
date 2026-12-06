//! WebAssembly SIMD128 backend (`-C target-feature=+simd128`).

use std::arch::wasm32::*;
use std::mem::MaybeUninit;

use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS_PROBS};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

/// Decodes 4 main-block 3-byte CJK characters (12 bytes) per step using `i8x16_swizzle`.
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

        let shuf0 = i8x16(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf1 = i8x16(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf2 = i8x16(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let v_e4 = i16x8_splat(0xE4);
        let v_ea = i16x8_splat(0xEA);
        let v_b7 = i16x8_splat(0xB7);
        let v_0f = u16x8_splat(0x0F);
        let v_3f = u16x8_splat(0x3F);

        while pos + 16 <= len {
            let raw = v128_load(bytes.as_ptr().add(pos) as *const v128);
            let s0 = i8x16_swizzle(raw, shuf0);
            let s1 = i8x16_swizzle(raw, shuf1);
            let s2 = i8x16_swizzle(raw, shuf2);

            let ge_e5 = i16x8_gt(s0, v_e4);
            let le_e9 = i16x8_gt(v_ea, s0);
            let in_e5_e9 = v128_and(ge_e5, le_e9);
            let is_e4 = i16x8_eq(s0, v_e4);
            let ge_b8 = i16x8_gt(s1, v_b7);
            let ok = v128_or(in_e5_e9, v128_and(is_e4, ge_b8));

            if (i8x16_bitmask(ok) & 0xFF) != 0xFF {
                break;
            }

            let n0 = u16x8_shl(v128_and(s0, v_0f), 12);
            let n1 = u16x8_shl(v128_and(s1, v_3f), 6);
            let n2 = v128_and(s2, v_3f);
            let cp = v128_or(v128_or(n0, n1), n2);
            v128_store64_lane::<0>(cp, dst.add(written) as *mut u64);

            pos += 12;
            written += 4;
        }

        (pos - start, written)
    }
}

/// WASM SIMD128 4-wide `f32x4` Viterbi forward pass.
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
        let v_trans0 = v128_load(trans0.as_ptr() as *const v128);
        let v_trans1 = v128_load(trans1.as_ptr() as *const v128);
        let mut v = f32x4_add(
            v128_load(init.as_ptr() as *const v128),
            v128_load(em0.as_ptr() as *const v128),
        );

        for t in 1..chars.len() {
            let ch = *chars.get_unchecked(t);
            let off = ch.wrapping_sub(HMM_HAN_MIN_U16) as usize;
            debug_assert!(off < EMIT_TABLE.0.len());
            let em = v128_load(EMIT_TABLE.0.as_ptr().add(off) as *const v128);

            let v_y0 = i32x4_shuffle::<1, 0, 0, 1>(v, v);
            let v_y1 = i32x4_shuffle::<3, 2, 2, 3>(v, v);

            let p0 = f32x4_add(f32x4_add(v_y0, v_trans0), em);
            let p1 = f32x4_add(f32x4_add(v_y1, v_trans1), em);
            let gt = f32x4_gt(p0, p1);
            v = v128_bitselect(p0, p1, gt);
            let mask = i32x4_bitmask(gt);
            prev_bits.get_unchecked_mut(t).write(mask);
        }

        if f32x4_extract_lane::<1>(v) > f32x4_extract_lane::<3>(v) {
            State::End
        } else {
            State::Single
        }
    }
}
