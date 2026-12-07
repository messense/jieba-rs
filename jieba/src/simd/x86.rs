//! x86 / x86_64 SIMD kernels (AVX2 / SSSE3 for CJK decoding, SSE2 for 4-state Viterbi).

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::end_state;
use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS0, TRANS1};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

/// SSSE3 4-char CJK decoder (reads 16 bytes, consumes 12 bytes = 4 chars per iteration).
///
/// The 4-byte over-read beyond the 12 consumed bytes is guarded by `pos + 16 <= bytes.len()`.
///
/// # Safety
/// Requires SSSE3, valid UTF-8 prefix at char boundary `pos`, and sufficient `dst` capacity.
#[target_feature(enable = "ssse3")]
pub(crate) unsafe fn decode_cjk_main_ssse3(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    let start = pos;
    let len = bytes.len();
    let mut written = 0usize;
    // SAFETY: SSSE3 enabled via `#[target_feature]`, loop guards `pos + 16 <= len`, and `dst` has capacity.
    unsafe {
        // Unpack the 3 bytes of 4 CJK characters (bytes 0..12) into the low four 16-bit lanes.
        let shuf_b0 = _mm_setr_epi8(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b1 = _mm_setr_epi8(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf_b2 = _mm_setr_epi8(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let ve4 = _mm_set1_epi16(0xE4);
        let vea = _mm_set1_epi16(0xEA);
        let vb7 = _mm_set1_epi16(0xB7);
        let v0f = _mm_set1_epi16(0x0F);
        let v3f = _mm_set1_epi16(0x3F);

        while pos + 16 <= len {
            let raw = _mm_loadu_si128(bytes.as_ptr().add(pos) as *const __m128i);
            let s0 = _mm_shuffle_epi8(raw, shuf_b0);
            let s1 = _mm_shuffle_epi8(raw, shuf_b1);
            let s2 = _mm_shuffle_epi8(raw, shuf_b2);
            let ok = _mm_or_si128(
                _mm_and_si128(_mm_cmpgt_epi16(s0, ve4), _mm_cmpgt_epi16(vea, s0)),
                _mm_and_si128(_mm_cmpeq_epi16(s0, ve4), _mm_cmpgt_epi16(s1, vb7)),
            );
            if (_mm_movemask_epi8(ok) & 0xFF) != 0xFF {
                break;
            }
            let cp = _mm_or_si128(
                _mm_or_si128(
                    _mm_slli_epi16::<12>(_mm_and_si128(s0, v0f)),
                    _mm_slli_epi16::<6>(_mm_and_si128(s1, v3f)),
                ),
                _mm_and_si128(s2, v3f),
            );
            _mm_storel_epi64(dst.add(written) as *mut __m128i, cp);
            pos += 12;
            written += 4;
        }
    }
    (pos - start, written)
}

/// AVX2 8-char CJK decoder with SSSE3 tail.
///
/// Each AVX2 iteration performs two overlapping 16-byte loads at `pos` and `pos + 12`
/// (spanning `bytes[pos..pos + 28]`) to place chars `0..4` in the low 128-bit lane
/// and chars `4..8` in the high 128-bit lane, consuming 24 bytes (8 chars).
///
/// # Safety
/// Requires AVX2, valid UTF-8 prefix at char boundary `pos`, and sufficient `dst` capacity.
#[target_feature(enable = "avx2")]
unsafe fn decode_cjk_main_avx2(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    let start = pos;
    let len = bytes.len();
    let mut written = 0usize;
    // SAFETY: AVX2 implies SSSE3; loop guards `pos + 28 <= len`, and `dst` has capacity.
    unsafe {
        let shuf_b0 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ));
        let shuf_b1 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ));
        let shuf_b2 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ));
        let ve4 = _mm256_set1_epi16(0xE4);
        let vea = _mm256_set1_epi16(0xEA);
        let vb7 = _mm256_set1_epi16(0xB7);
        let v0f = _mm256_set1_epi16(0x0F);
        let v3f = _mm256_set1_epi16(0x3F);

        while pos + 28 <= len {
            let p = bytes.as_ptr().add(pos);
            let lo = _mm_loadu_si128(p as *const __m128i);
            let hi = _mm_loadu_si128(p.add(12) as *const __m128i);
            let raw = _mm256_set_m128i(hi, lo);
            let s0 = _mm256_shuffle_epi8(raw, shuf_b0);
            let s1 = _mm256_shuffle_epi8(raw, shuf_b1);
            let s2 = _mm256_shuffle_epi8(raw, shuf_b2);
            let ok = _mm256_or_si256(
                _mm256_and_si256(_mm256_cmpgt_epi16(s0, ve4), _mm256_cmpgt_epi16(vea, s0)),
                _mm256_and_si256(_mm256_cmpeq_epi16(s0, ve4), _mm256_cmpgt_epi16(s1, vb7)),
            );
            if (_mm256_movemask_epi8(ok) & 0x00FF_00FF) != 0x00FF_00FF {
                break;
            }
            let cp = _mm256_or_si256(
                _mm256_or_si256(
                    _mm256_slli_epi16::<12>(_mm256_and_si256(s0, v0f)),
                    _mm256_slli_epi16::<6>(_mm256_and_si256(s1, v3f)),
                ),
                _mm256_and_si256(s2, v3f),
            );
            // Pack low 64 bits of lane 0 (chars 0..4) and low 64 bits of lane 1 (chars 4..8) into 128 bits.
            let packed = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b00_00_10_00>(cp));
            _mm_storeu_si128(dst.add(written) as *mut __m128i, packed);
            pos += 24;
            written += 8;
        }

        let (b2, c2) = decode_cjk_main_ssse3(bytes, pos, dst.add(written));
        (pos - start + b2, written + c2)
    }
}

/// Runtime-dispatched x86 CJK decoder (AVX2 -> SSSE3 -> no-op).
///
/// # Safety
/// `bytes` is a valid UTF-8 prefix, `pos` is a char boundary, and `dst` holds `(bytes.len() - pos) / 3` `u16`s.
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], pos: usize, dst: *mut u16) -> (usize, usize) {
    // SAFETY: target features are checked via `is_x86_feature_detected!`; caller upholds buffer preconditions.
    unsafe {
        if std::arch::is_x86_feature_detected!("avx2") {
            decode_cjk_main_avx2(bytes, pos, dst)
        } else if std::arch::is_x86_feature_detected!("ssse3") {
            decode_cjk_main_ssse3(bytes, pos, dst)
        } else {
            (0, 0)
        }
    }
}

/// SSE2 4-wide Viterbi forward pass.
///
/// Shuffles `v = [B(0), E(1), M(2), S(3)]` into `[E, B, B, E]` (`PREV_STATE_0`)
/// and `[S, M, M, S]` (`PREV_STATE_1`).
///
/// # Safety
/// Requires SSE2, `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[target_feature(enable = "sse2")]
unsafe fn viterbi_forward_sse2(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    // SAFETY: SSE2 enabled via `#[target_feature]`; `EMIT_TABLE` is 16-byte aligned and caller guarantees ranges.
    unsafe {
        let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
        let vt0 = _mm_loadu_ps(TRANS0.as_ptr());
        let vt1 = _mm_loadu_ps(TRANS1.as_ptr());
        let mut v = _mm_add_ps(_mm_loadu_ps(INITIAL_PROBS.as_ptr()), _mm_loadu_ps(em0.as_ptr()));
        for t in 1..chars.len() {
            let off = chars.get_unchecked(t).wrapping_sub(HMM_HAN_MIN_U16) as usize;
            let em = _mm_load_ps(EMIT_TABLE.0.as_ptr().add(off) as *const f32);
            let p0 = _mm_add_ps(_mm_add_ps(_mm_shuffle_ps::<0b01_00_00_01>(v, v), vt0), em);
            let p1 = _mm_add_ps(_mm_add_ps(_mm_shuffle_ps::<0b11_10_10_11>(v, v), vt1), em);
            let gt = _mm_cmpgt_ps(p0, p1);
            v = _mm_max_ps(p0, p1);
            prev_bits.get_unchecked_mut(t).write(_mm_movemask_ps(gt) as u8);
        }
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), v);
        end_state(out[1], out[3])
    }
}

/// x86 Viterbi forward pass (SSE2 or scalar fallback).
///
/// # Safety
/// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    #[cfg(any(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: SSE2 is guaranteed on x86_64 or `+sse2`; caller upholds slice preconditions.
    unsafe {
        viterbi_forward_sse2(chars, prev_bits)
    }
    #[cfg(not(any(target_arch = "x86_64", target_feature = "sse2")))]
    // SAFETY: SSE2 is runtime-checked before calling `viterbi_forward_sse2`.
    if std::arch::is_x86_feature_detected!("sse2") {
        unsafe { viterbi_forward_sse2(chars, prev_bits) }
    } else {
        unsafe { super::scalar::viterbi_forward_u16(chars, prev_bits) }
    }
}
