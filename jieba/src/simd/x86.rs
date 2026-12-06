//! x86 / x86_64 SIMD backend (SSE2, SSSE3, and AVX2 with runtime feature dispatch).

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS_PROBS};

pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

/// Constant masks shared between the AVX2 tail and the standalone SSSE3 decoder.
#[derive(Clone, Copy)]
struct Ssse3DecodeMasks {
    shuf0: __m128i,
    shuf1: __m128i,
    shuf2: __m128i,
    v_e4: __m128i,
    v_ea: __m128i,
    v_b7: __m128i,
    v_0f: __m128i,
    v_3f: __m128i,
}

/// AVX2 fast path: decodes 8 CJK characters (24 bytes) per step, followed by
/// an SSSE3 4-character (12 bytes) tail.
#[target_feature(enable = "avx2")]
unsafe fn decode_cjk_main_avx2(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
    unsafe {
        let start = pos;
        let len = bytes.len();
        let mut written = 0usize;

        let shuf0_128 = _mm_setr_epi8(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf1_128 = _mm_setr_epi8(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let shuf2_128 = _mm_setr_epi8(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1);

        let shuf0 = _mm256_broadcastsi128_si256(shuf0_128);
        let shuf1 = _mm256_broadcastsi128_si256(shuf1_128);
        let shuf2 = _mm256_broadcastsi128_si256(shuf2_128);
        let v_e4 = _mm256_set1_epi16(0xE4);
        let v_ea = _mm256_set1_epi16(0xEA);
        let v_b7 = _mm256_set1_epi16(0xB7);
        let v_0f = _mm256_set1_epi16(0x0F);
        let v_3f = _mm256_set1_epi16(0x3F);

        while pos + 28 <= len {
            let ptr = bytes.as_ptr().add(pos);
            let lo = _mm_loadu_si128(ptr as *const __m128i);
            let hi = _mm_loadu_si128(ptr.add(12) as *const __m128i);
            let raw = _mm256_set_m128i(hi, lo);

            let s0 = _mm256_shuffle_epi8(raw, shuf0);
            let s1 = _mm256_shuffle_epi8(raw, shuf1);
            let s2 = _mm256_shuffle_epi8(raw, shuf2);

            let ge_e5 = _mm256_cmpgt_epi16(s0, v_e4);
            let le_e9 = _mm256_cmpgt_epi16(v_ea, s0);
            let in_e5_e9 = _mm256_and_si256(ge_e5, le_e9);
            let is_e4 = _mm256_cmpeq_epi16(s0, v_e4);
            let ge_b8 = _mm256_cmpgt_epi16(s1, v_b7);
            let ok = _mm256_or_si256(in_e5_e9, _mm256_and_si256(is_e4, ge_b8));

            if (_mm256_movemask_epi8(ok) & 0x00FF_00FF) != 0x00FF_00FF {
                break;
            }

            let n0 = _mm256_slli_epi16::<12>(_mm256_and_si256(s0, v_0f));
            let n1 = _mm256_slli_epi16::<6>(_mm256_and_si256(s1, v_3f));
            let n2 = _mm256_and_si256(s2, v_3f);
            let cp = _mm256_or_si256(_mm256_or_si256(n0, n1), n2);
            let packed = _mm256_permute4x64_epi64::<0b00_00_10_00>(cp);
            _mm_storeu_si128(dst.add(written) as *mut __m128i, _mm256_castsi256_si128(packed));

            pos += 24;
            written += 8;
        }

        // Inline 16-byte SSSE3/AVX tail reusing the same SIMD constants.
        let masks = Ssse3DecodeMasks {
            shuf0: shuf0_128,
            shuf1: shuf1_128,
            shuf2: shuf2_128,
            v_e4: _mm256_castsi256_si128(v_e4),
            v_ea: _mm256_castsi256_si128(v_ea),
            v_b7: _mm256_castsi256_si128(v_b7),
            v_0f: _mm256_castsi256_si128(v_0f),
            v_3f: _mm256_castsi256_si128(v_3f),
        };
        let (b2, c2) = decode_cjk_tail_ssse3(bytes, pos, dst.add(written), masks);
        (pos - start + b2, written + c2)
    }
}

/// Shared 16-byte SSSE3 loop decoding 4 CJK characters (12 bytes) per step.
/// Inlined into both `decode_cjk_main_avx2` (reusing its registers) and `decode_cjk_main_ssse3`.
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn decode_cjk_tail_ssse3(bytes: &[u8], mut pos: usize, dst: *mut u16, m: Ssse3DecodeMasks) -> (usize, usize) {
    unsafe {
        let start = pos;
        let len = bytes.len();
        let mut written = 0usize;

        while pos + 16 <= len {
            let raw = _mm_loadu_si128(bytes.as_ptr().add(pos) as *const __m128i);
            let s0 = _mm_shuffle_epi8(raw, m.shuf0);
            let s1 = _mm_shuffle_epi8(raw, m.shuf1);
            let s2 = _mm_shuffle_epi8(raw, m.shuf2);

            let ge_e5 = _mm_cmpgt_epi16(s0, m.v_e4);
            let le_e9 = _mm_cmpgt_epi16(m.v_ea, s0);
            let in_e5_e9 = _mm_and_si128(ge_e5, le_e9);
            let is_e4 = _mm_cmpeq_epi16(s0, m.v_e4);
            let ge_b8 = _mm_cmpgt_epi16(s1, m.v_b7);
            let ok = _mm_or_si128(in_e5_e9, _mm_and_si128(is_e4, ge_b8));

            if (_mm_movemask_epi8(ok) & 0xFF) != 0xFF {
                break;
            }

            let n0 = _mm_slli_epi16::<12>(_mm_and_si128(s0, m.v_0f));
            let n1 = _mm_slli_epi16::<6>(_mm_and_si128(s1, m.v_3f));
            let n2 = _mm_and_si128(s2, m.v_3f);
            let cp = _mm_or_si128(_mm_or_si128(n0, n1), n2);
            _mm_storel_epi64(dst.add(written) as *mut __m128i, cp);

            pos += 12;
            written += 4;
        }

        (pos - start, written)
    }
}

/// SSSE3 fast path: decodes 4 CJK characters (12 bytes) per step.
#[target_feature(enable = "ssse3")]
unsafe fn decode_cjk_main_ssse3(bytes: &[u8], pos: usize, dst: *mut u16) -> (usize, usize) {
    unsafe {
        let masks = Ssse3DecodeMasks {
            shuf0: _mm_setr_epi8(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1),
            shuf1: _mm_setr_epi8(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1),
            shuf2: _mm_setr_epi8(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1),
            v_e4: _mm_set1_epi16(0xE4),
            v_ea: _mm_set1_epi16(0xEA),
            v_b7: _mm_set1_epi16(0xB7),
            v_0f: _mm_set1_epi16(0x0F),
            v_3f: _mm_set1_epi16(0x3F),
        };
        decode_cjk_tail_ssse3(bytes, pos, dst, masks)
    }
}

/// Runtime-dispatched x86 CJK UTF-8 decoder (AVX2 -> SSSE3 -> no-op).
///
/// # Safety
/// - `bytes` must be a prefix of valid UTF-8 and `pos` must be on a UTF-8 char boundary.
/// - `dst` must have capacity for at least `(bytes.len() - pos) / 3` `u16`s.
#[inline(always)]
pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], pos: usize, dst: *mut u16) -> (usize, usize) {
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

/// SSE2 4-wide `__m128` Viterbi forward pass.
///
/// # Safety
///
/// Requires SSE2, `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and
/// every `ch` in `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[target_feature(enable = "sse2")]
unsafe fn viterbi_forward_sse2(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    debug_assert!(!chars.is_empty() && prev_bits.len() >= chars.len());
    let init = INITIAL_PROBS;
    let trans = TRANS_PROBS;
    let trans0: [f32; 4] = [trans[1][0], trans[0][1], trans[0][2], trans[1][3]];
    let trans1: [f32; 4] = [trans[3][0], trans[2][1], trans[2][2], trans[3][3]];
    let em0 = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(0) });

    unsafe {
        let v_trans0 = _mm_loadu_ps(trans0.as_ptr());
        let v_trans1 = _mm_loadu_ps(trans1.as_ptr());
        let mut v = _mm_add_ps(_mm_loadu_ps(init.as_ptr()), _mm_loadu_ps(em0.as_ptr()));

        // v = [v0, v1, v2, v3]
        // shuffle 0b01_00_00_01 = [v1, v0, v0, v1] = [E, B, B, E]
        // shuffle 0b11_10_10_11 = [v3, v2, v2, v3] = [S, M, M, S]
        for t in 1..chars.len() {
            let ch = *chars.get_unchecked(t);
            let off = ch.wrapping_sub(HMM_HAN_MIN_U16) as usize;
            debug_assert!(off < EMIT_TABLE.0.len());
            let em = _mm_load_ps(EMIT_TABLE.0.as_ptr().add(off) as *const f32);

            let v_y0 = _mm_shuffle_ps::<0b01_00_00_01>(v, v);
            let v_y1 = _mm_shuffle_ps::<0b11_10_10_11>(v, v);

            let p0 = _mm_add_ps(_mm_add_ps(v_y0, v_trans0), em);
            let p1 = _mm_add_ps(_mm_add_ps(v_y1, v_trans1), em);
            let gt = _mm_cmpgt_ps(p0, p1);
            // No NaNs occur; on equal values p0 == p1 so `_mm_max_ps` is exact.
            v = _mm_max_ps(p0, p1);
            let mask = _mm_movemask_ps(gt) as u8;
            prev_bits.get_unchecked_mut(t).write(mask);
        }

        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), v);
        if out[1] > out[3] { State::End } else { State::Single }
    }
}

/// # Safety
///
/// Caller must ensure `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and
/// every `ch` in `chars` is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
#[inline(always)]
pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
    #[cfg(any(target_arch = "x86_64", target_feature = "sse2"))]
    {
        // SAFETY: SSE2 is guaranteed on x86_64 or when compiled with `+sse2`,
        // and the caller upholds the `chars`/`prev_bits` preconditions.
        unsafe { viterbi_forward_sse2(chars, prev_bits) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_feature = "sse2")))]
    {
        if std::arch::is_x86_feature_detected!("sse2") {
            unsafe { viterbi_forward_sse2(chars, prev_bits) }
        } else {
            unsafe { super::scalar::viterbi_forward_u16(chars, prev_bits) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssse3_cjk_decode_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("ssse3") {
            return;
        }
        let text = "\u{4E00}\u{4E01}\u{4FFF}\u{5000}\u{6C49}\u{8BED}\u{9FFE}\u{9FFF}，abc";
        let expected: Vec<u16> = text
            .chars()
            .take_while(|&c| matches!(c, '\u{4E00}'..='\u{9FFF}'))
            .map(|c| c as u16)
            .collect();
        let mut out = vec![0u16; text.len()];
        let (b_adv, c_adv) = unsafe { decode_cjk_main_ssse3(text.as_bytes(), 0, out.as_mut_ptr()) };
        assert_eq!(b_adv, c_adv * 3);
        assert_eq!(&out[..c_adv], &expected[..c_adv]);
    }
}
