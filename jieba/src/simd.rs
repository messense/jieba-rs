//! Architecture-specific SIMD kernels for CJK UTF-8 decoding and 4-state HMM Viterbi.

#[allow(unused_imports)]
use crate::hmm::{BuiltinHmm, EMIT_TABLE, HMM_HAN_MIN_U16, INITIAL_PROBS, State, TRANS0, TRANS1};
use std::mem::MaybeUninit;

#[inline(always)]
fn end_state(end: f32, single: f32) -> State {
    if end > single { State::End } else { State::Single }
}

pub(crate) mod scalar {
    use super::*;

    #[allow(dead_code)]
    pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = None;

    /// No-op scalar CJK chunk decoder.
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
        let (mut v, y0, y1) = (
            std::array::from_fn(|i| INITIAL_PROBS[i] + em0[i]),
            [1, 0, 0, 1],
            [3, 2, 2, 3],
        );
        for t in 1..chars.len() {
            // SAFETY: `t < chars.len() <= prev_bits.len()`.
            let em = BuiltinHmm::emit_probs_u16(unsafe { *chars.get_unchecked(t) });
            let (mut mask, mut next) = (0u8, [0.0f32; 4]);
            for s in 0..4 {
                let (p0, p1) = ((v[y0[s]] + TRANS0[s]) + em[s], (v[y1[s]] + TRANS1[s]) + em[s]);
                next[s] = if p0 > p1 { p0 } else { p1 };
                mask |= u8::from(p0 > p1) << s;
            }
            v = next;
            // SAFETY: `t < chars.len() <= prev_bits.len()`.
            unsafe { prev_bits.get_unchecked_mut(t).write(mask) };
        }
        end_state(v[1], v[3])
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64 {
    use super::*;
    use std::arch::aarch64::*;

    pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(24);

    /// Decode 8 main-block CJK chars (24 bytes) per NEON step.
    ///
    /// # Safety
    /// `bytes` is a valid UTF-8 prefix, `pos` is a char boundary, and `dst` holds `(bytes.len() - pos) / 3` `u16`s.
    #[inline(always)]
    pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
        // SAFETY: `bytes` is valid UTF-8 and `pos` is a char boundary.
        let (start, len, mut written) = (pos, bytes.len(), 0);
        // SAFETY: NEON is enabled via `#[cfg]`, loop checks `pos + 24 <= len`, and `dst` has sufficient capacity.
        unsafe {
            let (ve4, ve5, ve9, vb8) = (vdup_n_u8(0xE4), vdup_n_u8(0xE5), vdup_n_u8(0xE9), vdup_n_u8(0xB8));
            let (v0f, v3f) = (vdup_n_u8(0x0F), vdup_n_u8(0x3F));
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
    /// # Safety
    /// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and every char is in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
    #[inline(always)]
    pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        // SAFETY: NEON is enabled; caller guarantees bounds and `EMIT_TABLE` range for every char.
        unsafe {
            let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
            let (vt0, vt1, vbits) = (
                vld1q_f32(TRANS0.as_ptr()),
                vld1q_f32(TRANS1.as_ptr()),
                vld1q_u32([1u32, 2, 4, 8].as_ptr()),
            );
            let mut v = vaddq_f32(vld1q_f32(INITIAL_PROBS.as_ptr()), vld1q_f32(em0.as_ptr()));
            for t in 1..chars.len() {
                let off = chars.get_unchecked(t).wrapping_sub(HMM_HAN_MIN_U16) as usize;
                let (em, rev) = (vld1q_f32(EMIT_TABLE.0.as_ptr().add(off) as *const f32), vrev64q_f32(v));
                let p0 = vaddq_f32(vaddq_f32(vcombine_f32(vget_low_f32(rev), vget_low_f32(v)), vt0), em);
                let p1 = vaddq_f32(vaddq_f32(vcombine_f32(vget_high_f32(rev), vget_high_f32(v)), vt1), em);
                let gt = vcgtq_f32(p0, p1);
                v = vbslq_f32(gt, p0, p1);
                prev_bits
                    .get_unchecked_mut(t)
                    .write(vaddvq_u32(vandq_u32(gt, vbits)) as u8);
            }
            end_state(vgetq_lane_f32::<1>(v), vgetq_lane_f32::<3>(v))
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) mod x86 {
    use super::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

    macro_rules! x86_cjk_loop {
        (ssse3; $bytes:expr, $pos:expr, $written:expr, $dst:expr) => {
            x86_cjk_loop!(
                @body $bytes, $pos, $written, $dst; 16, 12, 4, 0xFF;
                |p| _mm_loadu_si128(p as *const __m128i);
                |d, cp| _mm_storel_epi64(d as *mut __m128i, cp);
                std::convert::identity, _mm_set1_epi16, _mm_shuffle_epi8, _mm_or_si128, _mm_and_si128,
                _mm_cmpgt_epi16, _mm_cmpeq_epi16, _mm_movemask_epi8, _mm_slli_epi16
            )
        };
        (avx2; $bytes:expr, $pos:expr, $written:expr, $dst:expr) => {
            x86_cjk_loop!(
                @body $bytes, $pos, $written, $dst; 28, 24, 8, 0x00FF_00FF;
                |p: *const u8| _mm256_set_m128i(_mm_loadu_si128(p.add(12) as *const __m128i), _mm_loadu_si128(p as *const __m128i));
                |d, cp| _mm_storeu_si128(d as *mut __m128i, _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b00_00_10_00>(cp)));
                _mm256_broadcastsi128_si256, _mm256_set1_epi16, _mm256_shuffle_epi8, _mm256_or_si256, _mm256_and_si256,
                _mm256_cmpgt_epi16, _mm256_cmpeq_epi16, _mm256_movemask_epi8, _mm256_slli_epi16
            )
        };
        (@body $bytes:expr, $pos:expr, $written:expr, $dst:expr; $min_rem:expr, $step_b:expr, $step_c:expr, $mask_ok:expr;
         $load:expr; $store:expr; $bcast:path, $set1:ident, $shuf:ident, $or:ident, $and:ident, $cmpgt:ident, $cmpeq:ident, $movemask:ident, $slli:ident) => {{
            let shuf_b0 = $bcast(_mm_setr_epi8(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1));
            let shuf_b1 = $bcast(_mm_setr_epi8(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1));
            let shuf_b2 = $bcast(_mm_setr_epi8(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1));
            let (ve4, vea, vb7, v0f, v3f) = ($set1(0xE4), $set1(0xEA), $set1(0xB7), $set1(0x0F), $set1(0x3F));
            while $pos + $min_rem <= $bytes.len() {
                let raw = ($load)($bytes.as_ptr().add($pos));
                let (s0, s1, s2) = ($shuf(raw, shuf_b0), $shuf(raw, shuf_b1), $shuf(raw, shuf_b2));
                let ok = $or($and($cmpgt(s0, ve4), $cmpgt(vea, s0)), $and($cmpeq(s0, ve4), $cmpgt(s1, vb7)));
                if ($movemask(ok) & $mask_ok) != $mask_ok {
                    break;
                }
                let cp = $or($or($slli::<12>($and(s0, v0f)), $slli::<6>($and(s1, v3f))), $and(s2, v3f));
                ($store)($dst.add($written), cp);
                $pos += $step_b;
                $written += $step_c;
            }
        }};
    }

    /// SSSE3 4-char CJK decoder.
    ///
    /// # Safety
    /// Requires SSSE3, valid UTF-8 prefix at char boundary `pos`, and sufficient `dst` capacity.
    #[target_feature(enable = "ssse3")]
    pub(crate) unsafe fn decode_cjk_main_ssse3(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
        let (start, mut written) = (pos, 0);
        // SAFETY: SSSE3 enabled via `#[target_feature]`, loop guards `pos + 16 <= len`, and `dst` has capacity.
        unsafe { x86_cjk_loop!(ssse3; bytes, pos, written, dst) };
        (pos - start, written)
    }

    /// AVX2 8-char CJK decoder with SSSE3 tail.
    ///
    /// # Safety
    /// Requires AVX2, valid UTF-8 prefix at char boundary `pos`, and sufficient `dst` capacity.
    #[target_feature(enable = "avx2")]
    unsafe fn decode_cjk_main_avx2(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
        let (start, mut written) = (pos, 0);
        // SAFETY: AVX2 implies SSSE3; loop guards `pos + 28 <= len`, and `dst` has capacity.
        unsafe {
            x86_cjk_loop!(avx2; bytes, pos, written, dst);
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
    /// # Safety
    /// Requires SSE2, `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
    #[target_feature(enable = "sse2")]
    unsafe fn viterbi_forward_sse2(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        // SAFETY: SSE2 enabled via `#[target_feature]`; `EMIT_TABLE` is 16-byte aligned and caller guarantees ranges.
        unsafe {
            let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
            let (vt0, vt1) = (_mm_loadu_ps(TRANS0.as_ptr()), _mm_loadu_ps(TRANS1.as_ptr()));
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
            if out[1] > out[3] { State::End } else { State::Single }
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
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32 {
    use super::*;
    use std::arch::wasm32::*;

    pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize> = Some(16);

    /// WASM SIMD128 4-char CJK decoder.
    ///
    /// # Safety
    /// `bytes` is a valid UTF-8 prefix, `pos` is a char boundary, and `dst` holds `(bytes.len() - pos) / 3` `u16`s.
    #[inline(always)]
    pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], mut pos: usize, dst: *mut u16) -> (usize, usize) {
        // SAFETY: `simd128` enabled via `#[cfg]`, loop guards `pos + 16 <= len`, and `dst` has capacity.
        unsafe {
            let (start, len, mut written) = (pos, bytes.len(), 0);
            let shuf_b0 = i8x16(0, -1, 3, -1, 6, -1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let shuf_b1 = i8x16(1, -1, 4, -1, 7, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let shuf_b2 = i8x16(2, -1, 5, -1, 8, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            let (ve4, vea, vb7) = (i16x8_splat(0xE4), i16x8_splat(0xEA), i16x8_splat(0xB7));
            let (v0f, v3f) = (u16x8_splat(0x0F), u16x8_splat(0x3F));
            while pos + 16 <= len {
                let raw = v128_load(bytes.as_ptr().add(pos) as *const v128);
                let (s0, s1, s2) = (
                    i8x16_swizzle(raw, shuf_b0),
                    i8x16_swizzle(raw, shuf_b1),
                    i8x16_swizzle(raw, shuf_b2),
                );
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
    /// # Safety
    /// `!chars.is_empty()`, `prev_bits.len() >= chars.len()`, and `chars` in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`.
    #[inline(always)]
    pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State {
        // SAFETY: `simd128` enabled; caller guarantees bounds and `EMIT_TABLE` range for every char.
        unsafe {
            let em0 = BuiltinHmm::emit_probs_u16(*chars.get_unchecked(0));
            let (vt0, vt1) = (
                v128_load(TRANS0.as_ptr() as *const v128),
                v128_load(TRANS1.as_ptr() as *const v128),
            );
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
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use aarch64 as active;
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    target_arch = "x86_64",
    target_arch = "x86",
    all(target_arch = "wasm32", target_feature = "simd128"),
)))]
use scalar as active;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use wasm32 as active;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
use x86 as active;

pub(crate) use active::{CJK_DECODE_MIN_BYTES, decode_cjk_main, viterbi_forward_u16};

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use super::*;
    use crate::hmm::State;

    #[test]
    fn test_simd_cjk_decode_matches_scalar() {
        let cases = [
            "我是拖拉机学院手扶拖拉机专业的。不用多久",
            "一丁丂七丄丅丆万丈三上下丌不与丏丐丑丒专且丕世丘丙业丛东丝丞丟",
            "\u{4E00}\u{4E01}\u{4FFF}\u{5000}\u{6C49}\u{8BED}\u{9FFE}\u{9FFF}，abc",
            "\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4DBF}",
            "你好世界hello",
            "abc中国",
        ];

        for text in cases {
            let expected: Vec<u16> = text
                .chars()
                .take_while(|&c| matches!(c, '\u{4E00}'..='\u{9FFF}'))
                .map(|c| c as u16)
                .collect();

            let mut out = vec![0u16; text.len()];
            let (b_adv, c_adv) = unsafe { decode_cjk_main(text.as_bytes(), 0, out.as_mut_ptr()) };
            assert_eq!(b_adv, c_adv * 3, "text={text}");
            assert!(c_adv <= expected.len(), "text={text}");
            assert_eq!(&out[..c_adv], &expected[..c_adv], "text={text}");
            assert_eq!(
                unsafe { scalar::decode_cjk_main(text.as_bytes(), 0, out.as_mut_ptr()) },
                (0, 0)
            );
        }
    }

    #[test]
    fn test_simd_viterbi_matches_scalar() {
        let cases = [
            "小明硕士毕业于中国科学院计算所",
            "我是拖拉机学院手扶拖拉机专业的",
            "龘龘龘龘龘",
            "一一一龘",
            "他来到了网易杭研大厦",
        ];

        for text in cases {
            let chars: Vec<u16> = text.chars().map(|c| c as u16).collect();
            let mut simd_bits = vec![MaybeUninit::new(0u8); chars.len()];
            let mut scalar_bits = vec![MaybeUninit::new(0u8); chars.len()];
            // SAFETY: all test strings are non-empty Han runs in `HMM_HAN_MIN_U16..=HMM_HAN_MAX_U16`
            // and `*_bits.len() == chars.len()`.
            let simd_end: State = unsafe { viterbi_forward_u16(&chars, &mut simd_bits) };
            let scalar_end: State = unsafe { scalar::viterbi_forward_u16(&chars, &mut scalar_bits) };
            assert_eq!(simd_end, scalar_end, "terminal state mismatch for {text}");
            let simd_init: Vec<u8> = simd_bits.iter().map(|b| unsafe { b.assume_init() }).collect();
            let scalar_init: Vec<u8> = scalar_bits.iter().map(|b| unsafe { b.assume_init() }).collect();
            assert_eq!(simd_init, scalar_init, "backpointer bits mismatch for {text}");
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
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
        let (b_adv, c_adv) = unsafe { x86::decode_cjk_main_ssse3(text.as_bytes(), 0, out.as_mut_ptr()) };
        assert_eq!(b_adv, c_adv * 3);
        assert_eq!(&out[..c_adv], &expected[..c_adv]);
    }
}
