//! Architecture-specific SIMD kernels with a uniform backend contract.
//!
//! # Adding a new SIMD architecture
//!
//! 1. Create `src/simd/<arch>.rs` implementing:
//!    - `pub(crate) const CJK_DECODE_MIN_BYTES: Option<usize>` — minimum remaining
//!      input bytes required to invoke `decode_cjk_main` (`None` if unsupported).
//!    - `pub(crate) unsafe fn decode_cjk_main(bytes: &[u8], pos: usize, dst: *mut u16) -> (usize, usize)` —
//!      decodes runs of 3-byte main-block CJK (`U+4E00..=U+9FFF`, UTF-8 `E4 B8 80..=E9 BF BF`)
//!      from `bytes[pos..]` into `dst`, returning `(bytes_consumed, chars_written)`.
//!      `bytes` must be a prefix of valid UTF-8 with `pos` on a UTF-8 char boundary.
//!    - `pub(crate) unsafe fn viterbi_forward_u16(chars: &[u16], prev_bits: &mut [MaybeUninit<u8>]) -> State` —
//!      4-state HMM Viterbi forward pass writing 4-bit predecessor masks into
//!      `prev_bits[1..chars.len()]` (bit `s` set iff `PREV_STATE_0[s]` strictly beats `PREV_STATE_1[s]`)
//!      and returning the best terminal state (`End` vs `Single`).
//! 2. Wire the module in the `#[cfg]` dispatch block below.
//!
//! Callers ([`crate::splitter`], [`crate::hmm`]) stay architecture-agnostic.

use crate::hmm::State;

pub(crate) mod scalar;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm32;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) mod x86;

/// Choose the terminal Viterbi state (`End` vs `Single`), breaking ties toward `Single`.
#[inline(always)]
pub(super) fn end_state(end: f32, single: f32) -> State {
    if end > single { State::End } else { State::Single }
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
