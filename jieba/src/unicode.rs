//! UTF-8 and CJK character classification helpers shared across the crate.

/// Length in bytes of a UTF-8 character given its leading byte.
#[inline(always)]
pub(crate) fn utf8_char_len(b: u8) -> usize {
    match b {
        0x00..0x80 => 1,
        0x80..0xE0 => 2,
        0xE0..0xF0 => 3,
        _ => 4,
    }
}

/// Count Unicode scalar values in `s`, using SIMD `bytecount` on longer strings.
#[inline]
pub(crate) fn char_count(s: &str) -> usize {
    if s.len() >= 16 {
        bytecount::num_chars(s.as_bytes())
    } else {
        s.as_bytes().iter().filter(|&&b| (b as i8) >= -0x40).count()
    }
}

/// ASCII characters accepted inside a Han block during default segmentation.
#[inline(always)]
pub(crate) fn is_ascii_han(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'#' | b'&' | b'.' | b'_' | b'%' | b'-')
}

/// Connectors that glue adjacent ASCII alphanumeric segments together (e.g. `1.2.3`, `well-known`).
#[inline(always)]
pub(crate) fn is_skip_connector(b: u8) -> bool {
    matches!(b, b'.' | b'_' | b'-')
}

/// Whether `cp` lies in the non-BMP CJK extension / compatibility ideograph blocks
/// (`U+20000..=U+2A6DF`, `U+2A700..=U+2EBEF`, `U+2F800..=U+2FA1F`).
#[inline]
pub(crate) fn is_cjk_ext_non_bmp(cp: u32) -> bool {
    matches!(cp, 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF | 0x2F800..=0x2FA1F)
}

/// The main CJK Unified Ideographs block (`U+4E00..=U+9FFF`), tested on its own
/// before the extensions: nearly every character of ordinary text falls in it,
/// and a single range check is much cheaper than a multi-range test.
#[cfg(any(test, feature = "default-dict", feature = "tfidf", feature = "textrank"))]
#[inline(always)]
pub(crate) fn is_cjk_main(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}')
}

/// Whether `c` is any CJK ideograph recognized by Jieba (main block, Ext A,
/// Compatibility Ideographs, or non-BMP extensions).
#[cfg(any(test, feature = "default-dict"))]
#[inline]
pub(crate) fn is_cjk(c: char) -> bool {
    is_cjk_main(c) || matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}') || is_cjk_ext_non_bmp(c as u32)
}

/// Whether a 3-byte UTF-8 sequence starting with `(b0, b1)` lies in the main CJK
/// Unified Ideographs block (`U+4E00..=U+9FFF`, UTF-8 `E4 B8 80 ..= E9 BF BF`).
#[inline(always)]
pub(crate) fn is_cjk_main_utf8(b0: u8, b1: u8) -> bool {
    matches!(b0, 0xE5..=0xE9) || (b0 == 0xE4 && b1 >= 0xB8)
}

/// Whether a 3-byte UTF-8 sequence starting with `(b0, b1)` is a BMP CJK ideograph:
/// - `U+4E00..=U+9FFF` (CJK Unified Ideographs): `E4 B8..=BF` or `E5..=E9`
/// - `U+3400..=U+4DBF` (CJK Ext A): `E3 90..=BF` or `E4 80..=B6`
///   (skipping `E4 B7 xx` = `U+4DC0..=U+4DFF` Yijing Hexagram Symbols)
/// - `U+F900..=U+FAFF` (CJK Compatibility Ideographs): `EF A4..=AB`
#[inline(always)]
pub(crate) fn is_cjk_bmp_utf8(b0: u8, b1: u8) -> bool {
    is_cjk_main_utf8(b0, b1)
        || (b0 == 0xE4 && b1 <= 0xB6)
        || (b0 == 0xE3 && b1 >= 0x90)
        || (b0 == 0xEF && (0xA4..=0xAB).contains(&b1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_cjk_predicates_match_char_predicates_across_bmp() {
        let mut buf = [0u8; 4];
        for cp in 0u32..=0xFFFF {
            let Some(c) = char::from_u32(cp) else { continue };
            let s = c.encode_utf8(&mut buf);
            let b = s.as_bytes();
            let main_utf8 = b.len() == 3 && is_cjk_main_utf8(b[0], b[1]);
            let bmp_utf8 = b.len() == 3 && is_cjk_bmp_utf8(b[0], b[1]);
            assert_eq!(main_utf8, is_cjk_main(c), "main mismatch at U+{cp:04X}");
            assert_eq!(bmp_utf8, is_cjk(c), "bmp mismatch at U+{cp:04X}");
        }
    }
}
