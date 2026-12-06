//! Fast byte-level (and SIMD-accelerated) UTF-8 block splitter and CJK decoder.
//!
//! Splits input text into alternating matched and unmatched blocks according to
//! `is_han_default` or `is_han_cut_all`, decoding matched blocks straight into
//! compact `u16` buffers with zero per-char capacity checks and delegating
//! main-block CJK (`U+4E00..=U+9FFF`) decoding to [`crate::simd`].

use crate::simd;

/// Lookup table for ASCII bytes accepted by `is_han_default`:
/// `[a-zA-Z0-9+#&._%\-]`
static ASCII_HAN_DEFAULT: [bool; 128] = {
    let mut t = [false; 128];
    let mut b = 0u8;
    while b < 128 {
        t[b as usize] = b.is_ascii_alphanumeric() || matches!(b, b'+' | b'#' | b'&' | b'.' | b'_' | b'%' | b'-');
        b += 1;
    }
    t
};

/// How a matched block's characters are stored in `BlockBuf`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockKind {
    /// Every character is a 3-byte BMP char (all CJK, no ASCII).
    /// Byte offset of character `i` within the block is `i * 3`.
    Pure3Byte,
    /// All characters are BMP (`chars_u16`), with byte offsets in `offsets`.
    Bmp { has_ascii: bool },
    /// At least one character is outside the BMP; characters and offsets are in `chars_full`.
    NonBmp,
}

/// Reusable per-thread buffers for decoded characters of the current block.
///
/// Fields are private so only `FastSplitter` writes to `chars_u16`, maintaining
/// the invariant that every stored `u16` is a valid non-surrogate BMP scalar value.
#[derive(Default)]
pub(crate) struct BlockBuf {
    chars_u16: Vec<u16>,
    offsets: Vec<u32>,
    chars_full: Vec<(u32, char)>,
}

impl BlockBuf {
    #[inline(always)]
    pub(crate) fn chars_u16(&self) -> &[u16] {
        &self.chars_u16
    }

    #[inline(always)]
    pub(crate) fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    #[inline(always)]
    pub(crate) fn chars_full(&self) -> &[(u32, char)] {
        &self.chars_full
    }

    pub(crate) fn release_if_huge(&mut self) {
        crate::release_if_huge(&mut self.chars_u16, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.offsets, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.chars_full, crate::SCRATCH_BUDGET);
    }

    /// Populate `chars_full` from `chars_u16` (and `offsets` if `Bmp`), used
    /// when a BMP block needs to be passed to a path that expects `[(u32, char)]`.
    pub(crate) fn ensure_chars_full(&mut self, kind: BlockKind) {
        if kind == BlockKind::NonBmp {
            return;
        }
        self.chars_full.clear();
        self.chars_full.reserve(self.chars_u16.len());
        match kind {
            BlockKind::Pure3Byte => {
                assert!(
                    self.chars_u16.len().saturating_mul(3) <= u32::MAX as usize,
                    "matched block exceeds 4 GiB"
                );
                for (i, &cp) in self.chars_u16.iter().enumerate() {
                    // SAFETY: `chars_u16` is private and only populated by `FastSplitter` with valid BMP chars.
                    let c = unsafe { char::from_u32_unchecked(cp as u32) };
                    self.chars_full.push(((i * 3) as u32, c));
                }
            }
            BlockKind::Bmp { .. } => {
                for (&o, &cp) in self.offsets.iter().zip(&self.chars_u16) {
                    // SAFETY: `chars_u16` is private and only populated by `FastSplitter` with valid BMP chars.
                    let c = unsafe { char::from_u32_unchecked(cp as u32) };
                    self.chars_full.push((o, c));
                }
            }
            BlockKind::NonBmp => unreachable!(),
        }
    }
}

/// Decode one UTF-8 character starting at `bytes[pos]`, returning `(char, byte_len)`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `pos < bytes.len()` must be on a char boundary.
#[inline(always)]
unsafe fn decode_utf8_at(bytes: &[u8], pos: usize) -> (char, usize) {
    unsafe {
        let b0 = *bytes.get_unchecked(pos);
        if b0 < 0x80 {
            return (b0 as char, 1);
        }
        if b0 < 0xE0 {
            let b1 = *bytes.get_unchecked(pos + 1);
            let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            return (char::from_u32_unchecked(cp), 2);
        }
        if b0 < 0xF0 {
            let b1 = *bytes.get_unchecked(pos + 1);
            let b2 = *bytes.get_unchecked(pos + 2);
            let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            return (char::from_u32_unchecked(cp), 3);
        }
        let b1 = *bytes.get_unchecked(pos + 1);
        let b2 = *bytes.get_unchecked(pos + 2);
        let b3 = *bytes.get_unchecked(pos + 3);
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((b1 & 0x3F) as u32) << 12)
            | (((b2 & 0x3F) as u32) << 6)
            | ((b3 & 0x3F) as u32);
        (char::from_u32_unchecked(cp), 4)
    }
}

/// Fast byte-level check for `is_han_default` (when `INCLUDE_ASCII = true`)
/// or `is_han_cut_all` (when `INCLUDE_ASCII = false`) starting at `bytes[pos]`.
/// Returns `(matched, char, byte_len)`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `pos < bytes.len()` must be on a char boundary.
#[inline(always)]
unsafe fn classify_at<const INCLUDE_ASCII: bool>(bytes: &[u8], pos: usize) -> (bool, char, usize) {
    unsafe {
        let b0 = *bytes.get_unchecked(pos);
        if b0 < 0x80 {
            let m = INCLUDE_ASCII && *ASCII_HAN_DEFAULT.get_unchecked(b0 as usize);
            return (m, b0 as char, 1);
        }
        if (0xE5..=0xE9).contains(&b0) {
            let b1 = *bytes.get_unchecked(pos + 1);
            let b2 = *bytes.get_unchecked(pos + 2);
            let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            return (true, char::from_u32_unchecked(cp), 3);
        }
        if b0 == 0xE4 {
            let b1 = *bytes.get_unchecked(pos + 1);
            let b2 = *bytes.get_unchecked(pos + 2);
            let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
            let m = b1 >= 0xB8 || b1 <= 0xB6;
            return (m, char::from_u32_unchecked(cp), 3);
        }
        let (c, len) = decode_utf8_at(bytes, pos);
        let m = if len == 3 || len == 4 {
            crate::is_cjk_extension(c)
        } else {
            false
        };
        (m, c, len)
    }
}

/// Fast byte-level classification without decoding `char` unless needed, for
/// skipping unmatched regions quickly.
/// Returns `(matched, byte_len)`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `pos < bytes.len()` must be on a char boundary.
#[inline(always)]
unsafe fn is_matched_at<const INCLUDE_ASCII: bool>(bytes: &[u8], pos: usize) -> (bool, usize) {
    unsafe {
        let b0 = *bytes.get_unchecked(pos);
        if b0 < 0x80 {
            return (INCLUDE_ASCII && *ASCII_HAN_DEFAULT.get_unchecked(b0 as usize), 1);
        }
        if b0 < 0xE0 {
            return (false, 2);
        }
        if (0xE5..=0xE9).contains(&b0) {
            return (true, 3);
        }
        if b0 == 0xE4 {
            let b1 = *bytes.get_unchecked(pos + 1);
            return (b1 >= 0xB8 || b1 <= 0xB6, 3);
        }
        if b0 < 0xF0 {
            if b0 == 0xE3 {
                let b1 = *bytes.get_unchecked(pos + 1);
                return (b1 >= 0x90, 3);
            }
            if b0 == 0xEF {
                let b1 = *bytes.get_unchecked(pos + 1);
                return ((0xA4..=0xAB).contains(&b1), 3);
            }
            return (false, 3);
        }
        if b0 == 0xF0 {
            let (c, _) = decode_utf8_at(bytes, pos);
            return (crate::is_cjk_extension(c), 4);
        }
        (false, 4)
    }
}

/// Fast splitter over `text` for either `is_han_default` (`INCLUDE_ASCII = true`)
/// or `is_han_cut_all` (`INCLUDE_ASCII = false`).
pub(crate) struct FastSplitter<'t, const INCLUDE_ASCII: bool> {
    text: &'t str,
    pos: usize,
}

pub(crate) enum FastBlock<'t> {
    Matched(&'t str, BlockKind),
    Unmatched(&'t str),
}

/// Scan from `pos` to the end of an unmatched run (returning the new byte offset).
#[inline(always)]
unsafe fn scan_unmatched<const INCLUDE_ASCII: bool>(bytes: &[u8], mut end: usize) -> usize {
    let len = bytes.len();
    while end < len {
        let (m, clen) = unsafe { is_matched_at::<INCLUDE_ASCII>(bytes, end) };
        if m {
            break;
        }
        end += clen;
    }
    end
}

/// Scalar decoder for 3-byte main-block CJK (`U+4E00..=U+9FFF`) into `dst`,
/// stopping at `max_end` or at the first non-main-block byte.
/// Returns `(new_pos, chars_written, stopped_on_non_main)`.
#[inline(always)]
unsafe fn decode_cjk_main_scalar(bytes: &[u8], mut pos: usize, max_end: usize, dst: *mut u16) -> (usize, usize, bool) {
    let mut written = 0usize;
    while pos + 3 <= max_end {
        let b0 = unsafe { *bytes.get_unchecked(pos) };
        let b1 = unsafe { *bytes.get_unchecked(pos + 1) };
        if (0xE5..=0xE9).contains(&b0) || (b0 == 0xE4 && b1 >= 0xB8) {
            let b2 = unsafe { *bytes.get_unchecked(pos + 2) };
            let cp = (((b0 & 0x0F) as u16) << 12) | (((b1 & 0x3F) as u16) << 6) | ((b2 & 0x3F) as u16);
            unsafe { *dst.add(written) = cp };
            written += 1;
            pos += 3;
            continue;
        }
        return (pos, written, true);
    }
    (pos, written, false)
}

impl<'t, const INCLUDE_ASCII: bool> FastSplitter<'t, INCLUDE_ASCII> {
    #[inline(always)]
    pub(crate) fn new(text: &'t str) -> Self {
        Self { text, pos: 0 }
    }

    #[inline(always)]
    pub(crate) fn pos_bytes(&self) -> usize {
        self.pos
    }

    /// Return the next matched or unmatched block. For a matched block, its
    /// decoded characters are written into `buf`. For an unmatched block, `buf`
    /// is not touched.
    #[inline(always)]
    pub(crate) fn next_block(&mut self, buf: &mut BlockBuf) -> Option<FastBlock<'t>> {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        if self.pos >= len {
            return None;
        }
        let start = self.pos;

        let (first_matched, first_len) = unsafe { is_matched_at::<INCLUDE_ASCII>(bytes, start) };
        if !first_matched {
            let end = unsafe { scan_unmatched::<INCLUDE_ASCII>(bytes, start + first_len) };
            self.pos = end;
            return Some(FastBlock::Unmatched(&self.text[start..end]));
        }

        // Matched block: reserve in bounded chunks so huge inputs don't over-allocate.
        let rem = len - start;
        buf.chars_u16.clear();
        let init_cap = (rem / 3 + 16).min(4096);
        buf.chars_u16.reserve(init_cap);

        let mut pos = start;
        let mut written = 0usize;

        // Fast path: pure 3-byte CJK main block (U+4E00..=U+9FFF) using the active SIMD backend.
        // On scalar targets `CJK_DECODE_MIN_BYTES` is `None`, so this block compiles away.
        if let Some(min_bytes) = simd::CJK_DECODE_MIN_BYTES
            && len - pos >= min_bytes
        {
            loop {
                let cap = buf.chars_u16.capacity();
                let avail_chars = cap - written;
                if avail_chars < 16 {
                    unsafe { buf.chars_u16.set_len(written) };
                    buf.chars_u16.reserve(cap.max(256));
                    continue;
                }
                let max_bytes = pos.saturating_add(avail_chars.saturating_mul(3)).min(len);
                let dst = unsafe { buf.chars_u16.as_mut_ptr().add(written) };
                let (b_adv, c_adv) = unsafe { simd::decode_cjk_main(&bytes[..max_bytes], pos, dst) };
                pos += b_adv;
                written += c_adv;
                if len - pos < min_bytes || b_adv == 0 || max_bytes - pos >= min_bytes {
                    break;
                }
            }
        }

        // Scalar tail for 3-byte CJK main characters with hoisted capacity bound.
        loop {
            let cap = buf.chars_u16.capacity();
            let avail = cap - written;
            if avail == 0 {
                unsafe { buf.chars_u16.set_len(written) };
                buf.chars_u16.reserve(cap.max(64));
                continue;
            }
            let max_end = pos.saturating_add(avail.saturating_mul(3)).min(len);
            let dst = unsafe { buf.chars_u16.as_mut_ptr().add(written) };
            let (new_pos, c_adv, stopped) = unsafe { decode_cjk_main_scalar(bytes, pos, max_end, dst) };
            pos = new_pos;
            written += c_adv;
            if stopped || pos + 3 > len {
                break;
            }
        }

        if pos >= len {
            unsafe { buf.chars_u16.set_len(written) };
            self.pos = pos;
            return Some(FastBlock::Matched(&self.text[start..pos], BlockKind::Pure3Byte));
        }

        let (m, ch, clen) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
        if !m {
            unsafe { buf.chars_u16.set_len(written) };
            self.pos = pos;
            return Some(FastBlock::Matched(&self.text[start..pos], BlockKind::Pure3Byte));
        }

        unsafe { buf.chars_u16.set_len(written) };
        let kind = self.finish_mixed_matched_block(buf, start, pos, ch, clen);
        Some(FastBlock::Matched(&self.text[start..self.pos], kind))
    }

    /// Continue scanning a matched block that hit a non-CJK-main matched character
    /// (ASCII alphanumeric/connector or CJK extension).
    #[cold]
    fn finish_mixed_matched_block(
        &mut self,
        buf: &mut BlockBuf,
        start: usize,
        mut pos: usize,
        first_ch: char,
        first_len: usize,
    ) -> BlockKind {
        let bytes = self.text.as_bytes();
        let len = bytes.len();

        if (first_ch as u32) >= 0x1_0000 {
            assert!(pos - start <= u32::MAX as usize, "matched block exceeds 4 GiB");
            buf.chars_full.clear();
            buf.chars_full.reserve(buf.chars_u16.len() + (len - pos).min(4096));
            for (i, &cp) in buf.chars_u16.iter().enumerate() {
                let c = unsafe { char::from_u32_unchecked(cp as u32) };
                buf.chars_full.push(((i * 3) as u32, c));
            }
            buf.chars_full.push(((pos - start) as u32, first_ch));
            pos += first_len;
            while pos < len {
                let (m, c, cl) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
                if !m {
                    break;
                }
                assert!(pos - start <= u32::MAX as usize, "matched block exceeds 4 GiB");
                buf.chars_full.push(((pos - start) as u32, c));
                pos += cl;
            }
            self.pos = pos;
            return BlockKind::NonBmp;
        }

        assert!(pos - start <= u32::MAX as usize, "matched block exceeds 4 GiB");
        let already = buf.chars_u16.len();
        buf.offsets.clear();
        buf.offsets.reserve(already + (len - pos).min(4096));
        for i in 0..already {
            buf.offsets.push((i * 3) as u32);
        }
        let mut has_ascii = first_ch.is_ascii();
        buf.offsets.push((pos - start) as u32);
        buf.chars_u16.push(first_ch as u16);
        pos += first_len;

        while pos < len {
            let (m, c, cl) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
            if !m {
                break;
            }
            assert!(pos - start <= u32::MAX as usize, "matched block exceeds 4 GiB");
            if (c as u32) >= 0x1_0000 {
                buf.chars_full.clear();
                buf.chars_full.reserve(buf.chars_u16.len() + (len - pos).min(4096));
                for (&o, &cp) in buf.offsets.iter().zip(&buf.chars_u16) {
                    let ch = unsafe { char::from_u32_unchecked(cp as u32) };
                    buf.chars_full.push((o, ch));
                }
                buf.chars_full.push(((pos - start) as u32, c));
                pos += cl;
                while pos < len {
                    let (m2, c2, cl2) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
                    if !m2 {
                        break;
                    }
                    assert!(pos - start <= u32::MAX as usize, "matched block exceeds 4 GiB");
                    buf.chars_full.push(((pos - start) as u32, c2));
                    pos += cl2;
                }
                self.pos = pos;
                return BlockKind::NonBmp;
            }
            has_ascii |= c.is_ascii();
            buf.offsets.push((pos - start) as u32);
            buf.chars_u16.push(c as u16);
            pos += cl;
        }
        self.pos = pos;
        BlockKind::Bmp { has_ascii }
    }

    /// Stack-backed variant for short inputs: decodes a matched BMP block
    /// straight into caller-provided stack slices with zero heap/Vec/TLS
    /// overhead. Returns `Err(())` if a non-BMP character is seen, in which
    /// case the caller falls back to the general `BlockBuf` path.
    ///
    /// # Safety
    ///
    /// Both `chars_u16` and `offsets` must have length at least
    /// `self.text.len() - self.pos` (the worst-case character count of the
    /// remaining UTF-8 bytes).
    #[inline(always)]
    pub(crate) unsafe fn next_block_stack(
        &mut self,
        chars_u16: &mut [std::mem::MaybeUninit<u16>],
        offsets: &mut [std::mem::MaybeUninit<u32>],
    ) -> Result<Option<(FastBlock<'t>, usize)>, ()> {
        let bytes = self.text.as_bytes();
        let len = bytes.len();
        if self.pos >= len {
            return Ok(None);
        }
        let start = self.pos;
        debug_assert!(chars_u16.len() >= len - start && offsets.len() >= len - start);

        let (first_matched, first_len) = unsafe { is_matched_at::<INCLUDE_ASCII>(bytes, start) };
        if !first_matched {
            let end = unsafe { scan_unmatched::<INCLUDE_ASCII>(bytes, start + first_len) };
            self.pos = end;
            return Ok(Some((FastBlock::Unmatched(&self.text[start..end]), 0)));
        }

        let mut pos = start;
        let mut written = 0usize;
        let dst = chars_u16.as_mut_ptr() as *mut u16;

        if let Some(min_bytes) = simd::CJK_DECODE_MIN_BYTES
            && len - pos >= min_bytes
        {
            let (b_adv, c_adv) = unsafe { simd::decode_cjk_main(bytes, pos, dst) };
            pos += b_adv;
            written += c_adv;
        }

        let (new_pos, c_adv, _) = unsafe { decode_cjk_main_scalar(bytes, pos, len, dst.add(written)) };
        pos = new_pos;
        written += c_adv;

        if pos >= len {
            self.pos = pos;
            return Ok(Some((
                FastBlock::Matched(&self.text[start..pos], BlockKind::Pure3Byte),
                written,
            )));
        }

        let (m, ch, clen) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
        if !m {
            self.pos = pos;
            return Ok(Some((
                FastBlock::Matched(&self.text[start..pos], BlockKind::Pure3Byte),
                written,
            )));
        }

        if (ch as u32) >= 0x1_0000 {
            self.pos = start;
            return Err(());
        }

        for i in 0..written {
            unsafe { offsets.get_unchecked_mut(i).write((i * 3) as u32) };
        }
        let mut has_ascii = ch.is_ascii();
        unsafe {
            offsets.get_unchecked_mut(written).write((pos - start) as u32);
            *dst.add(written) = ch as u16;
        }
        written += 1;
        pos += clen;

        while pos < len {
            let (m2, c2, cl2) = unsafe { classify_at::<INCLUDE_ASCII>(bytes, pos) };
            if !m2 {
                break;
            }
            if (c2 as u32) >= 0x1_0000 {
                self.pos = start;
                return Err(());
            }
            has_ascii |= c2.is_ascii();
            unsafe {
                offsets.get_unchecked_mut(written).write((pos - start) as u32);
                *dst.add(written) = c2 as u16;
            }
            written += 1;
            pos += cl2;
        }
        self.pos = pos;
        Ok(Some((
            FastBlock::Matched(&self.text[start..pos], BlockKind::Bmp { has_ascii }),
            written,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_splitter_round_trip() {
        let cases = [
            "我是拖拉机学院手扶拖拉机专业的。不用多久",
            "一丁丂七丄丅丆万丈三上下丌不与丏丐丑丒专且丕世丘丙业丛东丝丞丟",
            "\u{4E00}\u{4E01}\u{4FFF}\u{5000}\u{6C49}\u{8BED}\u{9FFE}\u{9FFF}，abc",
            "\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4E00}\u{4FFF}\u{5000}\u{9FFF}\u{4DBF}",
            "你好世界hello",
            "abc中国",
        ];

        for text in cases {
            let mut buf = BlockBuf::default();
            let mut sp = FastSplitter::<true>::new(text);
            let mut reconstructed = String::new();
            while let Some(fb) = sp.next_block(&mut buf) {
                match fb {
                    FastBlock::Matched(s, _) | FastBlock::Unmatched(s) => reconstructed.push_str(s),
                }
            }
            assert_eq!(reconstructed, text);
        }
    }

    #[test]
    fn test_splitter_long_cjk_block_growth() {
        let unit = "小明硕士毕业于中国科学院计算所";
        let text: String = unit.repeat(400); // 6000 CJK chars > 4096 init_cap
        let expected: Vec<u16> = text.chars().map(|c| c as u16).collect();

        let mut buf = BlockBuf::default();
        let mut sp = FastSplitter::<true>::new(&text);
        match sp.next_block(&mut buf) {
            Some(FastBlock::Matched(s, BlockKind::Pure3Byte)) => {
                assert_eq!(s, text);
                assert_eq!(buf.chars_u16, expected);
            }
            other => panic!("unexpected block: {:?}", other.is_some()),
        }
        assert!(sp.next_block(&mut buf).is_none());
    }
}
