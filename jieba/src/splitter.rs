//! Byte-level (and SIMD-accelerated) UTF-8 block splitter and CJK decoder.

use std::cell::Cell;
use std::mem::MaybeUninit;

use crate::{SCRATCH_BUDGET, release_if_huge, simd};

pub(crate) const BLOCK_STACK_CAP: usize = 96;
pub(crate) const NON_BMP_CHAR: u16 = 0xD800;

#[derive(Default)]
struct BlockHeap {
    chars: Vec<u16>,
    offsets: Vec<u32>,
}

thread_local! {
    static BLOCK_HEAP: Cell<Option<Box<BlockHeap>>> = const { Cell::new(None) };
}

#[cold]
#[inline(never)]
fn take_block_heap() -> Box<BlockHeap> {
    BLOCK_HEAP.try_with(Cell::take).ok().flatten().unwrap_or_default()
}

#[cold]
#[inline(never)]
fn return_block_heap(mut heap: Box<BlockHeap>) {
    release_if_huge(&mut heap.chars, SCRATCH_BUDGET);
    release_if_huge(&mut heap.offsets, SCRATCH_BUDGET);
    let _ = BLOCK_HEAP.try_with(|cell| cell.set(Some(heap)));
}

#[inline(always)]
fn is_ascii_han(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'#' | b'&' | b'.' | b'_' | b'%' | b'-')
}

pub(crate) struct MatchedBlock<'t, 'b> {
    pub(crate) text: &'t str,
    pub(crate) chars: &'b [u16],
    pub(crate) offsets: &'b [u32],
    pub(crate) has_ascii: bool,
}

impl<'t> MatchedBlock<'t, '_> {
    #[inline(always)]
    pub(crate) fn byte_at(&self, idx: usize) -> usize {
        if self.offsets.is_empty() {
            idx * 3
        } else {
            // SAFETY: callers pass `idx <= chars.len()` and `offsets.len() == chars.len() + 1`.
            unsafe { *self.offsets.get_unchecked(idx) as usize }
        }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, x: usize, y: usize) -> &'t str {
        // SAFETY: `byte_at(x)..byte_at(y)` is a valid char-boundary range within `self.text`.
        unsafe { self.text.get_unchecked(self.byte_at(x)..self.byte_at(y)) }
    }
}

pub(crate) enum FastBlock<'t, 'b> {
    Matched(MatchedBlock<'t, 'b>),
    Unmatched(&'t str),
}

pub(crate) struct BlockBuf {
    stack_chars: [MaybeUninit<u16>; BLOCK_STACK_CAP],
    stack_offsets: [MaybeUninit<u32>; BLOCK_STACK_CAP + 1],
    heap: Option<Box<BlockHeap>>,
}

impl BlockBuf {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            stack_chars: [MaybeUninit::uninit(); BLOCK_STACK_CAP],
            stack_offsets: [MaybeUninit::uninit(); BLOCK_STACK_CAP + 1],
            heap: None,
        }
    }
}

impl Drop for BlockBuf {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(heap) = self.heap.take() {
            return_block_heap(heap);
        }
    }
}

/// Classify the UTF-8 char at `bytes[pos]`, returning `(matched, u16_or_sentinel, byte_len)`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `pos < bytes.len()` must be on a char boundary.
#[inline(always)]
unsafe fn classify_u16<const INCLUDE_ASCII: bool>(bytes: &[u8], pos: usize) -> (bool, u16, usize) {
    // SAFETY: `bytes` is valid UTF-8 and `pos` is a char boundary, so continuation bytes exist.
    unsafe {
        let b0 = *bytes.get_unchecked(pos);
        if b0 < 0x80 {
            return (INCLUDE_ASCII && is_ascii_han(b0), b0 as u16, 1);
        }
        if b0 < 0xE0 {
            return (false, 0, 2);
        }
        if b0 < 0xF0 {
            let b1 = *bytes.get_unchecked(pos + 1);
            let m = matches!(b0, 0xE5..=0xE9)
                || (b0 == 0xE4 && (b1 >= 0xB8 || b1 <= 0xB6))
                || (b0 == 0xE3 && b1 >= 0x90)
                || (b0 == 0xEF && (0xA4..=0xAB).contains(&b1));
            let cp = (((b0 & 0x0F) as u16) << 12)
                | (((b1 & 0x3F) as u16) << 6)
                | ((*bytes.get_unchecked(pos + 2) & 0x3F) as u16);
            return (m, cp, 3);
        }
        let m = b0 == 0xF0
            && crate::is_cjk_ext_non_bmp(
                (((b0 & 0x07) as u32) << 18)
                    | (((*bytes.get_unchecked(pos + 1) & 0x3F) as u32) << 12)
                    | (((*bytes.get_unchecked(pos + 2) & 0x3F) as u32) << 6)
                    | ((*bytes.get_unchecked(pos + 3) & 0x3F) as u32),
            );
        (m, NON_BMP_CHAR, 4)
    }
}

/// Scalar decoder for 3-byte main-block CJK (`U+4E00..=U+9FFF`) into `dst`.
///
/// # Safety
/// `bytes` must be valid UTF-8, `pos <= max_end <= bytes.len()` on a char boundary,
/// and `dst` must have space for `(max_end - pos) / 3` `u16`s.
#[inline(always)]
unsafe fn decode_cjk_main_scalar(bytes: &[u8], mut pos: usize, max_end: usize, dst: *mut u16) -> (usize, usize) {
    let mut written = 0usize;
    while pos + 3 <= max_end {
        // SAFETY: `pos + 3 <= max_end <= bytes.len()`.
        let (b0, b1) = unsafe { (*bytes.get_unchecked(pos), *bytes.get_unchecked(pos + 1)) };
        if (0xE5..=0xE9).contains(&b0) || (b0 == 0xE4 && b1 >= 0xB8) {
            // SAFETY: `pos + 2 < max_end` and `dst.add(written)` is within caller-guaranteed capacity.
            unsafe {
                let b2 = *bytes.get_unchecked(pos + 2);
                *dst.add(written) = (((b0 & 0x0F) as u16) << 12) | (((b1 & 0x3F) as u16) << 6) | ((b2 & 0x3F) as u16);
            }
            written += 1;
            pos += 3;
        } else {
            break;
        }
    }
    (pos, written)
}

pub(crate) struct FastSplitter<'t, const INCLUDE_ASCII: bool> {
    text: &'t str,
    pos: usize,
}

impl<'t, const INCLUDE_ASCII: bool> FastSplitter<'t, INCLUDE_ASCII> {
    #[inline(always)]
    pub(crate) fn new(text: &'t str) -> Self {
        Self { text, pos: 0 }
    }

    #[inline(always)]
    pub(crate) fn next_block<'b>(&mut self, buf: &'b mut BlockBuf) -> Option<FastBlock<'t, 'b>> {
        let (bytes, len, start) = (self.text.as_bytes(), self.text.len(), self.pos);
        if start >= len {
            return None;
        }
        // SAFETY: `start < len` is on a UTF-8 char boundary.
        let (first_m, _, first_len) = unsafe { classify_u16::<INCLUDE_ASCII>(bytes, start) };
        if !first_m {
            let mut end = start + first_len;
            while end < len {
                // SAFETY: `end < len` advances by whole UTF-8 char lengths.
                let (m, _, clen) = unsafe { classify_u16::<INCLUDE_ASCII>(bytes, end) };
                if m {
                    break;
                }
                end += clen;
            }
            self.pos = end;
            return Some(FastBlock::Unmatched(&self.text[start..end]));
        }

        let dst = buf.stack_chars.as_mut_ptr() as *mut u16;
        let (mut pos, mut written) = (start, 0usize);
        let simd_end = start.saturating_add(BLOCK_STACK_CAP * 3 + 4).min(len);
        if let Some(min_bytes) = simd::CJK_DECODE_MIN_BYTES
            && simd_end - pos >= min_bytes
        {
            // SAFETY: `bytes[..simd_end]` is a valid UTF-8 prefix at char boundary `pos`,
            // and `simd_end - start <= BLOCK_STACK_CAP * 3 + 4` writes at most `BLOCK_STACK_CAP` u16s.
            let (b_adv, c_adv) = unsafe { simd::decode_cjk_main(&bytes[..simd_end], pos, dst) };
            pos += b_adv;
            written += c_adv;
        }
        let scalar_end = start.saturating_add(BLOCK_STACK_CAP * 3).min(len);
        // SAFETY: `pos <= scalar_end <= len`, and `dst.add(written)` has `BLOCK_STACK_CAP - written` slots left.
        let (new_pos, c_adv) = unsafe { decode_cjk_main_scalar(bytes, pos, scalar_end, dst.add(written)) };
        pos = new_pos;
        written += c_adv;

        // SAFETY: when `pos < len`, `pos` is on a UTF-8 char boundary.
        let Some((true, mut cp, mut clen)) = (pos < len).then(|| unsafe { classify_u16::<INCLUDE_ASCII>(bytes, pos) })
        else {
            self.pos = pos;
            // SAFETY: `stack_chars[..written]` was initialized above.
            let chars = unsafe { std::slice::from_raw_parts(dst as *const u16, written) };
            return Some(FastBlock::Matched(MatchedBlock {
                text: &self.text[start..pos],
                chars,
                offsets: &[],
                has_ascii: false,
            }));
        };

        if written == BLOCK_STACK_CAP {
            return Some(FastBlock::Matched(
                self.finish_heap(buf, start, pos, written, false, false),
            ));
        }

        let off_ptr = buf.stack_offsets.as_mut_ptr() as *mut u32;
        // SAFETY: `written < BLOCK_STACK_CAP`, so `0..written` fits in `stack_offsets`.
        unsafe {
            for i in 0..written {
                *off_ptr.add(i) = (i * 3) as u32;
            }
        }
        let mut has_ascii = false;
        loop {
            has_ascii |= clen == 1;
            // SAFETY: `written < BLOCK_STACK_CAP`.
            unsafe {
                *off_ptr.add(written) = (pos - start) as u32;
                *dst.add(written) = cp;
            }
            written += 1;
            pos += clen;
            // SAFETY: when `pos < len`, `pos` is on a UTF-8 char boundary.
            let Some((true, cp2, cl2)) = (pos < len).then(|| unsafe { classify_u16::<INCLUDE_ASCII>(bytes, pos) })
            else {
                break;
            };
            if written == BLOCK_STACK_CAP {
                return Some(FastBlock::Matched(
                    self.finish_heap(buf, start, pos, written, has_ascii, true),
                ));
            }
            cp = cp2;
            clen = cl2;
        }
        // SAFETY: `written <= BLOCK_STACK_CAP`, so `off_ptr.add(written)` is within `stack_offsets[BLOCK_STACK_CAP + 1]`.
        unsafe { *off_ptr.add(written) = (pos - start) as u32 };
        self.pos = pos;
        // SAFETY: `stack_chars[..written]` and `stack_offsets[..=written]` are initialized.
        let (chars, offsets) = unsafe {
            (
                std::slice::from_raw_parts(dst as *const u16, written),
                std::slice::from_raw_parts(off_ptr as *const u32, written + 1),
            )
        };
        Some(FastBlock::Matched(MatchedBlock {
            text: &self.text[start..pos],
            chars,
            offsets,
            has_ascii,
        }))
    }

    #[cold]
    #[inline(never)]
    fn finish_heap<'b>(
        &mut self,
        buf: &'b mut BlockBuf,
        start: usize,
        mut pos: usize,
        written: usize,
        mut has_ascii: bool,
        mut mixed: bool,
    ) -> MatchedBlock<'t, 'b> {
        let bytes = self.text.as_bytes();
        // SAFETY: `stack_chars[..written]` and (when `mixed`) `stack_offsets[..written]` were initialized by `next_block`.
        let (stack_chars, stack_offsets) = unsafe {
            let off_ptr = buf.stack_offsets.as_ptr() as *const u32;
            (
                std::slice::from_raw_parts(buf.stack_chars.as_ptr() as *const u16, written),
                std::slice::from_raw_parts(off_ptr, if mixed { written } else { 0 }),
            )
        };
        let heap = buf.heap.get_or_insert_with(take_block_heap);
        heap.chars.clear();
        heap.offsets.clear();
        heap.chars.extend_from_slice(stack_chars);
        heap.offsets.extend_from_slice(stack_offsets);

        while pos < bytes.len() {
            // SAFETY: `pos < bytes.len()` is on a UTF-8 char boundary.
            let (matched, cp, char_len) = unsafe { classify_u16::<INCLUDE_ASCII>(bytes, pos) };
            if !matched {
                break;
            }
            if !mixed && char_len != 3 {
                heap.offsets.extend((0..heap.chars.len()).map(|i| (i * 3) as u32));
                mixed = true;
            }
            if mixed {
                has_ascii |= char_len == 1;
                heap.offsets.push(u32::try_from(pos - start).unwrap());
            }
            heap.chars.push(cp);
            pos += char_len;
        }
        if mixed {
            heap.offsets.push(u32::try_from(pos - start).unwrap());
        }
        self.pos = pos;
        MatchedBlock {
            text: &self.text[start..pos],
            chars: &heap.chars,
            offsets: if mixed { &heap.offsets } else { &[] },
            has_ascii,
        }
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
            let mut buf = BlockBuf::new();
            let mut sp = FastSplitter::<true>::new(text);
            let mut reconstructed = String::new();
            while let Some(fb) = sp.next_block(&mut buf) {
                match fb {
                    FastBlock::Matched(b) => reconstructed.push_str(b.text),
                    FastBlock::Unmatched(s) => reconstructed.push_str(s),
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

        let mut buf = BlockBuf::new();
        let mut sp = FastSplitter::<true>::new(&text);
        match sp.next_block(&mut buf) {
            Some(FastBlock::Matched(b)) if b.offsets.is_empty() => {
                assert_eq!(b.text, text);
                assert_eq!(b.chars, expected.as_slice());
            }
            other => panic!("unexpected block: {:?}", other.is_some()),
        }
        assert!(sp.next_block(&mut buf).is_none());
    }
}
