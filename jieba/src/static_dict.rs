//! Cache-compact read-only dictionary for the embedded default dictionary.

#![cfg(feature = "default-dict")]

use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};

use crate::FxHashMap;

const ROOT_LEN: usize = 0x1_0000;
const IS_WORD: u32 = 1 << 31;
pub(crate) const NO_TAG: u8 = 0xFF;

const BLOOM_WORDS: usize = 1 << 15;
const BLOOM_SHIFT: u32 = 64 - 15;
const D2_SLOTS: usize = 1 << 18;
const D2_MASK: usize = D2_SLOTS - 1;
const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn bloom_mask(h: u64) -> u64 {
    (1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63)) | (1u64 << ((h >> 12) & 63))
}

#[inline(always)]
fn d2_filter_bit(ch: u16) -> u32 {
    1u32 << (23 + ((ch as u32).wrapping_mul(0x9E37_79B1) >> 29))
}

#[inline(always)]
fn d3_filter_bit(ch: u16) -> u32 {
    1u32 << (24 + ((((ch as u32).wrapping_mul(0x9E37_79B1) >> 24) * 7) >> 8))
}

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct RouteStep(u16);

impl RouteStep {
    const FALLBACK: u16 = ((NO_TAG as u16) << 8) | 1;
    #[inline(always)]
    pub(crate) fn len(self) -> usize {
        (self.0 & 0xFF) as usize
    }
    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        (self.0 >> 8) as u8
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct RootSlot {
    log_prob: f64,
    meta: u32,
    _pad: u32,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct D2Slot {
    key: u32,
    meta: u32,
    log_prob: f64,
}

impl D2Slot {
    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }
    #[inline(always)]
    pub(crate) fn d2_node(self) -> u32 {
        self.meta & 0x1_FFFF
    }
    #[inline(always)]
    pub(crate) fn filter_matches(self, ch: u16) -> bool {
        (self.meta & d2_filter_bit(ch)) != 0
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct D3Val {
    log_prob: f64,
    meta: u32,
    ch: u16,
    _pad: u16,
}

impl D3Val {
    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }
}

const _: () = assert!(
    std::mem::size_of::<RootSlot>() == 16 && std::mem::size_of::<D2Slot>() == 16 && std::mem::size_of::<D3Val>() == 16
);

pub(crate) struct StaticDict {
    root: Box<[RootSlot; ROOT_LEN]>,
    d2_bloom: Box<[u64; BLOOM_WORDS]>,
    d2_slots: Box<[D2Slot; D2_SLOTS]>,
    d3_offsets: Vec<u32>,
    d3_edges: Vec<D3Val>,
    pub(crate) tags: Vec<Box<str>>,
    pub(crate) total: usize,
    pub(crate) log_total: f64,
    pub(crate) log1: f64,
    pub(crate) records_len: usize,
}

static DEFAULT_STATIC_DICT: OnceLock<Arc<StaticDict>> = OnceLock::new();

pub(crate) fn default_static_dict() -> &'static Arc<StaticDict> {
    DEFAULT_STATIC_DICT.get_or_init(|| Arc::new(StaticDict::from_dict_str(&crate::DEFAULT_DICT)))
}

fn boxed_array<T: Clone + std::fmt::Debug, const N: usize>(val: T) -> Box<[T; N]> {
    vec![val; N].into_boxed_slice().try_into().unwrap()
}

impl StaticDict {
    pub(crate) fn from_dict_str(dict: &str) -> Self {
        let (mut tags, mut entries, mut total) =
            (Vec::<Box<str>>::with_capacity(64), Vec::with_capacity(350_000), 0usize);
        for line in dict.lines() {
            let mut it = line.split_ascii_whitespace();
            let Some(word) = it.next() else { continue };
            let freq = it
                .next()
                .map_or(0usize, |s| s.bytes().fold(0, |a, b| a * 10 + (b - b'0') as usize));
            let tag = it.next().unwrap_or("");
            let tag_id = tags.iter().position(|t| &**t == tag).unwrap_or_else(|| {
                assert!(tags.len() < 63);
                tags.push(tag.into());
                tags.len() - 1
            }) as u8;
            total += freq;
            entries.push((word, freq as u32, tag_id));
        }
        let (log_total, records_len) = ((total as f64).ln(), entries.len());
        entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));

        let mut root = boxed_array::<RootSlot, ROOT_LEN>(RootSlot {
            log_prob: f64::NEG_INFINITY,
            meta: 0,
            _pad: 0,
        });
        let mut d2_bloom = boxed_array::<u64, BLOOM_WORDS>(0);
        let mut d2_slots = boxed_array::<D2Slot, D2_SLOTS>(D2Slot::default());

        let (mut d1_next, mut d2_next, mut high_next, mut d2_len) = (1u32, 1u32, 0u32, 0usize);
        const HIGH_BIT: u32 = 1 << 20;
        let mut temp_edges: Vec<(u32, u16, f64, u32, u32)> = Vec::with_capacity(310_000);
        let mut d3_lookup: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(320_000, Default::default());
        let mut cbuf: Vec<u16> = Vec::with_capacity(32);

        for &(word, freq, tag_id) in &entries {
            cbuf.clear();
            cbuf.extend(word.chars().map(|c| u16::try_from(c as u32).unwrap()));
            assert!(!cbuf.is_empty() && cbuf.len() <= u8::MAX as usize && freq > 0);
            let log_prob = (freq as f64).ln() - log_total;
            let r1 = &mut root[cbuf[0] as usize];
            if cbuf.len() == 1 {
                r1.log_prob = log_prob;
                r1.meta = (r1.meta & 0xFFFF) | IS_WORD | ((tag_id as u32) << 24);
                continue;
            }
            let mut d1_id = r1.meta & 0xFFFF;
            if d1_id == 0 {
                d1_id = d1_next;
                d1_next += 1;
                assert!(d1_id < 0x1_0000);
                r1.meta |= d1_id;
            }
            let key2 = (d1_id << 16) | (cbuf[1] as u32);
            let h = (key2 as u64).wrapping_mul(HASH_MUL);
            let mut slot = ((h >> 24) as usize) & D2_MASK;
            while d2_slots[slot].key != key2 {
                if d2_slots[slot].key == 0 {
                    d2_len += 1;
                    assert!(d2_len < D2_SLOTS);
                    d2_slots[slot] = D2Slot {
                        key: key2,
                        meta: 0,
                        log_prob: f64::NEG_INFINITY,
                    };
                    d2_bloom[(h >> BLOOM_SHIFT) as usize] |= bloom_mask(h);
                    break;
                }
                slot = (slot + 1) & D2_MASK;
            }
            if cbuf.len() == 2 {
                d2_slots[slot].log_prob = log_prob;
                d2_slots[slot].meta = (d2_slots[slot].meta & !(0x3F << 17)) | IS_WORD | ((tag_id as u32) << 17);
                continue;
            }
            d2_slots[slot].meta |= d2_filter_bit(cbuf[2]);
            let mut parent = d2_slots[slot].d2_node();
            if parent == 0 {
                parent = d2_next;
                d2_next += 1;
                assert!(parent < (1 << 17));
                d2_slots[slot].meta |= parent;
            }
            for idx in 2..cbuf.len() {
                let ch = cbuf[idx];
                let ei = *d3_lookup
                    .entry(((parent as u64) << 16) | (ch as u64))
                    .or_insert_with(|| {
                        temp_edges.push((parent, ch, f64::NEG_INFINITY, 0, 0));
                        (temp_edges.len() - 1) as u32
                    }) as usize;
                if idx + 1 == cbuf.len() {
                    temp_edges[ei].2 = log_prob;
                    temp_edges[ei].3 = (temp_edges[ei].3 & !(0x3F << 18)) | IS_WORD | ((tag_id as u32) << 18);
                } else {
                    temp_edges[ei].3 |= d3_filter_bit(cbuf[idx + 1]);
                    if temp_edges[ei].4 == 0 {
                        temp_edges[ei].4 = HIGH_BIT | high_next;
                        high_next += 1;
                    }
                    parent = temp_edges[ei].4;
                }
            }
        }

        let total_internal = (d2_next + high_next) as usize;
        assert!(total_internal < (1 << 18));
        let remap = |id: u32| if id >= HIGH_BIT { d2_next + (id - HIGH_BIT) } else { id };
        for e in &mut temp_edges {
            e.0 = remap(e.0);
            e.4 = remap(e.4);
        }
        temp_edges.sort_unstable_by_key(|e| (e.0, e.1));
        let (mut d3_offsets, mut d3_edges) = (vec![0u32; total_internal + 1], Vec::with_capacity(temp_edges.len()));
        for (p, ch, log_prob, flags, child) in temp_edges {
            d3_offsets[p as usize + 1] += 1;
            d3_edges.push(D3Val {
                log_prob,
                meta: flags | child,
                ch,
                _pad: 0,
            });
        }
        for i in 0..total_internal {
            d3_offsets[i + 1] += d3_offsets[i];
        }
        StaticDict {
            root,
            d2_bloom,
            d2_slots,
            d3_offsets,
            d3_edges,
            tags,
            total,
            log_total,
            log1: -log_total,
            records_len,
        }
    }

    #[inline(always)]
    pub(crate) fn lookup_d2_from_d1(&self, d1_id: u32, c2: u16) -> Option<D2Slot> {
        let key2 = (d1_id << 16) | (c2 as u32);
        let h = (key2 as u64).wrapping_mul(HASH_MUL);
        let bmask = bloom_mask(h);
        // SAFETY: `h >> BLOOM_SHIFT` is `< BLOOM_WORDS` (15-bit index).
        if (unsafe { *self.d2_bloom.get_unchecked((h >> BLOOM_SHIFT) as usize) } & bmask) != bmask {
            return None;
        }
        let mut idx = ((h >> 24) as usize) & D2_MASK;
        loop {
            // SAFETY: `idx` is masked by `D2_MASK = D2_SLOTS - 1`, and the table has empty slots.
            let slot = unsafe { *self.d2_slots.get_unchecked(idx) };
            if slot.key == key2 {
                return Some(slot);
            }
            if slot.key == 0 {
                return None;
            }
            idx = (idx + 1) & D2_MASK;
        }
    }

    #[inline(always)]
    pub(crate) fn lookup_d2(&self, c1: u16, c2: u16) -> Option<D2Slot> {
        let d1_id = self.root[usize::from(c1)].meta & 0xFFFF;
        (d1_id != 0).then(|| self.lookup_d2_from_d1(d1_id, c2)).flatten()
    }

    /// Look up `ch` among the sorted depth-3+ children of `node_id`.
    ///
    /// # Safety
    /// `node_id` must be a valid internal node index (`(node_id as usize) + 1 < self.d3_offsets.len()`).
    #[inline(always)]
    pub(crate) unsafe fn lookup_d3(&self, node_id: u32, ch: u16) -> Option<D3Val> {
        let id = node_id as usize;
        // SAFETY: caller guarantees `id + 1 < d3_offsets.len()`, and `d3_offsets` ranges lie within `d3_edges`.
        let (start, end) = unsafe {
            (
                *self.d3_offsets.get_unchecked(id) as usize,
                *self.d3_offsets.get_unchecked(id + 1) as usize,
            )
        };
        if end - start <= 8 {
            for i in start..end {
                // SAFETY: `start <= i < end <= d3_edges.len()`.
                let edge = unsafe { *self.d3_edges.get_unchecked(i) };
                if edge.ch >= ch {
                    return (edge.ch == ch).then_some(edge);
                }
            }
            None
        } else {
            // SAFETY: `start..end` is a valid subslice of `d3_edges`.
            let slice = unsafe { self.d3_edges.get_unchecked(start..end) };
            slice.binary_search_by_key(&ch, |e| e.ch).ok().map(|off| {
                // SAFETY: `off` returned by `binary_search_by_key` is `< slice.len()`.
                unsafe { *slice.get_unchecked(off) }
            })
        }
    }

    #[inline]
    pub(crate) fn get_u16_iter(&self, mut chars: impl Iterator<Item = u16>) -> Option<(f64, u8)> {
        let r1 = self.root[usize::from(chars.next()?)];
        let Some(c2) = chars.next() else {
            return ((r1.meta as i32) < 0).then_some((r1.log_prob, ((r1.meta >> 24) & 0x7F) as u8));
        };
        let d1_id = r1.meta & 0xFFFF;
        let val2 = (d1_id != 0).then(|| self.lookup_d2_from_d1(d1_id, c2))??;
        let Some(c3) = chars.next() else {
            return val2
                .is_word()
                .then_some((val2.log_prob, ((val2.meta >> 17) & 0x3F) as u8));
        };
        let mut node = val2.d2_node();
        // SAFETY: non-zero `node` came from `val2.d2_node()` on `self`.
        let mut val = (node != 0 && val2.filter_matches(c3)).then(|| unsafe { self.lookup_d3(node, c3) })??;
        for ch in chars {
            node = val.meta & 0x3_FFFF;
            // SAFETY: non-zero `node` came from `val.meta` on `self`.
            val = (node != 0 && (val.meta & d3_filter_bit(ch)) != 0).then(|| unsafe { self.lookup_d3(node, ch) })??;
        }
        val.is_word().then_some((val.log_prob, ((val.meta >> 18) & 0x3F) as u8))
    }

    #[inline]
    pub(crate) fn get_str(&self, word: &str) -> Option<(f64, u8)> {
        self.get_u16_iter(
            word.chars()
                .map(|c| u16::try_from(c as u32).unwrap_or(crate::splitter::NON_BMP_CHAR)),
        )
    }

    #[inline(always)]
    fn for_each_long_prefix_at(&self, chars: &[u16], pos: usize, d1_id: u32, mut emit: impl FnMut(usize, f64, u16)) {
        let n = chars.len();
        if pos + 1 >= n {
            return;
        }
        // SAFETY: `pos + 1 < n == chars.len()`.
        let Some(val2) = self.lookup_d2_from_d1(d1_id, unsafe { *chars.get_unchecked(pos + 1) }) else {
            return;
        };
        if val2.is_word() {
            emit(pos + 2, val2.log_prob, ((val2.meta >> 9) & 0x3F00) as u16);
        }
        let mut node = val2.d2_node();
        if node == 0 || pos + 2 >= n {
            return;
        }
        // SAFETY: `pos + 2 < n == chars.len()`.
        let mut ch = unsafe { *chars.get_unchecked(pos + 2) };
        if !val2.filter_matches(ch) {
            return;
        }
        let mut end = pos + 3;
        // SAFETY: non-zero `node` comes from `val2.d2_node()` or `val.meta` on `self`.
        while let Some(val) = unsafe { self.lookup_d3(node, ch) } {
            if val.is_word() {
                emit(end, val.log_prob, ((val.meta >> 10) & 0x3F00) as u16);
            }
            node = val.meta & 0x3_FFFF;
            if end >= n || node == 0 {
                break;
            }
            // SAFETY: `end < n == chars.len()`.
            ch = unsafe { *chars.get_unchecked(end) };
            if (val.meta & d3_filter_bit(ch)) == 0 {
                break;
            }
            end += 1;
        }
    }

    /// Compute the optimal DP route over `chars` into `steps[..chars.len()]`.
    ///
    /// # Safety
    /// `probs.len() > chars.len()` and `steps.len() >= chars.len()`.
    #[inline(always)]
    pub(crate) unsafe fn calc_route_u16_slice<'r>(
        &self,
        chars: &[u16],
        probs: &mut [MaybeUninit<f64>],
        steps: &'r mut [MaybeUninit<RouteStep>],
    ) -> &'r [RouteStep] {
        let n = chars.len();
        // SAFETY: caller guarantees `probs.len() > n`.
        unsafe { probs.get_unchecked_mut(n).write(0.0) };
        let log1 = self.log1;

        for idx in (0..n).rev() {
            // SAFETY: `idx < n == chars.len()` and `probs[idx + 1]` was initialized in an earlier iteration.
            let (r1, next_p) = unsafe {
                (
                    self.root[usize::from(*chars.get_unchecked(idx))],
                    probs.get_unchecked(idx + 1).assume_init(),
                )
            };
            let (mut best_prob, mut best_step) = if (r1.meta as i32) < 0 {
                (r1.log_prob + next_p, 1 | ((r1.meta >> 16) & 0x7F00) as u16)
            } else {
                (f64::NEG_INFINITY, 0)
            };
            let d1_id = r1.meta & 0xFFFF;
            if d1_id != 0 {
                self.for_each_long_prefix_at(chars, idx, d1_id, |end, log_prob, tag_shifted| {
                    // SAFETY: `idx < end <= n`, so `probs[end]` was initialized earlier.
                    let p = log_prob + unsafe { probs.get_unchecked(end).assume_init() };
                    if p >= best_prob {
                        best_prob = p;
                        best_step = ((end - idx) as u16) | tag_shifted;
                    }
                });
            }
            if best_step == 0 {
                best_prob = log1 + next_p;
                best_step = RouteStep::FALLBACK;
            }
            // SAFETY: `idx < n`, and caller guarantees `probs.len() > n` and `steps.len() >= n`.
            unsafe {
                probs.get_unchecked_mut(idx).write(best_prob);
                steps.get_unchecked_mut(idx).write(RouteStep(best_step));
            }
        }
        // SAFETY: every entry in `steps[..n]` was initialized in the loop above.
        unsafe { std::slice::from_raw_parts(steps.as_ptr() as *const RouteStep, n) }
    }

    #[inline(always)]
    pub(crate) fn for_each_prefix_u16(&self, chars: &[u16], mut emit: impl FnMut(usize, usize)) {
        for pos in 0..chars.len() {
            // SAFETY: `pos < chars.len()`.
            let r1 = self.root[usize::from(unsafe { *chars.get_unchecked(pos) })];
            if (r1.meta as i32) < 0 {
                emit(pos, pos + 1);
            }
            let d1_id = r1.meta & 0xFFFF;
            if d1_id != 0 {
                self.for_each_long_prefix_at(chars, pos, d1_id, |end, _, _| emit(pos, end));
            }
        }
    }
}
