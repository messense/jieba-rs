//! Cache-compact read-only dictionary for the embedded default dictionary.
//!
//! Structured as a 3-tier trie sized to keep the hot working set inside L2:
//! - **Depth 1 (`root`)**: Direct `65,536`-entry BMP table (`RootSlot`, 16 bytes
//!   each) holding inline `f64` `log_prob`, `tag_id`, and `d1_id`.
//! - **Depth 2 (`d2_bloom` + `d2_slots`)**: A 256 KiB 3-bit blocked Bloom filter
//!   (`32,768 × u64`, ~1.1% FPR) fronting a frequency-sorted 16-byte AoS
//!   open-addressed table (`262,144` slots = 4.0 MiB, ~68% load). Inserting
//!   entries in descending frequency order puts common bigrams in their primary
//!   probe slot.
//! - **Depth 3+ (`d3_offsets` + `d3_edges`)**: Compressed Sparse Row (CSR) sorted
//!   16-byte AoS children array (median fanout is 1), guarded by per-node inline
//!   character filter bits in `D2Slot::meta` and `D3Val::meta`.

#![cfg(feature = "default-dict")]

use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};

use crate::FxHashMap;
use crate::scratch::assume_init_slice;

const ROOT_LEN: usize = 0x1_0000;
const IS_WORD: u32 = 1 << 31;

/// Sentinel tag id stored in [`RouteStep`] when a step is not a dictionary word.
pub(crate) const NO_TAG: u8 = 0xFF;

/// Blocked Bloom filter: 32,768 × u64 = 256 KiB (`k = 3` bits).
const BLOOM_BITS_LOG2: u32 = 15;
const BLOOM_WORDS: usize = 1 << BLOOM_BITS_LOG2;
const BLOOM_SHIFT: u32 = 64 - BLOOM_BITS_LOG2;

/// Depth-2 open-addressed hash table: 262,144 slots (~68% load for default dict).
const D2_SLOTS_LOG2: u32 = 18;
const D2_SLOTS: usize = 1 << D2_SLOTS_LOG2;
const D2_MASK: usize = D2_SLOTS - 1;

const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn bloom_mask(h: u64) -> u64 {
    // Uses bits 0..18 (3 × 6-bit positions), disjoint from bloom word (49..64) and d2 slot (24..42).
    (1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63)) | (1u64 << ((h >> 12) & 63))
}

#[inline(always)]
fn d2_slot_from_hash(h: u64) -> usize {
    // Uses bits 24..42 (18 bits), disjoint from bloom word (49..64) and bloom bits (0..18).
    ((h >> 24) as usize) & D2_MASK
}

/// 8-bit child filter stored in bits `23..31` of [`D2Slot::meta`].
#[inline(always)]
fn d2_filter_bit(ch: u16) -> u32 {
    1u32 << (23 + ((ch as u32).wrapping_mul(0x9E37_79B1) >> 29))
}

/// 7-bit child filter stored in bits `24..31` of [`D3Val::meta`].
#[inline(always)]
fn d3_filter_bit(ch: u16) -> u32 {
    1u32 << (24 + ((((ch as u32).wrapping_mul(0x9E37_79B1) >> 24) * 7) >> 8))
}

/// Compact 2-byte DP step: `(tag_id << 8) | word_len`.
///
/// Storing the word length (`1..=255`) rather than an absolute end index keeps
/// DP routing overflow-free for any input length while keeping stack/TLS buffers tiny.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct RouteStep(u16);

impl RouteStep {
    const UNMATCHED: u16 = 0;
    const FALLBACK: u16 = ((NO_TAG as u16) << 8) | 1;

    #[inline(always)]
    fn from_len_and_shifted_tag(len: usize, tag_shifted: u16) -> u16 {
        (len as u16) | tag_shifted
    }

    #[inline(always)]
    pub(crate) fn len(self) -> usize {
        (self.0 & 0xFF) as usize
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        (self.0 >> 8) as u8
    }
}

/// Depth-1 (root) entry: 16 bytes, 16-byte aligned.
///
/// `meta` bit layout:
/// - Bit `31`: `IS_WORD`
/// - Bits `24..31`: 7-bit `tag_id` (`0..127`)
/// - Bits `0..16`: 16-bit `d1_id` (`0` = no children)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct RootSlot {
    log_prob: f64,
    meta: u32,
    _pad: u32,
}

impl RootSlot {
    const EMPTY: Self = Self {
        log_prob: f64::NEG_INFINITY,
        meta: 0,
        _pad: 0,
    };
    const D1_MASK: u32 = 0xFFFF;
    const TAG_SHIFT: u32 = 24;
    const TAG_MASK: u32 = 0x7F;

    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }

    #[inline(always)]
    pub(crate) fn d1_id(self) -> u32 {
        self.meta & Self::D1_MASK
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> Self::TAG_SHIFT) & Self::TAG_MASK) as u8
    }

    /// `tag_id` pre-shifted into bits `8..15` for direct OR into [`RouteStep`].
    #[inline(always)]
    pub(crate) fn tag_shifted_u16(self) -> u16 {
        ((self.meta >> (Self::TAG_SHIFT - 8)) & (Self::TAG_MASK << 8)) as u16
    }

    #[inline(always)]
    fn set_word(&mut self, log_prob: f64, tag_id: u8) {
        self.log_prob = log_prob;
        self.meta = (self.meta & Self::D1_MASK) | IS_WORD | ((tag_id as u32) << Self::TAG_SHIFT);
    }

    #[inline(always)]
    fn set_d1_id(&mut self, d1_id: u32) {
        debug_assert!(d1_id <= Self::D1_MASK);
        self.meta |= d1_id;
    }
}

/// Depth-2 AoS hash slot: 16 bytes, 16-byte aligned (never straddles a cache line).
///
/// `key`: `0` for empty; otherwise `(d1_id << 16) | c2`.
/// `meta` bit layout:
/// - Bit `31`: `IS_WORD`
/// - Bits `23..31`: 8-bit depth-3 child filter
/// - Bits `17..23`: 6-bit `tag_id` (`0..63`)
/// - Bits `0..17`: 17-bit `d2_node` (`0` = leaf; otherwise index into `d3_offsets`)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct D2Slot {
    key: u32,
    meta: u32,
    log_prob: f64,
}

impl D2Slot {
    const NODE_MASK: u32 = 0x1_FFFF;
    const TAG_SHIFT: u32 = 17;
    const TAG_MASK: u32 = 0x3F;

    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }

    #[inline(always)]
    pub(crate) fn d2_node(self) -> u32 {
        self.meta & Self::NODE_MASK
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> Self::TAG_SHIFT) & Self::TAG_MASK) as u8
    }

    /// `tag_id` pre-shifted into bits `8..14` for direct OR into [`RouteStep`].
    #[inline(always)]
    pub(crate) fn tag_shifted_u16(self) -> u16 {
        ((self.meta >> (Self::TAG_SHIFT - 8)) & (Self::TAG_MASK << 8)) as u16
    }

    #[inline(always)]
    pub(crate) fn filter_matches(self, ch: u16) -> bool {
        (self.meta & d2_filter_bit(ch)) != 0
    }

    #[inline(always)]
    fn set_word(&mut self, log_prob: f64, tag_id: u8) {
        self.log_prob = log_prob;
        self.meta = (self.meta & !(Self::TAG_MASK << Self::TAG_SHIFT)) | IS_WORD | ((tag_id as u32) << Self::TAG_SHIFT);
    }

    #[inline(always)]
    fn add_child_filter(&mut self, ch: u16) {
        self.meta |= d2_filter_bit(ch);
    }

    #[inline(always)]
    fn set_d2_node(&mut self, node: u32) {
        debug_assert!(node <= Self::NODE_MASK);
        self.meta |= node;
    }
}

/// Depth-3+ CSR edge: 16 bytes, 16-byte aligned.
///
/// `meta` bit layout:
/// - Bit `31`: `IS_WORD`
/// - Bits `24..31`: 7-bit child filter
/// - Bits `18..24`: 6-bit `tag_id` (`0..63`)
/// - Bits `0..18`: 18-bit child node index (`0` = leaf)
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
pub(crate) struct D3Val {
    log_prob: f64,
    meta: u32,
    ch: u16,
    _pad: u16,
}

impl D3Val {
    const NODE_MASK: u32 = 0x3_FFFF;
    const TAG_SHIFT: u32 = 18;
    const TAG_MASK: u32 = 0x3F;

    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }

    #[inline(always)]
    pub(crate) fn child_node(self) -> u32 {
        self.meta & Self::NODE_MASK
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> Self::TAG_SHIFT) & Self::TAG_MASK) as u8
    }

    /// `tag_id` pre-shifted into bits `8..14` for direct OR into [`RouteStep`].
    #[inline(always)]
    pub(crate) fn tag_shifted_u16(self) -> u16 {
        ((self.meta >> (Self::TAG_SHIFT - 8)) & (Self::TAG_MASK << 8)) as u16
    }

    #[inline(always)]
    pub(crate) fn filter_matches(self, ch: u16) -> bool {
        (self.meta & d3_filter_bit(ch)) != 0
    }
}

const _: () = assert!(
    std::mem::size_of::<RootSlot>() == 16 && std::mem::size_of::<D2Slot>() == 16 && std::mem::size_of::<D3Val>() == 16
);

/// Temporary edge accumulated while constructing the depth-3+ CSR array.
struct TempEdge {
    parent: u32,
    ch: u16,
    log_prob: f64,
    flags: u32,
    child: u32,
}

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
        let mut tags = Vec::<Box<str>>::with_capacity(64);
        let mut entries = Vec::with_capacity(350_000);
        let mut total = 0usize;

        for line in dict.lines() {
            let mut it = line.split_ascii_whitespace();
            let Some(word) = it.next() else { continue };
            let freq = it
                .next()
                .expect("missing frequency in default dict")
                .bytes()
                .fold(0, |a, b| a * 10 + (b - b'0') as usize);
            let tag = it.next().unwrap_or("");
            let tag_id = tags.iter().position(|t| &**t == tag).unwrap_or_else(|| {
                assert!(tags.len() < 63, "StaticDict supports at most 63 distinct POS tags");
                tags.push(tag.into());
                tags.len() - 1
            }) as u8;
            total += freq;
            entries.push((word, freq as u32, tag_id));
        }
        let log_total = (total as f64).ln();
        let records_len = entries.len();
        // Insert high-frequency words first so common bigrams claim their primary d2 slot.
        entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));

        let mut root = boxed_array::<RootSlot, ROOT_LEN>(RootSlot::EMPTY);
        let mut d2_bloom = boxed_array::<u64, BLOOM_WORDS>(0);
        let mut d2_slots = boxed_array::<D2Slot, D2_SLOTS>(D2Slot::default());

        let mut d1_next = 1u32;
        let mut d2_next = 1u32;
        let mut high_next = 0u32;
        let mut d2_len = 0usize;
        // Depth-3+ internal node ids are tagged with `HIGH_BIT` during construction and
        // compacted immediately after `d2_next` before building CSR offsets.
        const HIGH_BIT: u32 = 1 << 20;

        let mut temp_edges: Vec<TempEdge> = Vec::with_capacity(310_000);
        let mut d3_lookup: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(320_000, Default::default());
        let mut cbuf: Vec<u16> = Vec::with_capacity(32);

        for &(word, freq, tag_id) in &entries {
            cbuf.clear();
            cbuf.extend(word.chars().map(|c| u16::try_from(c as u32).unwrap()));
            assert!(!cbuf.is_empty() && cbuf.len() <= u8::MAX as usize && freq > 0);
            let log_prob = (freq as f64).ln() - log_total;

            let r1 = &mut root[cbuf[0] as usize];
            if cbuf.len() == 1 {
                r1.set_word(log_prob, tag_id);
                continue;
            }
            let mut d1_id = r1.d1_id();
            if d1_id == 0 {
                d1_id = d1_next;
                d1_next += 1;
                assert!(d1_id <= RootSlot::D1_MASK);
                r1.set_d1_id(d1_id);
            }

            let key2 = (d1_id << 16) | (cbuf[1] as u32);
            let h = (key2 as u64).wrapping_mul(HASH_MUL);
            let mut slot = d2_slot_from_hash(h);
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
                d2_slots[slot].set_word(log_prob, tag_id);
                continue;
            }

            d2_slots[slot].add_child_filter(cbuf[2]);
            let mut parent = d2_slots[slot].d2_node();
            if parent == 0 {
                parent = d2_next;
                d2_next += 1;
                assert!(parent <= D2Slot::NODE_MASK);
                d2_slots[slot].set_d2_node(parent);
            }

            for idx in 2..cbuf.len() {
                let ch = cbuf[idx];
                let ei = *d3_lookup
                    .entry(((parent as u64) << 16) | (ch as u64))
                    .or_insert_with(|| {
                        temp_edges.push(TempEdge {
                            parent,
                            ch,
                            log_prob: f64::NEG_INFINITY,
                            flags: 0,
                            child: 0,
                        });
                        (temp_edges.len() - 1) as u32
                    }) as usize;

                if idx + 1 == cbuf.len() {
                    temp_edges[ei].log_prob = log_prob;
                    temp_edges[ei].flags = (temp_edges[ei].flags & !(D3Val::TAG_MASK << D3Val::TAG_SHIFT))
                        | IS_WORD
                        | ((tag_id as u32) << D3Val::TAG_SHIFT);
                } else {
                    temp_edges[ei].flags |= d3_filter_bit(cbuf[idx + 1]);
                    if temp_edges[ei].child == 0 {
                        temp_edges[ei].child = HIGH_BIT | high_next;
                        high_next += 1;
                    }
                    parent = temp_edges[ei].child;
                }
            }
        }

        let total_internal = (d2_next + high_next) as usize;
        assert!(total_internal <= D3Val::NODE_MASK as usize);
        let remap = |id: u32| if id >= HIGH_BIT { d2_next + (id - HIGH_BIT) } else { id };
        for edge in &mut temp_edges {
            edge.parent = remap(edge.parent);
            edge.child = remap(edge.child);
        }
        temp_edges.sort_unstable_by_key(|e| (e.parent, e.ch));

        let mut d3_offsets = vec![0u32; total_internal + 1];
        let mut d3_edges = Vec::with_capacity(temp_edges.len());
        for edge in temp_edges {
            d3_offsets[edge.parent as usize + 1] += 1;
            d3_edges.push(D3Val {
                log_prob: edge.log_prob,
                meta: edge.flags | edge.child,
                ch: edge.ch,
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
        let mut idx = d2_slot_from_hash(h);
        loop {
            // SAFETY: `idx` is masked by `D2_MASK = D2_SLOTS - 1`, and the table always has empty slots.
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
        let d1_id = self.root[usize::from(c1)].d1_id();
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
            return r1.is_word().then_some((r1.log_prob, r1.tag_id()));
        };
        let d1_id = r1.d1_id();
        let val2 = (d1_id != 0).then(|| self.lookup_d2_from_d1(d1_id, c2))??;
        let Some(c3) = chars.next() else {
            return val2.is_word().then_some((val2.log_prob, val2.tag_id()));
        };
        let mut node = val2.d2_node();
        // SAFETY: non-zero `node` came from `val2.d2_node()` on `self`.
        let mut val = (node != 0 && val2.filter_matches(c3)).then(|| unsafe { self.lookup_d3(node, c3) })??;
        for ch in chars {
            node = val.child_node();
            // SAFETY: non-zero `node` came from `val.child_node()` on `self`.
            val = (node != 0 && val.filter_matches(ch)).then(|| unsafe { self.lookup_d3(node, ch) })??;
        }
        val.is_word().then_some((val.log_prob, val.tag_id()))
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
            emit(pos + 2, val2.log_prob, val2.tag_shifted_u16());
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
        // SAFETY: non-zero `node` comes from `val2.d2_node()` or `val.child_node()` on `self`.
        while let Some(val) = unsafe { self.lookup_d3(node, ch) } {
            if val.is_word() {
                emit(end, val.log_prob, val.tag_shifted_u16());
            }
            node = val.child_node();
            if end >= n || node == 0 {
                break;
            }
            // SAFETY: `end < n == chars.len()`.
            ch = unsafe { *chars.get_unchecked(end) };
            if !val.filter_matches(ch) {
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
            let r1 = self.root[usize::from(unsafe { *chars.get_unchecked(idx) })];
            let next_p = unsafe { probs.get_unchecked(idx + 1).assume_init() };
            let (mut best_prob, mut best_step) = if r1.is_word() {
                (
                    r1.log_prob + next_p,
                    RouteStep::from_len_and_shifted_tag(1, r1.tag_shifted_u16()),
                )
            } else {
                (f64::NEG_INFINITY, RouteStep::UNMATCHED)
            };
            let d1_id = r1.d1_id();
            if d1_id != 0 {
                self.for_each_long_prefix_at(chars, idx, d1_id, |end, log_prob, tag_shifted| {
                    // SAFETY: `idx < end <= n`, so `probs[end]` was initialized earlier.
                    let p = log_prob + unsafe { probs.get_unchecked(end).assume_init() };
                    if p >= best_prob {
                        best_prob = p;
                        best_step = RouteStep::from_len_and_shifted_tag(end - idx, tag_shifted);
                    }
                });
            }
            if best_step == RouteStep::UNMATCHED {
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
        unsafe { assume_init_slice(&steps[..n]) }
    }

    #[inline(always)]
    pub(crate) fn for_each_prefix_u16(&self, chars: &[u16], mut emit: impl FnMut(usize, usize)) {
        for pos in 0..chars.len() {
            // SAFETY: `pos < chars.len()`.
            let r1 = self.root[usize::from(unsafe { *chars.get_unchecked(pos) })];
            if r1.is_word() {
                emit(pos, pos + 1);
            }
            let d1_id = r1.d1_id();
            if d1_id != 0 {
                self.for_each_long_prefix_at(chars, pos, d1_id, |end, _, _| emit(pos, end));
            }
        }
    }
}
