//! Cache-compact read-only dictionary for the embedded default dictionary.
//!
//! Layout tuned to `dict.txt`'s actual shape (349k words, 100% BMP, 55 tags,
//! 5,653 depth-1 internal nodes, 178k depth-2 edges, 308k depth-3+ edges):
//!
//! - Depth 1: direct table over the main CJK block `0x4E00..=0x9FFF` (164 KiB)
//!   plus ASCII (1 KiB) and a tiny sorted slice for other characters. Each
//!   entry holds a `u16` `freq_id` (indexing into ~5k frequency-sorted exact
//!   `f64` `log_probs`) and `tag_id` inline.
//! - Depth 2: 256 KiB 3-bit blocked Bloom filter (`32,768 × u64`, ~1.1% FPR)
//!   fronting a frequency-sorted 12-byte AoS open-addressed table (`262,144`
//!   slots = 3.0 MiB, ~68% load) storing `(key, meta, freq_id)` in a single
//!   cache line.
//! - Depth 3+: Compressed Sparse Row (CSR) sorted AoS children array
//!   (`d3_edges`: 8 bytes per edge, `d3_offsets`: ~760 KiB). Median fanout is 1.
//!
//! Total hot working set for 95% of lookups is ~3.4 MiB (vs ~19.2 MiB for the
//! generic `CharTrie` + `log_freqs`), keeping multi-core workloads inside L2.

#![cfg(feature = "default-dict")]

use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};

use crate::FxHashMap;

pub(crate) const CJK_MIN: u16 = 0x4E00;
pub(crate) const CJK_MAX: u16 = 0x9FFF;
const CJK_LEN: usize = (CJK_MAX as usize - CJK_MIN as usize) + 1;

const IS_WORD: u32 = 1 << 31;

/// Sentinel tag_id stored in `RouteEntry::tag_id` when a step is not a dictionary word.
pub(crate) const NO_TAG: u8 = 0xFF;

/// Blocked Bloom filter: 32,768 × u64 = 256 KiB (k=3 bits -> ~1.1% FPR, 2x smaller L2 footprint).
const BLOOM_BITS_LOG2: u32 = 15;
const BLOOM_WORDS: usize = 1 << BLOOM_BITS_LOG2;
const BLOOM_SHIFT: u32 = 64 - BLOOM_BITS_LOG2;

/// Depth-2 hash table: 262,144 slots for 178,232 bigrams (~68% load).
const D2_SLOTS_LOG2: u32 = 18;
const D2_SLOTS: usize = 1 << D2_SLOTS_LOG2;
const D2_MASK: usize = D2_SLOTS - 1;

const HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline(always)]
fn bloom_mask(h: u64) -> u64 {
    (1u64 << (h & 63)) | (1u64 << ((h >> 6) & 63)) | (1u64 << ((h >> 12) & 63))
}

#[inline(always)]
fn d2_slot_from_hash(h: u64) -> usize {
    // Bits 24..42 (18 bits), disjoint from bloom word (bits 49..64) and bloom bits (0..18).
    ((h >> 24) as usize) & D2_MASK
}

/// DP route entry storing full-precision `f64` log probability, `usize` end
/// character index (overflow-free for any input length), and `tag_id`.
#[derive(Clone, Copy)]
pub(crate) struct RouteEntry {
    pub(crate) prob: f64,
    pub(crate) end: usize,
    pub(crate) tag_id: u8,
}

impl RouteEntry {
    #[inline(always)]
    pub(crate) fn end(self) -> usize {
        self.end
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        self.tag_id
    }
}

/// Depth-1 (root) entry: 8 bytes.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct RootSlot {
    /// Bit 31: `IS_WORD`
    /// Bits 24..31: `tag_id` (0..127)
    /// Bits 0..16: `d1_id` (`0` = no children; `1..=5653` = has children)
    pub(crate) meta: u32,
    /// Index into `StaticDict::log_probs` / `freqs` (valid when `IS_WORD` is set).
    pub(crate) freq_id: u16,
    _pad: u16,
}

impl RootSlot {
    const EMPTY: Self = Self {
        meta: 0,
        freq_id: 0,
        _pad: 0,
    };

    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }

    #[inline(always)]
    pub(crate) fn d1_id(self) -> u32 {
        self.meta & 0xFFFF
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> 24) & 0x7F) as u8
    }
}

/// Depth-2 AoS slot: 12 bytes (`key`, `meta`, `freq_id`) — 1 cache line load per probe.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct D2Slot {
    /// `0` for empty slot; otherwise `(d1_id << 16) | c2`.
    pub(crate) key: u32,
    /// Bit 31: `IS_WORD`
    /// Bits 23..31: 8-bit filter for depth-3 children
    /// Bits 17..23: 6-bit `tag_id` (0..63)
    /// Bits 0..17: `d2_node` (`0` = leaf; `1..=104214` = index into `d3_offsets`)
    pub(crate) meta: u32,
    /// Index into `StaticDict::log_probs` / `freqs` (valid when `IS_WORD` is set).
    pub(crate) freq_id: u16,
    _pad: u16,
}

pub(crate) type D2Val = D2Slot;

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
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> 17) & 0x3F) as u8
    }

    #[inline(always)]
    pub(crate) fn filter_matches(self, ch: u16) -> bool {
        (self.meta & d2_filter_bit(ch)) != 0
    }
}

/// Depth-3+ AoS edge entry: 8 bytes (`meta`, `ch`, `freq_id`) so matching
/// a character and reading its value touch a single cache line.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct D3Val {
    /// Bit 31: `IS_WORD`
    /// Bits 24..31: 7-bit filter for next-level children
    /// Bits 18..24: 6-bit `tag_id` (0..63)
    /// Bits 0..18: `node_id` (`0` = leaf; `1..=195416` = index into `d3_offsets`)
    pub(crate) meta: u32,
    pub(crate) ch: u16,
    /// Index into `StaticDict::log_probs` / `freqs` (valid when `IS_WORD` is set).
    pub(crate) freq_id: u16,
}

impl D3Val {
    #[inline(always)]
    pub(crate) fn is_word(self) -> bool {
        (self.meta as i32) < 0
    }

    #[inline(always)]
    pub(crate) fn node_id(self) -> u32 {
        self.meta & 0x3_FFFF
    }

    #[inline(always)]
    pub(crate) fn tag_id(self) -> u8 {
        ((self.meta >> 18) & 0x3F) as u8
    }

    #[inline(always)]
    pub(crate) fn filter_matches(self, ch: u16) -> bool {
        (self.meta & d3_filter_bit(ch)) != 0
    }
}

#[inline(always)]
fn d2_filter_bit(ch: u16) -> u32 {
    let h = (ch as u32).wrapping_mul(0x9E37_79B1);
    1u32 << (23 + (h >> 29))
}

#[inline(always)]
fn d3_filter_bit(ch: u16) -> u32 {
    let h = (ch as u32).wrapping_mul(0x9E37_79B1);
    let bit = ((h >> 24) * 7) >> 8;
    1u32 << (24 + bit)
}

pub(crate) struct StaticDict {
    root_cjk: Box<[RootSlot; CJK_LEN]>,
    root_ascii: [RootSlot; 128],
    root_other: Vec<(u16, RootSlot)>,
    d2_bloom: Box<[u64; BLOOM_WORDS]>,
    d2_slots: Box<[D2Slot; D2_SLOTS]>,
    d3_offsets: Vec<u32>,
    d3_edges: Vec<D3Val>,
    /// Distinct `(ln(freq) - log_total)` values ordered descending by frequency so
    /// high-frequency entries stay hot in L1D.
    log_probs: Box<[f64]>,
    /// Exact integer frequencies corresponding to `log_probs`.
    freqs: Box<[u32]>,
    tags: Vec<Box<str>>,
    pub(crate) total: usize,
    pub(crate) log_total: f64,
    pub(crate) log1: f64,
    pub(crate) records_len: usize,
}

static DEFAULT_STATIC_DICT: OnceLock<Arc<StaticDict>> = OnceLock::new();

pub(crate) fn default_static_dict() -> &'static Arc<StaticDict> {
    DEFAULT_STATIC_DICT.get_or_init(|| Arc::new(StaticDict::from_dict_str(&crate::DEFAULT_DICT)))
}

#[inline(always)]
fn parse_usize_ascii(s: &str) -> usize {
    let mut val = 0usize;
    for &b in s.as_bytes() {
        val = val * 10 + (b - b'0') as usize;
    }
    val
}

impl StaticDict {
    pub(crate) fn from_dict_str(dict: &str) -> Self {
        let mut tags: Vec<Box<str>> = Vec::with_capacity(64);
        let mut tag_ids: FxHashMap<&str, u8> = FxHashMap::default();

        let mut entries: Vec<(&str, u32, u8)> = Vec::with_capacity(350_000);
        let mut total: usize = 0;

        for line in dict.lines() {
            let mut iter = line.split_ascii_whitespace();
            let Some(word) = iter.next() else { continue };
            let freq = iter.next().map_or(0, parse_usize_ascii);
            let tag = iter.next().unwrap_or("");
            let tag_id = if let Some(&id) = tag_ids.get(tag) {
                id
            } else {
                let id = tags.len() as u8;
                assert!((id as usize) < 63, "static dict supports up to 63 distinct tags");
                tags.push(tag.into());
                tag_ids.insert(tag, id);
                id
            };
            total += freq;
            entries.push((word, freq as u32, tag_id));
        }

        let log_total = (total as f64).ln();
        let log1 = 0.0f64 - log_total;
        let records_len = entries.len();
        // Sort entries descending by frequency so high-frequency bigrams claim
        // probe-distance-0 slots in `d2_slots` before rare bigrams, and so
        // distinct frequencies can be interned into L1D-hot `freq_id`s in one pass.
        entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));

        let mut root_cjk: Box<[RootSlot; CJK_LEN]> =
            vec![RootSlot::EMPTY; CJK_LEN].into_boxed_slice().try_into().unwrap();
        let mut root_ascii = [RootSlot::EMPTY; 128];
        let mut root_other_map: FxHashMap<u16, RootSlot> = FxHashMap::default();

        let mut d1_next_id: u32 = 1;
        let mut d2_bloom: Box<[u64; BLOOM_WORDS]> = vec![0u64; BLOOM_WORDS].into_boxed_slice().try_into().unwrap();
        let mut d2_slots: Box<[D2Slot; D2_SLOTS]> =
            vec![D2Slot::default(); D2_SLOTS].into_boxed_slice().try_into().unwrap();

        struct TempEdge {
            parent: u32,
            ch: u16,
            freq_id: u16,
            flags_and_tag: u32,
            child: u32,
        }

        let mut d2_node_next: u32 = 1;
        let mut temp_edges: Vec<TempEdge> = Vec::with_capacity(310_000);
        let mut d3_lookup: FxHashMap<u64, u32> = FxHashMap::with_capacity_and_hasher(320_000, Default::default());
        const HIGH_BIT: u32 = 1 << 20;
        let mut high_node_next: u32 = 0;

        let mut freqs: Vec<u32> = Vec::with_capacity(5_200);
        let mut log_probs: Vec<f64> = Vec::with_capacity(5_200);
        let mut prev_freq: Option<u32> = None;
        let mut freq_id: u16 = 0;

        let mut char_buf: Vec<u16> = Vec::with_capacity(32);

        for &(word, freq, tag_id) in &entries {
            if prev_freq != Some(freq) {
                assert!(
                    freqs.len() <= u16::MAX as usize,
                    "static dict supports up to {} distinct frequencies",
                    u16::MAX as usize + 1
                );
                freq_id = freqs.len() as u16;
                freqs.push(freq);
                log_probs.push((freq as f64).ln() - log_total);
                prev_freq = Some(freq);
            }
            char_buf.clear();
            for ch in word.chars() {
                assert!((ch as u32) < 0x1_0000, "unexpected non-BMP char in default dict");
                char_buf.push(ch as u16);
            }
            if char_buf.is_empty() {
                continue;
            }
            let c1 = char_buf[0];

            let r1: &mut RootSlot = if (CJK_MIN..=CJK_MAX).contains(&c1) {
                &mut root_cjk[(c1 - CJK_MIN) as usize]
            } else if c1 < 128 {
                &mut root_ascii[c1 as usize]
            } else {
                root_other_map.entry(c1).or_insert(RootSlot::EMPTY)
            };

            if char_buf.len() == 1 {
                r1.freq_id = freq_id;
                r1.meta = (r1.meta & 0xFFFF) | IS_WORD | ((tag_id as u32) << 24);
                continue;
            }

            let mut d1_id = r1.meta & 0xFFFF;
            if d1_id == 0 {
                d1_id = d1_next_id;
                assert!(d1_id < 0x1_0000, "too many depth-1 internal nodes");
                d1_next_id += 1;
                r1.meta |= d1_id;
            }

            let c2 = char_buf[1];
            let key2 = (d1_id << 16) | (c2 as u32);
            let h = (key2 as u64).wrapping_mul(HASH_MUL);
            let mut slot = d2_slot_from_hash(h);
            loop {
                let k = d2_slots[slot].key;
                if k == key2 {
                    break;
                }
                if k == 0 {
                    d2_slots[slot] = D2Slot {
                        key: key2,
                        meta: 0,
                        freq_id: 0,
                        _pad: 0,
                    };
                    d2_bloom[(h >> BLOOM_SHIFT) as usize] |= bloom_mask(h);
                    break;
                }
                slot = (slot + 1) & D2_MASK;
            }

            if char_buf.len() == 2 {
                d2_slots[slot].freq_id = freq_id;
                d2_slots[slot].meta = (d2_slots[slot].meta & !(0x3F << 17)) | IS_WORD | ((tag_id as u32) << 17);
                continue;
            }

            let c3 = char_buf[2];
            d2_slots[slot].meta |= d2_filter_bit(c3);
            let mut parent = d2_slots[slot].d2_node();
            if parent == 0 {
                parent = d2_node_next;
                assert!(parent < (1 << 17), "too many depth-2 internal nodes");
                d2_node_next += 1;
                d2_slots[slot].meta |= parent;
            }

            for idx in 2..char_buf.len() {
                let ch = char_buf[idx];
                let is_last = idx + 1 == char_buf.len();
                let map_key = ((parent as u64) << 16) | (ch as u64);
                let edge_idx = match d3_lookup.get(&map_key) {
                    Some(&ei) => ei as usize,
                    None => {
                        let ei = temp_edges.len();
                        temp_edges.push(TempEdge {
                            parent,
                            ch,
                            freq_id: 0,
                            flags_and_tag: 0,
                            child: 0,
                        });
                        d3_lookup.insert(map_key, ei as u32);
                        ei
                    }
                };

                if is_last {
                    temp_edges[edge_idx].freq_id = freq_id;
                    temp_edges[edge_idx].flags_and_tag =
                        (temp_edges[edge_idx].flags_and_tag & !(0x3F << 18)) | IS_WORD | ((tag_id as u32) << 18);
                } else {
                    let next_ch = char_buf[idx + 1];
                    temp_edges[edge_idx].flags_and_tag |= d3_filter_bit(next_ch);
                    let mut child = temp_edges[edge_idx].child;
                    if child == 0 {
                        child = HIGH_BIT | high_node_next;
                        high_node_next += 1;
                        temp_edges[edge_idx].child = child;
                    }
                    parent = child;
                }
            }
        }

        let n_d2_internal = d2_node_next;
        let total_internal = (n_d2_internal + high_node_next) as usize;
        assert!(
            total_internal < (1 << 18),
            "too many depth-2+ internal nodes: {total_internal}"
        );

        let remap = |id: u32| -> u32 {
            if id >= HIGH_BIT {
                n_d2_internal + (id - HIGH_BIT)
            } else {
                id
            }
        };

        let mut d3_offsets = vec![0u32; total_internal + 1];
        for e in &temp_edges {
            let p = remap(e.parent) as usize;
            d3_offsets[p + 1] += 1;
        }
        for i in 0..total_internal {
            d3_offsets[i + 1] += d3_offsets[i];
        }
        let m = d3_offsets[total_internal] as usize;
        let mut d3_edges = vec![D3Val::default(); m];
        let mut cursor = d3_offsets[..total_internal].to_vec();

        for e in &temp_edges {
            let p = remap(e.parent) as usize;
            let dst = cursor[p] as usize;
            cursor[p] += 1;
            let child = remap(e.child);
            d3_edges[dst] = D3Val {
                meta: e.flags_and_tag | child,
                ch: e.ch,
                freq_id: e.freq_id,
            };
        }

        for p in 1..total_internal {
            let start = d3_offsets[p] as usize;
            let end = d3_offsets[p + 1] as usize;
            if end - start > 1 {
                d3_edges[start..end].sort_unstable_by_key(|e| e.ch);
            }
        }

        let mut root_other: Vec<(u16, RootSlot)> = root_other_map.into_iter().collect();
        root_other.sort_unstable_by_key(|&(c, _)| c);

        StaticDict {
            root_cjk,
            root_ascii,
            root_other,
            d2_bloom,
            d2_slots,
            d3_offsets,
            d3_edges,
            log_probs: log_probs.into_boxed_slice(),
            freqs: freqs.into_boxed_slice(),
            tags,
            total,
            log_total,
            log1,
            records_len,
        }
    }

    #[inline(always)]
    fn log_prob(&self, freq_id: u16) -> f64 {
        // SAFETY: `freq_id` is assigned from `0..log_probs.len()` during construction.
        unsafe { *self.log_probs.get_unchecked(freq_id as usize) }
    }

    #[inline(always)]
    pub(crate) fn tag_str(&self, tag_id: u8) -> &str {
        &self.tags[tag_id as usize]
    }

    #[inline(never)]
    #[cold]
    fn root_other_lookup(&self, ch: u16) -> RootSlot {
        for &(c, slot) in &self.root_other {
            if c == ch {
                return slot;
            }
        }
        RootSlot::EMPTY
    }

    #[inline(always)]
    pub(crate) fn root_lookup(&self, ch: u16) -> RootSlot {
        let off = ch.wrapping_sub(CJK_MIN);
        if (off as usize) < CJK_LEN {
            unsafe { *self.root_cjk.get_unchecked(off as usize) }
        } else if ch < 128 {
            unsafe { *self.root_ascii.get_unchecked(ch as usize) }
        } else {
            self.root_other_lookup(ch)
        }
    }

    #[inline(always)]
    fn probe_d2_raw(&self, key2: u32, h: u64) -> Option<D2Slot> {
        let mut idx = d2_slot_from_hash(h);
        loop {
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
    pub(crate) fn lookup_d2_from_d1(&self, d1_id: u32, c2: u16) -> Option<D2Slot> {
        let key2 = (d1_id << 16) | (c2 as u32);
        let h = (key2 as u64).wrapping_mul(HASH_MUL);
        let bword = unsafe { *self.d2_bloom.get_unchecked((h >> BLOOM_SHIFT) as usize) };
        let bmask = bloom_mask(h);
        if (bword & bmask) != bmask {
            return None;
        }
        self.probe_d2_raw(key2, h)
    }

    #[inline(always)]
    pub(crate) fn lookup_d2(&self, c1: u16, c2: u16) -> Option<D2Slot> {
        let r1 = self.root_lookup(c1);
        let d1_id = r1.d1_id();
        if d1_id == 0 {
            return None;
        }
        self.lookup_d2_from_d1(d1_id, c2)
    }

    #[inline(always)]
    pub(crate) fn lookup_d3(&self, node_id: u32, ch: u16) -> Option<D3Val> {
        let id = node_id as usize;
        let start = unsafe { *self.d3_offsets.get_unchecked(id) } as usize;
        let end = unsafe { *self.d3_offsets.get_unchecked(id + 1) } as usize;
        let len = end - start;
        if len <= 8 {
            for i in start..end {
                let edge = unsafe { *self.d3_edges.get_unchecked(i) };
                if edge.ch >= ch {
                    return if edge.ch == ch { Some(edge) } else { None };
                }
            }
            None
        } else {
            let slice = unsafe { self.d3_edges.get_unchecked(start..end) };
            match slice.binary_search_by_key(&ch, |e| e.ch) {
                Ok(off) => Some(unsafe { *slice.get_unchecked(off) }),
                Err(_) => None,
            }
        }
    }

    #[inline]
    pub(crate) fn get_str(&self, word: &str) -> Option<(u16, u8)> {
        let mut chars = word.chars();
        let c1 = chars.next()?;
        if (c1 as u32) >= 0x1_0000 {
            return None;
        }
        let r1 = self.root_lookup(c1 as u16);
        let Some(c2) = chars.next() else {
            return r1.is_word().then_some((r1.freq_id, r1.tag_id()));
        };
        let d1_id = r1.d1_id();
        if d1_id == 0 || (c2 as u32) >= 0x1_0000 {
            return None;
        }
        let val2 = self.lookup_d2_from_d1(d1_id, c2 as u16)?;
        let Some(c3) = chars.next() else {
            return val2.is_word().then_some((val2.freq_id, val2.tag_id()));
        };
        let mut node = val2.d2_node();
        if node == 0 || (c3 as u32) >= 0x1_0000 || !val2.filter_matches(c3 as u16) {
            return None;
        }
        let mut val = self.lookup_d3(node, c3 as u16)?;
        for ch in chars {
            node = val.node_id();
            if node == 0 || (ch as u32) >= 0x1_0000 || !val.filter_matches(ch as u16) {
                return None;
            }
            val = self.lookup_d3(node, ch as u16)?;
        }
        val.is_word().then_some((val.freq_id, val.tag_id()))
    }

    #[inline]
    pub(crate) fn contains_u16(&self, chars: &[u16]) -> bool {
        if chars.is_empty() {
            return false;
        }
        let r1 = self.root_lookup(chars[0]);
        if chars.len() == 1 {
            return r1.is_word();
        }
        let d1_id = r1.d1_id();
        if d1_id == 0 {
            return false;
        }
        let Some(val2) = self.lookup_d2_from_d1(d1_id, chars[1]) else {
            return false;
        };
        if chars.len() == 2 {
            return val2.is_word();
        }
        let mut node = val2.d2_node();
        if node == 0 || !val2.filter_matches(chars[2]) {
            return false;
        }
        let Some(mut val) = self.lookup_d3(node, chars[2]) else {
            return false;
        };
        for &ch in &chars[3..] {
            node = val.node_id();
            if node == 0 || !val.filter_matches(ch) {
                return false;
            }
            let Some(next_val) = self.lookup_d3(node, ch) else {
                return false;
            };
            val = next_val;
        }
        val.is_word()
    }

    #[inline]
    pub(crate) fn get_word_freq(&self, word: &str, default: usize) -> usize {
        match self.get_str(word) {
            Some((freq_id, _)) => self.freqs[freq_id as usize] as usize,
            None => default,
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn walk_d3_plus_u16(
        &self,
        chars: &[u16],
        idx: usize,
        n: usize,
        mut node: u32,
        mut ch: u16,
        route: &[MaybeUninit<RouteEntry>],
        best_prob: &mut f64,
        best_end: &mut usize,
        best_tag: &mut u8,
    ) {
        let mut end = idx + 3;
        loop {
            let Some(val) = self.lookup_d3(node, ch) else {
                return;
            };
            if val.is_word() {
                // SAFETY: `end >= idx + 3 > idx`, so `route[end]` was already initialized in the backward DP.
                let p = self.log_prob(val.freq_id) + unsafe { route.get_unchecked(end).assume_init_ref().prob };
                if *best_end == 0 || p >= *best_prob {
                    *best_prob = p;
                    *best_end = end;
                    *best_tag = val.tag_id();
                }
            }
            if end >= n {
                return;
            }
            node = val.node_id();
            if node == 0 {
                return;
            }
            ch = unsafe { *chars.get_unchecked(end) };
            if !val.filter_matches(ch) {
                return;
            }
            end += 1;
        }
    }

    #[inline(always)]
    fn root_lookup_fast<const PURE_CJK: bool>(&self, ch: u16) -> RootSlot {
        if PURE_CJK {
            unsafe { *self.root_cjk.get_unchecked((ch - CJK_MIN) as usize) }
        } else {
            self.root_lookup(ch)
        }
    }

    /// Compute the optimal DP route over `chars` into `route[0..=chars.len()]`,
    /// returning the initialized slice.
    /// When `PURE_CJK` is true, every `c` in `chars` is guaranteed in `CJK_MIN..=CJK_MAX`.
    #[inline(always)]
    pub(crate) fn calc_route_u16_slice<'r, const PURE_CJK: bool>(
        &self,
        chars: &[u16],
        route: &'r mut [MaybeUninit<RouteEntry>],
    ) -> &'r [RouteEntry] {
        let n = chars.len();
        debug_assert!(route.len() > n);
        unsafe {
            route.get_unchecked_mut(n).write(RouteEntry {
                prob: 0.0,
                end: n,
                tag_id: NO_TAG,
            });
        }

        let log1 = self.log1;

        for idx in (0..n).rev() {
            let c1 = unsafe { *chars.get_unchecked(idx) };
            let r1 = self.root_lookup_fast::<PURE_CJK>(c1);

            // SAFETY: `idx + 1 <= n` was written in the previous iteration (or before the loop).
            let next_prob = unsafe { route.get_unchecked(idx + 1).assume_init_ref().prob };
            let (mut best_prob, mut best_end, mut best_tag) = if r1.is_word() {
                (self.log_prob(r1.freq_id) + next_prob, idx + 1, r1.tag_id())
            } else {
                // No dictionary match yet; `best_end == 0` marks unmatched so unknown 1-char
                // fallback only applies when no longer dictionary word starts at `idx`.
                (f64::NEG_INFINITY, 0, NO_TAG)
            };

            let d1_id = r1.d1_id();
            if d1_id != 0 && idx + 1 < n {
                let c2 = unsafe { *chars.get_unchecked(idx + 1) };
                if let Some(val2) = self.lookup_d2_from_d1(d1_id, c2) {
                    if val2.is_word() {
                        let p = self.log_prob(val2.freq_id)
                            + unsafe { route.get_unchecked(idx + 2).assume_init_ref().prob };
                        if best_end == 0 || p >= best_prob {
                            best_prob = p;
                            best_end = idx + 2;
                            best_tag = val2.tag_id();
                        }
                    }
                    let d2_node = val2.d2_node();
                    if d2_node != 0 && idx + 2 < n {
                        let c3 = unsafe { *chars.get_unchecked(idx + 2) };
                        if val2.filter_matches(c3) {
                            self.walk_d3_plus_u16(
                                chars,
                                idx,
                                n,
                                d2_node,
                                c3,
                                route,
                                &mut best_prob,
                                &mut best_end,
                                &mut best_tag,
                            );
                        }
                    }
                }
            }

            if best_end == 0 {
                best_prob = log1 + next_prob;
                best_end = idx + 1;
            }

            unsafe {
                route.get_unchecked_mut(idx).write(RouteEntry {
                    prob: best_prob,
                    end: best_end,
                    tag_id: best_tag,
                });
            }
        }

        // SAFETY: every entry in `route[0..=n]` has been initialized above.
        unsafe { std::slice::from_raw_parts(route.as_ptr() as *const RouteEntry, n + 1) }
    }

    pub(crate) fn calc_route_u16<'r>(
        &self,
        chars: &[u16],
        route: &'r mut Vec<MaybeUninit<RouteEntry>>,
    ) -> &'r [RouteEntry] {
        let n = chars.len();
        if n + 1 > route.len() {
            route.resize(n + 1, MaybeUninit::uninit());
        }
        self.calc_route_u16_slice::<false>(chars, &mut route[..=n])
    }

    #[inline(always)]
    pub(crate) fn for_each_prefix_u16<const PURE_CJK: bool>(&self, chars: &[u16], mut emit: impl FnMut(usize, usize)) {
        let n = chars.len();

        for pos in 0..n {
            let c1 = unsafe { *chars.get_unchecked(pos) };
            let r1 = self.root_lookup_fast::<PURE_CJK>(c1);

            if r1.is_word() {
                emit(pos, pos + 1);
            }
            let d1_id = r1.d1_id();
            if d1_id == 0 || pos + 1 >= n {
                continue;
            }
            let c2 = unsafe { *chars.get_unchecked(pos + 1) };
            let Some(val2) = self.lookup_d2_from_d1(d1_id, c2) else {
                continue;
            };
            if val2.is_word() {
                emit(pos, pos + 2);
            }
            let mut node = val2.d2_node();
            if node == 0 || pos + 2 >= n {
                continue;
            }
            let mut ch = unsafe { *chars.get_unchecked(pos + 2) };
            if !val2.filter_matches(ch) {
                continue;
            }
            let mut end = pos + 3;
            while let Some(val) = self.lookup_d3(node, ch) {
                if val.is_word() {
                    emit(pos, end);
                }
                if end >= n {
                    break;
                }
                node = val.node_id();
                if node == 0 {
                    break;
                }
                ch = unsafe { *chars.get_unchecked(end) };
                if !val.filter_matches(ch) {
                    break;
                }
                end += 1;
            }
        }
    }
}
