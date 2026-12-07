//! Shared binary layout and state-encoding constants for `posseg.bin`.
//!
//! Included by both `build.rs` (writer) and `src/posseg.rs` (reader) so both
//! sides share one source of truth for dimensions, magic number, and invariants.
//!
//! # Binary Layout (`POS2`, target-native endianness, 4-byte aligned sections)
//!
//! 1. Header: `[row_offsets_len: u32, pairs_len: u32, tags_len: u32, POSSEG_MAGIC: u32]`
//! 2. `start_prob`: `[f32; NUM_STATES]`
//! 3. `trans_prob`: `[[f32; HALF_STATES]; NUM_STATES]`
//!    Half-width transposed transition matrix: `trans_prob[to][from & 127]`.
//!    This is lossless because `{B, S}` only follow `{E, S}` (`128..256`) and
//!    `{M, E}` only follow `{B, M}` (`0..128`), enforced at build time.
//! 4. `emits`: `[f32; pairs_len]`
//! 5. `row_offsets`: `[u32; row_offsets_len]` (CSR offsets; row 0 is empty)
//! 6. `char_index`: `[u16; CHAR_INDEX_LEN]` (BMP codepoint -> row index)
//! 7. `states`: `[u8; pairs_len]` (padded to 4 bytes). Within every character's
//!    row, states MUST be sorted ascending so positions group cleanly as
//!    `B < M < E < S` for `pos_bounds`.
//! 8. `tags_buf`: `[u8; tags_len]` (length-prefixed UTF-8 tags, padded to 4 bytes).

#![allow(dead_code)]

pub(crate) const NUM_POS: usize = 4;
pub(crate) const POS_B: usize = 0;
pub(crate) const POS_M: usize = 1;
pub(crate) const POS_E: usize = 2;
pub(crate) const POS_S: usize = 3;

pub(crate) const NUM_TAGS: usize = 64;
pub(crate) const NUM_STATES: usize = NUM_POS * NUM_TAGS;
pub(crate) const HALF_STATES: usize = NUM_STATES / 2;
pub(crate) const CHAR_INDEX_LEN: usize = 0x1_0000;
pub(crate) const MIN_FLOAT: f32 = -1.0e20;
pub(crate) const POSSEG_MAGIC: u32 = 0x504F_5332; // "POS2"

/// Valid predecessor position classes for each position:
/// `B` and `S` only follow `{E, S}`; `M` and `E` only follow `{B, M}`.
pub(crate) const PREV_POS: [[usize; 2]; NUM_POS] = [[POS_E, POS_S], [POS_B, POS_M], [POS_B, POS_M], [POS_E, POS_S]];

#[inline(always)]
pub(crate) const fn state_pos(state: usize) -> usize {
    state / NUM_TAGS
}

#[inline(always)]
pub(crate) const fn state_tag(state: usize) -> usize {
    state % NUM_TAGS
}

#[inline(always)]
pub(crate) const fn half_state_index(from_state: usize) -> usize {
    from_state & (HALF_STATES - 1)
}

#[inline(always)]
pub(crate) const fn is_valid_pos_transition(from_pos: usize, to_pos: usize) -> bool {
    match to_pos {
        POS_B | POS_S => from_pos == POS_E || from_pos == POS_S,
        POS_M | POS_E => from_pos == POS_B || from_pos == POS_M,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pos_transition_rules_match_prev_pos() {
        for (to_pos, allowed) in PREV_POS.iter().enumerate() {
            for from_pos in 0..NUM_POS {
                assert_eq!(
                    is_valid_pos_transition(from_pos, to_pos),
                    allowed.contains(&from_pos),
                    "mismatch for {from_pos} -> {to_pos}"
                );
            }
        }
        assert!(!is_valid_pos_transition(POS_B, NUM_POS));
    }
}
