#![cfg(feature = "default-dict")]

use std::cell::RefCell;
use std::sync::OnceLock;

use crate::FxHashMap;

const MIN_FLOAT: f32 = -1.0e20;
const NUM_POS: usize = 4; // B=0, M=1, E=2, S=3
const NUM_TAGS: usize = 64;
const NUM_STATES: usize = NUM_POS * NUM_TAGS;
const HALF_STATES: usize = NUM_STATES / 2;

/// Positions that may precede each position: B after {E, S}, M and E after
/// {B, M}, S after {E, S}. The transition table only ever contains these pairs,
/// so restricting the search to them is exact and halves the inner loop.
const PREV_POS: [[usize; 2]; NUM_POS] = [[2, 3], [0, 1], [0, 1], [2, 3]];

#[inline(always)]
fn state_pos(idx: usize) -> usize {
    idx / NUM_TAGS
}

#[inline(always)]
fn state_tag(idx: usize) -> usize {
    idx % NUM_TAGS
}

/// Candidate states of one character, with the emission log-prob of each,
/// as a range of `PossegData::states`.
///
/// States are sorted ascending, so they are grouped by position;
/// `start + bounds_end[p - 1]..start + bounds_end[p]` (with `bounds_end[-1] == 0`)
/// is the range of states with position `p`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CharStates {
    start: u32,
    /// Cumulative end offsets for positions 0, 1, 2, 3 (start of position 0 is always 0).
    bounds_end: [u16; NUM_POS],
}

/// Characters with a direct row index.
const CHAR_INDEX_LEN: usize = 0x1_0000;

#[repr(C, align(4))]
struct AlignedBytes<const N: usize>([u8; N]);

const POSSEG_RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/posseg.bin"));
static POSSEG_ALIGNED: AlignedBytes<{ POSSEG_RAW.len() }> =
    AlignedBytes(*include_bytes!(concat!(env!("OUT_DIR"), "/posseg.bin")));

#[cfg(target_endian = "little")]
type StartSlice = &'static [f32; NUM_STATES];
#[cfg(not(target_endian = "little"))]
type StartSlice = [f32; NUM_STATES];

#[cfg(target_endian = "little")]
type TransTable = &'static [[f32; HALF_STATES]; NUM_STATES];
#[cfg(not(target_endian = "little"))]
type TransTable = Box<[[f32; HALF_STATES]; NUM_STATES]>;

#[cfg(target_endian = "little")]
type EmitsSlice = &'static [f32];
#[cfg(not(target_endian = "little"))]
type EmitsSlice = Vec<f32>;

#[cfg(target_endian = "little")]
type CharIndexTable = &'static [u16; CHAR_INDEX_LEN];
#[cfg(not(target_endian = "little"))]
type CharIndexTable = Box<[u16; CHAR_INDEX_LEN]>;

#[cfg(target_endian = "little")]
type RowsSlice = &'static [CharStates];
#[cfg(not(target_endian = "little"))]
type RowsSlice = Vec<CharStates>;

pub(crate) struct PossegData {
    tags: [&'static str; NUM_TAGS],
    start_prob: StartSlice,
    /// Half-width 256×128 transition matrix, transposed: `trans_prob[to][from & 127]`
    /// is the log-prob (`PREV_POS` restricts `from` to `{E,S}` = `128..256` for
    /// `{B,S}` and `{B,M}` = `0..128` for `{M,E}`).
    trans_prob: TransTable,
    /// Per character: the states it can take, each paired with its emission
    /// log-prob, so the Viterbi pass does a single lookup per character.
    states: &'static [u8],
    emits: EmitsSlice,
    /// Row of each BMP character, an index into `rows`; 0 is the empty row,
    /// for characters the model has never seen.
    char_index: CharIndexTable,
    rows: RowsSlice,
}

static POSSEG: OnceLock<PossegData> = OnceLock::new();

pub(crate) fn posseg_data() -> &'static PossegData {
    POSSEG.get_or_init(load_posseg_data)
}

#[inline(always)]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline(always)]
fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Build the runtime POS model from the precompiled binary blob, bypassing the cache.
pub(crate) fn load_posseg_data() -> PossegData {
    let bytes: &'static [u8] = &POSSEG_ALIGNED.0;
    let n_rows = read_u32(bytes, 0) as usize;
    let n_pairs = read_u32(bytes, 4) as usize;
    let tags_len = read_u32(bytes, 8) as usize;

    let mut off = 16;

    // 1. start_prob: [f32; 256]
    let start_bytes = &bytes[off..off + NUM_STATES * 4];
    #[cfg(target_endian = "little")]
    let start_prob: &'static [f32; NUM_STATES] = {
        // SAFETY: `POSSEG_ALIGNED` is 4-byte aligned, `off` is a multiple of 4,
        // and `start_bytes.len() == NUM_STATES * 4`.
        unsafe { &*(start_bytes.as_ptr() as *const [f32; NUM_STATES]) }
    };
    #[cfg(not(target_endian = "little"))]
    let start_prob: [f32; NUM_STATES] = {
        let mut arr = [MIN_FLOAT; NUM_STATES];
        for (dst, chunk) in arr.iter_mut().zip(start_bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        arr
    };
    off += NUM_STATES * 4;

    // 2. trans_prob: [[f32; 128]; 256]
    let trans_bytes = &bytes[off..off + NUM_STATES * HALF_STATES * 4];
    #[cfg(target_endian = "little")]
    let trans_prob: &'static [[f32; HALF_STATES]; NUM_STATES] = {
        // SAFETY: `POSSEG_ALIGNED` is 4-byte aligned, `off` is a multiple of 4,
        // and `trans_bytes.len() == NUM_STATES * HALF_STATES * 4`.
        unsafe { &*(trans_bytes.as_ptr() as *const [[f32; HALF_STATES]; NUM_STATES]) }
    };
    #[cfg(not(target_endian = "little"))]
    let trans_prob: Box<[[f32; HALF_STATES]; NUM_STATES]> = {
        let mut tbl: Box<[[f32; HALF_STATES]; NUM_STATES]> = vec![[MIN_FLOAT; HALF_STATES]; NUM_STATES]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        for (i, c) in trans_bytes.chunks_exact(4).enumerate() {
            tbl[i / HALF_STATES][i % HALF_STATES] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        tbl
    };
    off += NUM_STATES * HALF_STATES * 4;

    // 3. emits_flat: [f32; n_pairs]
    let emits_bytes = &bytes[off..off + n_pairs * 4];
    #[cfg(target_endian = "little")]
    let emits: &'static [f32] = {
        // SAFETY: `POSSEG_ALIGNED` is 4-byte aligned, `off` is a multiple of 4,
        // and `emits_bytes.len() == n_pairs * 4`.
        unsafe { std::slice::from_raw_parts(emits_bytes.as_ptr() as *const f32, n_pairs) }
    };
    #[cfg(not(target_endian = "little"))]
    let emits: Vec<f32> = emits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    off += n_pairs * 4;

    // 4. rows_meta: [CharStates; n_rows] (12 bytes each, 4-byte aligned)
    let rows_bytes = &bytes[off..off + n_rows * 12];
    #[cfg(target_endian = "little")]
    let rows: &'static [CharStates] = {
        const { assert!(std::mem::size_of::<CharStates>() == 12 && std::mem::align_of::<CharStates>() == 4) };
        // SAFETY: `POSSEG_ALIGNED` is 4-byte aligned, `off` is a multiple of 4,
        // and `CharStates` is `#[repr(C)]` with size 12 and alignment 4.
        unsafe { std::slice::from_raw_parts(rows_bytes.as_ptr() as *const CharStates, n_rows) }
    };
    #[cfg(not(target_endian = "little"))]
    let rows: Vec<CharStates> = rows_bytes
        .chunks_exact(12)
        .map(|c| CharStates {
            start: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            bounds_end: [
                u16::from_le_bytes([c[4], c[5]]),
                u16::from_le_bytes([c[6], c[7]]),
                u16::from_le_bytes([c[8], c[9]]),
                u16::from_le_bytes([c[10], c[11]]),
            ],
        })
        .collect();
    off += n_rows * 12;

    // 5. char_index: [u16; 65536]
    let char_index_bytes = &bytes[off..off + CHAR_INDEX_LEN * 2];
    #[cfg(target_endian = "little")]
    let char_index: &'static [u16; CHAR_INDEX_LEN] = {
        // SAFETY: `POSSEG_ALIGNED` is 4-byte aligned (thus 2-byte aligned), `off` is
        // a multiple of 4, and `char_index_bytes.len() == CHAR_INDEX_LEN * 2`.
        unsafe { &*(char_index_bytes.as_ptr() as *const [u16; CHAR_INDEX_LEN]) }
    };
    #[cfg(not(target_endian = "little"))]
    let char_index: Box<[u16; CHAR_INDEX_LEN]> = {
        let mut idx: Box<[u16; CHAR_INDEX_LEN]> = vec![0u16; CHAR_INDEX_LEN].into_boxed_slice().try_into().unwrap();
        for (dst, c) in idx.iter_mut().zip(char_index_bytes.chunks_exact(2)) {
            *dst = u16::from_le_bytes([c[0], c[1]]);
        }
        idx
    };
    off += CHAR_INDEX_LEN * 2;

    // 6. states_flat: [u8; n_pairs]
    let states: &'static [u8] = &bytes[off..off + n_pairs];
    off += align4(n_pairs);

    // 7. tags: 64 length-prefixed UTF-8 strings
    let tags_bytes = &bytes[off..off + tags_len];
    let mut tags = [""; NUM_TAGS];
    let mut cursor = 0;
    for slot in &mut tags {
        let len = tags_bytes[cursor] as usize;
        cursor += 1;
        // SAFETY: `build.rs` writes valid UTF-8 slices from `posseg.txt`.
        *slot = unsafe { std::str::from_utf8_unchecked(&tags_bytes[cursor..cursor + len]) };
        cursor += len;
    }

    PossegData {
        tags,
        start_prob,
        trans_prob,
        states,
        emits,
        char_index,
        rows,
    }
}

impl PossegData {
    /// The candidate states of `ch`, with their emission log-probs.
    #[inline(always)]
    fn char_states(&self, ch: char) -> CharStates {
        let row = if (ch as usize) < CHAR_INDEX_LEN {
            self.char_index[ch as usize]
        } else {
            0
        };
        self.rows[row as usize]
    }

    /// All states of a row, each with its emission log-prob.
    #[inline(always)]
    fn all(&self, row: CharStates) -> (&[u8], &[f32]) {
        let start = row.start as usize;
        let end = start + row.bounds_end[NUM_POS - 1] as usize;
        (&self.states[start..end], &self.emits[start..end])
    }

    /// The states of a row with position `pos`, each with its emission log-prob.
    #[inline(always)]
    fn with_pos(&self, row: CharStates, pos: usize) -> (&[u8], &[f32]) {
        let b_start = if pos == 0 { 0 } else { row.bounds_end[pos - 1] as usize };
        let b_end = row.bounds_end[pos] as usize;
        let start = row.start as usize + b_start;
        let end = row.start as usize + b_end;
        (&self.states[start..end], &self.emits[start..end])
    }

    #[inline(always)]
    fn tag_str(&self, tag_idx: usize) -> &'static str {
        self.tags[tag_idx]
    }
}

/// Reusable Viterbi buffers, so tagging a short OOV word allocates nothing.
#[derive(Default)]
struct Scratch {
    chars: Vec<(usize, char)>,
    /// Backpointers, `c_len × NUM_STATES`.
    prev: Vec<u8>,
    path: Vec<u8>,
    /// States reachable at the previous step, with their scores.
    live: Vec<(u8, f32)>,
    next_live: Vec<(u8, f32)>,
}

impl Scratch {
    fn release_if_huge(&mut self) {
        crate::release_if_huge(&mut self.chars, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.prev, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.path, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.live, crate::SCRATCH_BUDGET);
        crate::release_if_huge(&mut self.next_live, crate::SCRATCH_BUDGET);
    }
}

/// Position-group boundaries of a state list sorted ascending by state.
#[inline]
fn pos_bounds(states: &[(u8, f32)]) -> [u16; NUM_POS + 1] {
    let mut bounds = [0u16; NUM_POS + 1];
    for pos in 0..NUM_POS {
        bounds[pos + 1] = states.partition_point(|&(s, _)| state_pos(s as usize) <= pos) as u16;
    }
    bounds
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// A word span decoded from the best state path: byte range and tag.
type Span<'a> = (usize, usize, &'a str);

/// Runs Viterbi over `chars` and feeds each decoded span to `emit`, in order.
fn viterbi_posseg(data: &PossegData, scratch: &mut Scratch, mut emit: impl FnMut(Span<'static>)) {
    let chars = &scratch.chars;
    let c_len = chars.len();
    if c_len == 0 {
        return;
    }

    let str_end = chars[c_len - 1].0 + chars[c_len - 1].1.len_utf8();

    // Single character: just pick the best S state
    if c_len == 1 {
        let ch = chars[0].1;
        let mut best: Option<(f32, u8)> = None;
        let (st, ems) = data.with_pos(data.char_states(ch), 3);
        for (&s, &em) in st.iter().zip(ems) {
            let prob = data.start_prob[s as usize] + em;
            if prob > MIN_FLOAT && best.is_none_or(|(bp, _)| prob >= bp) {
                best = Some((prob, s));
            }
        }
        let tag = match best {
            Some((_, s)) => data.tag_str(state_tag(s as usize)),
            None => "x",
        };
        emit((chars[0].0, str_end, tag));
        return;
    }

    let live = &mut scratch.live;
    let next_live = &mut scratch.next_live;
    live.clear();

    // Initialize t=0
    let first_ch = chars[0].1;
    let (st, ems) = data.all(data.char_states(first_ch));
    for (&s, &em) in st.iter().zip(ems) {
        let prob = data.start_prob[s as usize] + em;
        if prob > MIN_FLOAT {
            live.push((s, prob));
        }
    }
    if live.is_empty() {
        emit((chars[0].0, str_end, "x"));
        return;
    }
    let mut bounds = pos_bounds(live);

    let prev = &mut scratch.prev;
    if prev.len() < c_len * NUM_STATES {
        prev.resize(c_len * NUM_STATES, 0);
    }

    // Recurse
    for t in 1..c_len {
        let ch = chars[t].1;
        let cur_states = data.char_states(ch);
        next_live.clear();

        let (st, ems) = data.all(cur_states);
        for (&s, &em) in st.iter().zip(ems) {
            let si = s as usize;
            let trans_from = &data.trans_prob[si];
            let mut best_prob = MIN_FLOAT;
            let mut best_prev = 0u8;

            for &pp in &PREV_POS[state_pos(si)] {
                for &(ps, pv) in &live[bounds[pp] as usize..bounds[pp + 1] as usize] {
                    let tp = trans_from[(ps as usize) & (HALF_STATES - 1)];
                    if tp <= MIN_FLOAT {
                        continue;
                    }
                    let prob = pv + tp + em;
                    if prob > best_prob {
                        best_prob = prob;
                        best_prev = ps;
                    }
                }
            }

            if best_prob > MIN_FLOAT {
                prev[t * NUM_STATES + si] = best_prev;
                next_live.push((s, best_prob));
            }
        }

        std::mem::swap(live, next_live);
        if live.is_empty() {
            emit((chars[0].0, str_end, "x"));
            return;
        }
        bounds = pos_bounds(live);
    }

    // Terminate: find best E or S state at the last timestep
    let last_t = c_len - 1;
    let mut best_prob = MIN_FLOAT;
    let mut best_state = u16::MAX;
    for pos in [2, 3] {
        for &(s, score) in &live[bounds[pos] as usize..bounds[pos + 1] as usize] {
            if score > best_prob {
                best_prob = score;
                best_state = s as u16;
            }
        }
    }

    if best_state == u16::MAX || best_prob <= MIN_FLOAT {
        emit((chars[0].0, str_end, "x"));
        return;
    }

    // Traceback
    let path = &mut scratch.path;
    path.clear();
    path.resize(c_len, 0);
    path[last_t] = best_state as u8;
    for t in (1..c_len).rev() {
        let backptr = prev[t * NUM_STATES + path[t] as usize];
        path[t - 1] = backptr;
    }

    // Decode word boundaries
    let mut word_start = chars[0].0;
    let mut last_end = None;

    for t in 0..c_len {
        let s = path[t] as usize;
        let pos = state_pos(s);
        match pos {
            0 => {
                word_start = chars[t].0;
            }
            1 => {}
            2 => {
                let byte_end = if t + 1 < c_len { chars[t + 1].0 } else { str_end };
                let tag = data.tag_str(state_tag(s));
                emit((word_start, byte_end, tag));
                last_end = Some(byte_end);
            }
            3 => {
                let byte_end = if t + 1 < c_len { chars[t + 1].0 } else { str_end };
                let tag = data.tag_str(state_tag(s));
                emit((chars[t].0, byte_end, tag));
                last_end = Some(byte_end);
            }
            _ => unreachable!(),
        }
    }

    match last_end {
        None => emit((chars[0].0, str_end, "x")),
        Some(byte_end) if byte_end < str_end => emit((byte_end, str_end, "x")),
        Some(_) => {}
    }
}

/// Segment and POS-tag a Chinese character string using the compound HMM.
#[cfg(test)]
fn cut_with_pos(sentence: &str) -> Vec<(&str, &'static str)> {
    let mut spans = Vec::new();
    for_each_span(sentence, |(start, end, tag)| spans.push((&sentence[start..end], tag)));
    spans
}

/// Runs the compound HMM over `text` on this thread's scratch and feeds
/// each decoded span to `emit`, in order.
fn for_each_span(text: &str, emit: impl FnMut(Span<'static>)) {
    let data = posseg_data();
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        scratch.chars.clear();
        scratch.chars.extend(text.char_indices());
        viterbi_posseg(data, &mut scratch, emit);
        scratch.release_if_huge();
    });
}

/// The tag for an OOV word: the tag of the longest span the compound HMM
/// finds in it (the last such span on ties), or `"x"` for an empty word.
pub(crate) fn guess_tag(word: &str) -> &'static str {
    const MAX_CACHED_LEN: usize = 32;
    const MAX_CACHED_WORDS: usize = 8192;

    if word.len() > MAX_CACHED_LEN {
        return guess_tag_uncached(word);
    }
    TAG_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(&tag) = cache.get(word) {
            return tag;
        }
        let tag = guess_tag_uncached(word);
        if cache.len() >= MAX_CACHED_WORDS {
            cache.clear();
        }
        cache.insert(word.into(), tag);
        tag
    })
}

thread_local! {
    static TAG_CACHE: RefCell<FxHashMap<Box<str>, &'static str>> = RefCell::new(FxHashMap::default());
}

fn guess_tag_uncached(word: &str) -> &'static str {
    let mut best: Option<(usize, &'static str)> = None;
    for_each_span(word, |(start, end, tag)| {
        let len = end - start;
        if best.is_none_or(|(best_len, _)| len >= best_len) {
            best = Some((len, tag));
        }
    });
    best.map_or("x", |(_, tag)| tag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use expect_test::expect;

    #[test]
    fn test_posseg_basic() {
        let results = cut_with_pos("我来到北京清华大学");
        let formatted: Vec<String> = results.iter().map(|(w, t)| format!("{}/{}", w, t)).collect();
        expect![[r#"["我/r", "来/v", "到/v", "北京/ns", "清华大学/nt"]"#]].assert_eq(&format!("{:?}", formatted));
    }

    #[test]
    fn test_posseg_person_name() {
        let results = cut_with_pos("小明硕士毕业于中国科学院计算所");
        let formatted: Vec<String> = results.iter().map(|(w, t)| format!("{}/{}", w, t)).collect();
        expect![[r#"["小明/nr", "硕士/n", "毕业/n", "于/p", "中国科学院/nt", "计算/v", "所/u"]"#]]
            .assert_eq(&format!("{:?}", formatted));
    }

    #[test]
    fn test_posseg_single_char() {
        let results = cut_with_pos("我");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "我");
        assert_eq!(results[0].1, "r"); // pronoun
    }

    #[test]
    fn test_posseg_oov_name() {
        let results = cut_with_pos("张尧");
        let formatted: Vec<String> = results.iter().map(|(w, t)| format!("{}/{}", w, t)).collect();
        assert!(
            results.iter().any(|(_, t)| *t == "nr"),
            "Expected person name tag for 张尧, got: {:?}",
            formatted
        );
    }

    #[test]
    fn test_posseg_empty() {
        let results = cut_with_pos("");
        assert!(results.is_empty());
    }

    #[test]
    fn test_guess_tag_matches_longest_span() {
        for word in [
            "张尧",
            "小明硕士毕业于中国科学院计算所",
            "云计算",
            "我",
            "创新办",
            "龘齉",
        ] {
            let spans = cut_with_pos(word);
            let expected = spans.iter().max_by_key(|(w, _)| w.len()).map_or("x", |(_, t)| t);
            assert_eq!(guess_tag(word), expected, "{word}");
        }
    }
}
