#![cfg(feature = "default-dict")]

use std::cell::Cell;
use std::sync::OnceLock;

use crate::FxHashMap;
use crate::posseg_format::{
    CHAR_INDEX_LEN, HALF_STATES, MIN_FLOAT, NUM_POS, NUM_STATES, NUM_TAGS, POS_B, POS_E, POS_S, POSSEG_MAGIC, PREV_POS,
    half_state_index, state_pos, state_tag,
};
use crate::scratch::{Pooled, ScratchBuf, release_if_huge};

#[repr(C, align(4))]
struct AlignedBytes<const N: usize>([u8; N]);

static POSSEG_ALIGNED: AlignedBytes<{ include_bytes!(concat!(env!("OUT_DIR"), "/posseg.bin")).len() }> =
    AlignedBytes(*include_bytes!(concat!(env!("OUT_DIR"), "/posseg.bin")));

pub(crate) struct PossegData {
    tags: [&'static str; NUM_TAGS],
    start_prob: &'static [f32; NUM_STATES],
    trans_prob: &'static [[f32; HALF_STATES]; NUM_STATES],
    states: &'static [u8],
    emits: &'static [f32],
    char_index: &'static [u16; CHAR_INDEX_LEN],
    row_offsets: &'static [u32],
}

static POSSEG: OnceLock<PossegData> = OnceLock::new();

/// Reinterpret `len` elements of `T` from 4-byte aligned `bytes[*off..]` and advance `*off` (padded to 4).
///
/// # Safety
/// `bytes.as_ptr()` and `*off` must be 4-byte aligned, `align_of::<T>() <= 4`,
/// and the slice must hold valid native-endian `T`s.
#[inline(always)]
unsafe fn take_slice<T>(bytes: &'static [u8], off: &mut usize, len: usize) -> &'static [T] {
    let byte_len = len * std::mem::size_of::<T>();
    let ptr = bytes[*off..*off + byte_len].as_ptr() as *const T;
    *off += (byte_len + 3) & !3;
    // SAFETY: caller upholds alignment and validity; range was bounds-checked above.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

pub(crate) fn load_posseg_data() -> PossegData {
    let bytes: &'static [u8] = &POSSEG_ALIGNED.0;
    let mut off = 0usize;

    // SAFETY: `build.rs` writes 4-byte aligned target-native-endian sections matching `POSSEG_MAGIC`.
    let hdr = unsafe { take_slice::<u32>(bytes, &mut off, 4) };
    let n_offs = hdr[0] as usize;
    let n_pairs = hdr[1] as usize;
    let tags_len = hdr[2] as usize;
    assert_eq!(hdr[3], POSSEG_MAGIC, "posseg.bin format/endianness mismatch");

    // SAFETY: each section has align <= 4 and exact target-native layout verified by `POSSEG_MAGIC`.
    let (start_prob, trans_prob, emits, row_offsets, char_index, states) = unsafe {
        (
            take_slice::<f32>(bytes, &mut off, NUM_STATES).try_into().unwrap(),
            take_slice::<[f32; HALF_STATES]>(bytes, &mut off, NUM_STATES)
                .try_into()
                .unwrap(),
            take_slice::<f32>(bytes, &mut off, n_pairs),
            take_slice::<u32>(bytes, &mut off, n_offs),
            take_slice::<u16>(bytes, &mut off, CHAR_INDEX_LEN).try_into().unwrap(),
            take_slice::<u8>(bytes, &mut off, n_pairs),
        )
    };

    let tags_bytes = &bytes[off..off + tags_len];
    off += (tags_len + 3) & !3;
    assert_eq!(off, bytes.len(), "unexpected trailing bytes in posseg.bin");

    let mut tags = [""; NUM_TAGS];
    let mut cursor = 0usize;
    for slot in &mut tags {
        let len = tags_bytes[cursor] as usize;
        cursor += 1;
        // SAFETY: `build.rs` builds `posseg.bin` from UTF-8 `posseg.txt` and validates `POSSEG_MAGIC`.
        *slot = unsafe { std::str::from_utf8_unchecked(&tags_bytes[cursor..cursor + len]) };
        cursor += len;
    }
    assert_eq!(cursor, tags_bytes.len(), "corrupt tag table in posseg.bin");

    PossegData {
        tags,
        start_prob,
        trans_prob,
        states,
        emits,
        char_index,
        row_offsets,
    }
}

impl PossegData {
    #[inline(always)]
    fn states_for(&self, ch: char) -> (&[u8], &[f32]) {
        let ri = self.char_index.get(ch as usize).copied().unwrap_or(0) as usize;
        let start = self.row_offsets[ri] as usize;
        let end = self.row_offsets[ri + 1] as usize;
        (&self.states[start..end], &self.emits[start..end])
    }
}

#[derive(Default)]
struct TlsState {
    chars: Vec<(usize, char)>,
    prev: Vec<u8>,
    path: Vec<u8>,
    live: Vec<(u8, f32)>,
    next_live: Vec<(u8, f32)>,
    cache: FxHashMap<Box<str>, &'static str>,
}

impl ScratchBuf for TlsState {
    fn trim(&mut self, max_bytes: usize) {
        release_if_huge(&mut self.chars, max_bytes);
        release_if_huge(&mut self.prev, max_bytes);
        release_if_huge(&mut self.path, max_bytes);
        release_if_huge(&mut self.live, max_bytes);
        release_if_huge(&mut self.next_live, max_bytes);
    }
}

/// Partition sorted `states` into `[B, M, E, S]` sub-ranges.
///
/// Relies on `build.rs` emitting each character's candidate states in ascending order.
fn pos_bounds(states: &[(u8, f32)]) -> [u16; NUM_POS + 1] {
    let mut bounds = [0u16; NUM_POS + 1];
    for p in 0..NUM_POS {
        bounds[p + 1] = states.partition_point(|&(s, _)| state_pos(s as usize) <= p) as u16;
    }
    bounds
}

thread_local! {
    static TLS: Cell<Option<Box<TlsState>>> = const { Cell::new(None) };
}

fn viterbi_posseg(data: &PossegData, sc: &mut TlsState, mut emit: impl FnMut((usize, usize, &'static str))) {
    let c_len = sc.chars.len();
    if c_len == 0 {
        return;
    }
    let str_end = sc.chars[c_len - 1].0 + sc.chars[c_len - 1].1.len_utf8();
    sc.live.clear();
    let (st, ems) = data.states_for(sc.chars[0].1);
    for (&s, &em) in st.iter().zip(ems) {
        let p = data.start_prob[s as usize] + em;
        if p > MIN_FLOAT {
            sc.live.push((s, p));
        }
    }
    if sc.live.is_empty() {
        return emit((sc.chars[0].0, str_end, "x"));
    }
    let mut bounds = pos_bounds(&sc.live);
    sc.prev
        .resize(sc.prev.len().max(c_len.checked_mul(NUM_STATES).unwrap()), 0);

    for t in 1..c_len {
        sc.next_live.clear();
        let (st, ems) = data.states_for(sc.chars[t].1);
        for (&s, &em) in st.iter().zip(ems) {
            let si = s as usize;
            let trans_from = &data.trans_prob[si];
            let mut best_prob = MIN_FLOAT;
            let mut best_prev = 0u8;
            for &pp in &PREV_POS[state_pos(si)] {
                for &(ps, pv) in &sc.live[bounds[pp] as usize..bounds[pp + 1] as usize] {
                    let tp = trans_from[half_state_index(ps as usize)];
                    if tp > MIN_FLOAT && pv + tp + em > best_prob {
                        best_prob = pv + tp + em;
                        best_prev = ps;
                    }
                }
            }
            if best_prob > MIN_FLOAT {
                sc.prev[t * NUM_STATES + si] = best_prev;
                sc.next_live.push((s, best_prob));
            }
        }
        std::mem::swap(&mut sc.live, &mut sc.next_live);
        if sc.live.is_empty() {
            return emit((sc.chars[0].0, str_end, "x"));
        }
        bounds = pos_bounds(&sc.live);
    }

    // Valid final positions are `E` and `S` (`bounds[POS_E]..bounds[POS_S + 1]`).
    // `.rev()` makes `max_by` (which keeps the last equal element) break ties
    // toward the lower state index, matching strict `>` left-to-right scanning.
    let Some(best_state) = sc.live[bounds[POS_E] as usize..bounds[POS_S + 1] as usize]
        .iter()
        .rev()
        .copied()
        .filter(|&(_, score)| score > MIN_FLOAT)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(s, _)| s)
    else {
        return emit((sc.chars[0].0, str_end, "x"));
    };

    sc.path.resize(c_len, 0);
    sc.path[c_len - 1] = best_state;
    for t in (1..c_len).rev() {
        sc.path[t - 1] = sc.prev[t * NUM_STATES + sc.path[t] as usize];
    }

    let mut word_start = sc.chars[0].0;
    let mut last_end = 0usize;
    for t in 0..c_len {
        let s = sc.path[t] as usize;
        let byte_end = sc.chars.get(t + 1).map_or(str_end, |&(o, _)| o);
        match state_pos(s) {
            POS_B => word_start = sc.chars[t].0,
            POS_E | POS_S => {
                let start = if state_pos(s) == POS_E {
                    word_start
                } else {
                    sc.chars[t].0
                };
                emit((start, byte_end, data.tags[state_tag(s)]));
                last_end = byte_end;
            }
            _ => {}
        }
    }
    if last_end < str_end {
        emit((if last_end == 0 { sc.chars[0].0 } else { last_end }, str_end, "x"));
    }
}

pub(crate) fn guess_tag(word: &str) -> &'static str {
    let data = POSSEG.get_or_init(load_posseg_data);
    let mut sc = Pooled::take(&TLS);
    if word.len() <= 32
        && let Some(&tag) = sc.cache.get(word)
    {
        return tag;
    }
    sc.chars.clear();
    sc.chars.extend(word.char_indices());
    let mut best: Option<(usize, &'static str)> = None;
    viterbi_posseg(data, &mut sc, |(s, e, tag)| {
        if best.is_none_or(|(bl, _)| e - s >= bl) {
            best = Some((e - s, tag));
        }
    });
    let tag = best.map_or("x", |(_, tag)| tag);
    if word.len() <= 32 {
        if sc.cache.len() >= 8192 {
            sc.cache.clear();
        }
        sc.cache.insert(word.into(), tag);
    }
    tag
}

#[cfg(test)]
mod tests {
    use super::*;
    use expect_test::expect;

    fn cut_with_pos(s: &str) -> Vec<(&str, &'static str)> {
        let data = POSSEG.get_or_init(load_posseg_data);
        let mut sc = TlsState::default();
        let mut out = Vec::new();
        sc.chars.extend(s.char_indices());
        viterbi_posseg(data, &mut sc, |(a, b, t)| out.push((&s[a..b], t)));
        out
    }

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
