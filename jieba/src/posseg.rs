#![cfg(feature = "default-dict")]

use std::cell::RefCell;
use std::sync::OnceLock;

use crate::FxHashMap;

const MIN_FLOAT: f32 = -1.0e20;
const NUM_POS: usize = 4;
const NUM_TAGS: usize = 64;
const NUM_STATES: usize = NUM_POS * NUM_TAGS;
const HALF_STATES: usize = NUM_STATES / 2;
const CHAR_INDEX_LEN: usize = 0x1_0000;
const PREV_POS: [[usize; 2]; NUM_POS] = [[2, 3], [0, 1], [0, 1], [2, 3]];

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
/// `bytes.as_ptr()` and `*off` must be 4-byte aligned, `align_of::<T>() <= 4`, and the slice must hold valid native-endian `T`s.
unsafe fn take_slice<T>(bytes: &'static [u8], off: &mut usize, len: usize) -> &'static [T] {
    let byte_len = len * std::mem::size_of::<T>();
    let ptr = bytes[*off..*off + byte_len].as_ptr() as *const T;
    *off += (byte_len + 3) & !3;
    // SAFETY: caller upholds alignment and validity; range was bounds-checked above.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

pub(crate) fn load_posseg_data() -> PossegData {
    let (bytes, mut off): (&'static [u8], usize) = (&POSSEG_ALIGNED.0, 0);
    // SAFETY: `build.rs` writes 4-byte aligned target-native-endian sections matching `POSSEG_MAGIC`.
    let hdr = unsafe { take_slice::<u32>(bytes, &mut off, 4) };
    let (n_offs, n_pairs, tags_len) = (hdr[0] as usize, hdr[1] as usize, hdr[2] as usize);
    assert_eq!(hdr[3], 0x504F_5332);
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
    let (tags_bytes, mut cursor) = (&bytes[off..off + tags_len], 0);
    let tags = std::array::from_fn(|_| {
        let len = tags_bytes[cursor] as usize;
        // SAFETY: `build.rs` writes valid UTF-8 tag slices from `posseg.txt`.
        let s = unsafe { std::str::from_utf8_unchecked(&tags_bytes[cursor + 1..cursor + 1 + len]) };
        cursor += 1 + len;
        s
    });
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
        let (s, e) = (self.row_offsets[ri] as usize, self.row_offsets[ri + 1] as usize);
        (&self.states[s..e], &self.emits[s..e])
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

fn pos_bounds(states: &[(u8, f32)]) -> [u16; NUM_POS + 1] {
    let mut b = [0u16; NUM_POS + 1];
    for p in 0..NUM_POS {
        b[p + 1] = states.partition_point(|&(s, _)| (s as usize) / NUM_TAGS <= p) as u16;
    }
    b
}

thread_local! {
    static TLS: RefCell<TlsState> = RefCell::new(TlsState::default());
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
            let (mut best_prob, mut best_prev) = (MIN_FLOAT, 0u8);
            for &pp in &PREV_POS[si / NUM_TAGS] {
                for &(ps, pv) in &sc.live[bounds[pp] as usize..bounds[pp + 1] as usize] {
                    let tp = trans_from[(ps as usize) & (HALF_STATES - 1)];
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

    let Some(best_state) = sc.live[bounds[2] as usize..bounds[4] as usize]
        .iter()
        .rev()
        .copied()
        .filter(|&(_, sc)| sc > MIN_FLOAT)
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

    let (mut word_start, mut last_end) = (sc.chars[0].0, 0usize);
    for t in 0..c_len {
        let s = sc.path[t] as usize;
        let byte_end = sc.chars.get(t + 1).map_or(str_end, |&(o, _)| o);
        match s / NUM_TAGS {
            0 => word_start = sc.chars[t].0,
            2 | 3 => {
                let start = if s / NUM_TAGS == 2 { word_start } else { sc.chars[t].0 };
                emit((start, byte_end, data.tags[s % NUM_TAGS]));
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
    TLS.with(|tls| {
        let mut sc = tls.borrow_mut();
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
        if sc.prev.capacity() > (4 << 20) {
            sc.prev = Vec::new();
        }
        let tag = best.map_or("x", |(_, tag)| tag);
        if word.len() <= 32 {
            if sc.cache.len() >= 8192 {
                sc.cache.clear();
            }
            sc.cache.insert(word.into(), tag);
        }
        tag
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use expect_test::expect;

    fn cut_with_pos(s: &str) -> Vec<(&str, &'static str)> {
        let (data, mut sc, mut out) = (POSSEG.get_or_init(load_posseg_data), TlsState::default(), Vec::new());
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
