#[path = "src/posseg_format.rs"]
mod posseg_format;

use std::collections::HashMap;
use std::path::Path;
use std::{env, fs};

use posseg_format::{
    CHAR_INDEX_LEN, HALF_STATES, MIN_FLOAT, NUM_POS, NUM_STATES, NUM_TAGS, POSSEG_MAGIC, half_state_index,
    is_valid_pos_transition, state_pos,
};

fn parse_state(s: &str) -> u8 {
    let (p, t) = s.split_once(',').expect("state must be `pos,tag`");
    let pos: usize = p.parse().expect("invalid pos index");
    let tag: usize = t.parse().expect("invalid tag index");
    assert!(
        pos < NUM_POS && tag < NUM_TAGS,
        "POS state out of range: pos={pos}, tag={tag}"
    );
    (pos * NUM_TAGS + tag) as u8
}

fn clamp_f32(s: &str) -> f32 {
    let v: f64 = s.parse().expect("invalid probability");
    if v <= -1.0e19 { MIN_FLOAT } else { v as f32 }
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/posseg_format.rs");
    if env::var_os("CARGO_FEATURE_DEFAULT_DICT").is_none() {
        return;
    }
    println!("cargo::rerun-if-changed=src/data/posseg.txt");

    let src_path = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/data/posseg.txt");
    let out_path = Path::new(&env::var("OUT_DIR").unwrap()).join("posseg.bin");
    let data = fs::read_to_string(&src_path).expect("failed to read src/data/posseg.txt");

    let mut tags = Vec::new();
    let mut start_prob = [MIN_FLOAT; NUM_STATES];
    let mut trans_prob = vec![[MIN_FLOAT; HALF_STATES]; NUM_STATES];
    let mut emit_prob: HashMap<char, HashMap<u8, f32>> = HashMap::new();
    let mut char_state: HashMap<char, Vec<u8>> = HashMap::new();
    let mut section = "";

    for line in data
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        if line.starts_with('@') {
            section = line;
            continue;
        }
        let mut segs = line.split('|');
        match section {
            "@TAGS" => tags = line.split(',').map(str::trim).collect(),
            "@START" => {
                let (st, p) = line.rsplit_once(',').unwrap();
                start_prob[parse_state(st) as usize] = clamp_f32(p);
            }
            "@TRANS" => {
                let from = parse_state(segs.next().unwrap()) as usize;
                let from_pos = state_pos(from);
                let from_half = half_state_index(from);
                for seg in segs.map(str::trim).filter(|s| !s.is_empty()) {
                    let (st, p) = seg.rsplit_once(',').unwrap();
                    let to = parse_state(st) as usize;
                    assert!(
                        is_valid_pos_transition(from_pos, state_pos(to)),
                        "unexpected POS transition pos {from_pos} -> {}",
                        state_pos(to)
                    );
                    trans_prob[to][from_half] = clamp_f32(p);
                }
            }
            "@EMIT" => {
                let si = parse_state(segs.next().unwrap());
                for seg in segs.map(str::trim).filter(|s| !s.is_empty()) {
                    let (ch_s, p) = seg.rsplit_once(',').unwrap();
                    emit_prob
                        .entry(ch_s.chars().next().unwrap())
                        .or_default()
                        .insert(si, clamp_f32(p));
                }
            }
            "@CHAR_STATE" => {
                let ch = segs.next().unwrap().chars().next().unwrap();
                let st: Vec<u8> = segs.map(str::trim).filter(|s| !s.is_empty()).map(parse_state).collect();
                if !st.is_empty() {
                    char_state.insert(ch, st);
                }
            }
            _ => {}
        }
    }
    assert_eq!(tags.len(), NUM_TAGS, "expected {NUM_TAGS} POS tags, got {}", tags.len());

    let mut rows: Vec<(u32, Vec<(u8, f32)>)> = Vec::new();
    for (ch, st) in char_state {
        let em = emit_prob.remove(&ch).unwrap_or_default();
        let mut pairs: Vec<_> = st
            .into_iter()
            .map(|s| (s, em.get(&s).copied().unwrap_or(MIN_FLOAT)))
            .collect();
        // Keep states ascending per character so runtime `pos_bounds` can partition by B/M/E/S.
        pairs.sort_unstable_by_key(|&(s, _)| s);
        rows.push((ch as u32, pairs));
    }
    for (ch, em) in emit_prob {
        let mut pairs: Vec<_> = em.into_iter().collect();
        pairs.sort_unstable_by_key(|&(s, _)| s);
        rows.push((ch as u32, pairs));
    }
    rows.sort_unstable_by_key(|&(ch, _)| ch);

    let mut states_flat = Vec::with_capacity(90_000);
    let mut emits_flat = Vec::with_capacity(90_000);
    // Row 0 is the empty sentinel row for unseen characters.
    let mut row_offsets = vec![0u32, 0];
    let mut char_index = vec![0u16; CHAR_INDEX_LEN];
    for (ch, pairs) in rows {
        char_index[ch as usize] = u16::try_from(row_offsets.len() - 1).unwrap();
        for (s, em) in pairs {
            states_flat.push(s);
            emits_flat.push(em);
        }
        row_offsets.push(u32::try_from(states_flat.len()).unwrap());
    }

    let big_endian = env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("big");
    let mut buf = Vec::with_capacity(800_000);
    let mut tags_buf = Vec::new();
    macro_rules! push_ne {
        ($v:expr) => {
            buf.extend_from_slice(&if big_endian {
                ($v).to_be_bytes()
            } else {
                ($v).to_le_bytes()
            })
        };
    }

    for tag in &tags {
        tags_buf.push(u8::try_from(tag.len()).unwrap());
        tags_buf.extend_from_slice(tag.as_bytes());
    }
    for v in [
        row_offsets.len() as u32,
        states_flat.len() as u32,
        tags_buf.len() as u32,
        POSSEG_MAGIC,
    ] {
        push_ne!(v);
    }
    for &p in start_prob.iter().chain(trans_prob.iter().flatten()).chain(&emits_flat) {
        push_ne!(p);
    }
    for &o in &row_offsets {
        push_ne!(o);
    }
    for &ri in &char_index {
        push_ne!(ri);
    }
    for part in [&states_flat[..], &tags_buf[..]] {
        buf.extend_from_slice(part);
        buf.resize((buf.len() + 3) & !3, 0);
    }
    fs::write(&out_path, &buf).expect("failed to write posseg.bin");
}
