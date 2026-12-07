use std::collections::HashMap;
use std::path::Path;
use std::{env, fs};

const NUM_POS: usize = 4;
const NUM_TAGS: usize = 64;
const NUM_STATES: usize = NUM_POS * NUM_TAGS;
const HALF_STATES: usize = NUM_STATES / 2;
const MIN_FLOAT: f32 = -1.0e20;
const POSSEG_MAGIC: u32 = 0x504F_5332;

fn parse_state(s: &str) -> u8 {
    let (p, t) = s.split_once(',').unwrap();
    let (pos, tag): (usize, usize) = (p.parse().unwrap(), t.parse().unwrap());
    assert!(pos < NUM_POS && tag < NUM_TAGS);
    (pos * NUM_TAGS + tag) as u8
}

fn clamp(s: &str) -> f32 {
    let v: f64 = s.parse().unwrap();
    if v <= -1.0e19 { MIN_FLOAT } else { v as f32 }
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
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
    let mut sec = "";
    for line in data
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        if line.starts_with('@') {
            sec = line;
            continue;
        }
        let mut segs = line.split('|');
        match sec {
            "@TAGS" => tags = line.split(',').map(str::trim).collect(),
            "@START" => {
                let (st, p) = line.rsplit_once(',').unwrap();
                start_prob[parse_state(st) as usize] = clamp(p);
            }
            "@TRANS" => {
                let from = parse_state(segs.next().unwrap()) as usize & (HALF_STATES - 1);
                for seg in segs.map(str::trim).filter(|s| !s.is_empty()) {
                    let (st, p) = seg.rsplit_once(',').unwrap();
                    trans_prob[parse_state(st) as usize][from] = clamp(p);
                }
            }
            "@EMIT" => {
                let si = parse_state(segs.next().unwrap());
                for seg in segs.map(str::trim).filter(|s| !s.is_empty()) {
                    let (ch_s, p) = seg.rsplit_once(',').unwrap();
                    emit_prob
                        .entry(ch_s.chars().next().unwrap())
                        .or_default()
                        .insert(si, clamp(p));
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
    assert_eq!(tags.len(), NUM_TAGS);

    let (mut rows, mut states_flat, mut emits_flat, mut row_offsets, mut char_index) = (
        Vec::new(),
        Vec::with_capacity(90_000),
        Vec::with_capacity(90_000),
        vec![0u32, 0],
        vec![0u16; 0x1_0000],
    );
    for (ch, st) in char_state {
        let em = emit_prob.remove(&ch).unwrap_or_default();
        let mut pairs: Vec<_> = st
            .into_iter()
            .map(|s| (s, em.get(&s).copied().unwrap_or(MIN_FLOAT)))
            .collect();
        pairs.sort_unstable_by_key(|&(s, _)| s);
        rows.push((ch as u32, pairs));
    }
    for (ch, em) in emit_prob {
        let mut pairs: Vec<_> = em.into_iter().collect();
        pairs.sort_unstable_by_key(|&(s, _)| s);
        rows.push((ch as u32, pairs));
    }
    rows.sort_unstable_by_key(|&(ch, _)| ch);
    for (ch, pairs) in rows {
        char_index[ch as usize] = u16::try_from(row_offsets.len() - 1).unwrap();
        for (s, em) in pairs {
            states_flat.push(s);
            emits_flat.push(em);
        }
        row_offsets.push(u32::try_from(states_flat.len()).unwrap());
    }

    let (be, mut buf, mut tags_buf) = (
        env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("big"),
        Vec::with_capacity(800_000),
        Vec::new(),
    );
    macro_rules! push {
        ($v:expr) => {
            buf.extend_from_slice(&if be {
                ($v).to_be_bytes()
            } else {
                ($v).to_le_bytes()
            })
        };
    }
    for t in &tags {
        tags_buf.push(u8::try_from(t.len()).unwrap());
        tags_buf.extend_from_slice(t.as_bytes());
    }
    for v in [
        row_offsets.len() as u32,
        states_flat.len() as u32,
        tags_buf.len() as u32,
        POSSEG_MAGIC,
    ] {
        push!(v);
    }
    start_prob
        .iter()
        .chain(trans_prob.iter().flatten())
        .chain(&emits_flat)
        .for_each(|&p| push!(p));
    row_offsets.iter().for_each(|&o| push!(o));
    char_index.iter().for_each(|&ri| push!(ri));
    for part in [&states_flat[..], &tags_buf[..]] {
        buf.extend_from_slice(part);
        buf.resize((buf.len() + 3) & !3, 0);
    }
    fs::write(&out_path, &buf).expect("failed to write posseg.bin");
}
