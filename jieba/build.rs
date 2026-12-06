use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;

const NUM_POS: usize = 4;
const NUM_TAGS: usize = 64;
const NUM_STATES: usize = NUM_POS * NUM_TAGS;
const HALF_STATES: usize = NUM_STATES / 2;
const CHAR_INDEX_LEN: usize = 0x1_0000;
const MIN_FLOAT_F32: f32 = -1.0e20;

#[inline]
fn state_idx(pos: usize, tag: usize) -> u8 {
    assert!(
        pos < NUM_POS && tag < NUM_TAGS,
        "POS state out of range: pos={pos}, tag={tag}"
    );
    (pos * NUM_TAGS + tag) as u8
}

#[inline]
fn clamp_f32(v: f64) -> f32 {
    if v <= -1.0e19 { MIN_FLOAT_F32 } else { v as f32 }
}

fn compile_posseg(src_path: &Path, out_path: &Path) {
    let data = fs::read_to_string(src_path).expect("failed to read src/data/posseg.txt");

    let mut tags: Vec<&str> = Vec::new();
    let mut start_prob = [MIN_FLOAT_F32; NUM_STATES];
    // Half-size dense transition table: `to` in {B=0, S=3} only transitions from
    // {E=2, S=3} (states 128..256), while {M=1, E=2} only transitions from
    // {B=0, M=1} (states 0..128), so `from & 127` uniquely indexes each row.
    let mut trans_prob = vec![[MIN_FLOAT_F32; HALF_STATES]; NUM_STATES];
    let mut emit_prob: HashMap<char, Vec<(u8, f32)>> = HashMap::with_capacity(10_000);
    let mut char_state_tab: HashMap<char, Vec<u8>> = HashMap::with_capacity(10_000);

    let mut section = "";
    for line in data.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('@') {
            section = match line {
                "@TAGS" => "tags",
                "@START" => "start",
                "@TRANS" => "trans",
                "@EMIT" => "emit",
                "@CHAR_STATE" => "char_state",
                _ => "",
            };
            continue;
        }

        match section {
            "tags" => {
                tags = line.split(',').map(|s| s.trim()).collect();
                assert_eq!(tags.len(), NUM_TAGS, "expected {NUM_TAGS} POS tags, got {}", tags.len());
            }
            "start" => {
                let mut parts = line.splitn(3, ',');
                let pos: usize = parts.next().unwrap().parse().unwrap();
                let tag: usize = parts.next().unwrap().parse().unwrap();
                let prob: f64 = parts.next().unwrap().parse().unwrap();
                start_prob[state_idx(pos, tag) as usize] = clamp_f32(prob);
            }
            "trans" => {
                let mut segments = line.split('|');
                let from_part = segments.next().unwrap();
                let mut from_iter = from_part.splitn(2, ',');
                let from_pos: usize = from_iter.next().unwrap().parse().unwrap();
                let from_tag: usize = from_iter.next().unwrap().parse().unwrap();
                let from = state_idx(from_pos, from_tag);

                for seg in segments {
                    let seg = seg.trim();
                    if seg.is_empty() {
                        continue;
                    }
                    let mut parts = seg.splitn(3, ',');
                    let to_pos: usize = parts.next().unwrap().parse().unwrap();
                    let to_tag: usize = parts.next().unwrap().parse().unwrap();
                    let prob: f64 = parts.next().unwrap().parse().unwrap();
                    let to = state_idx(to_pos, to_tag) as usize;
                    let valid_prev = match to_pos {
                        0 | 3 => matches!(from_pos, 2 | 3),
                        1 | 2 => matches!(from_pos, 0 | 1),
                        _ => false,
                    };
                    assert!(valid_prev, "unexpected POS transition pos {from_pos} -> {to_pos}");
                    trans_prob[to][(from as usize) & (HALF_STATES - 1)] = clamp_f32(prob);
                }
            }
            "emit" => {
                let mut segments = line.split('|');
                let state_part = segments.next().unwrap();
                let mut state_iter = state_part.splitn(2, ',');
                let pos: usize = state_iter.next().unwrap().parse().unwrap();
                let tag: usize = state_iter.next().unwrap().parse().unwrap();
                let si = state_idx(pos, tag);

                for seg in segments {
                    let seg = seg.trim();
                    if seg.is_empty() {
                        continue;
                    }
                    let mut parts = seg.rsplitn(2, ',');
                    let prob: f64 = parts.next().unwrap().parse().unwrap();
                    let ch_str = parts.next().unwrap();
                    let ch = ch_str.chars().next().unwrap();
                    let p = clamp_f32(prob);
                    let entries = emit_prob.entry(ch).or_default();
                    match entries.iter_mut().find(|(s, _)| *s == si) {
                        Some(entry) => entry.1 = p,
                        None => entries.push((si, p)),
                    }
                }
            }
            "char_state" => {
                let mut segments = line.split('|');
                let ch_str = segments.next().unwrap();
                let ch = ch_str.chars().next().unwrap();
                let mut states = Vec::new();
                for seg in segments {
                    let seg = seg.trim();
                    if seg.is_empty() {
                        continue;
                    }
                    let mut parts = seg.splitn(2, ',');
                    let pos: usize = parts.next().unwrap().parse().unwrap();
                    let tag: usize = parts.next().unwrap().parse().unwrap();
                    states.push(state_idx(pos, tag));
                }
                if states.is_empty() {
                    char_state_tab.remove(&ch);
                } else {
                    char_state_tab.insert(ch, states);
                }
            }
            _ => {}
        }
    }

    // Assemble deterministic sorted character rows.
    let mut all_rows: Vec<(u32, Vec<(u8, f32)>)> = Vec::with_capacity(char_state_tab.len() + emit_prob.len());
    for (ch, states) in char_state_tab {
        let emits = emit_prob.remove(&ch).unwrap_or_default();
        let mut pairs: Vec<(u8, f32)> = states
            .into_iter()
            .map(|s| {
                let prob = emits.iter().find(|(es, _)| *es == s).map_or(MIN_FLOAT_F32, |&(_, p)| p);
                (s, prob)
            })
            .collect();
        pairs.sort_unstable_by_key(|&(s, _)| s);
        all_rows.push((ch as u32, pairs));
    }
    for (ch, mut emits) in emit_prob {
        emits.sort_unstable_by_key(|&(s, _)| s);
        all_rows.push((ch as u32, emits));
    }
    all_rows.sort_unstable_by_key(|&(ch, _)| ch);

    let mut states_flat: Vec<u8> = Vec::with_capacity(90_000);
    let mut emits_flat: Vec<f32> = Vec::with_capacity(90_000);
    // Row 0 is the empty sentinel row.
    let mut rows_meta: Vec<(u32, [u16; NUM_POS + 1])> = Vec::with_capacity(all_rows.len() + 1);
    rows_meta.push((0, [0; NUM_POS + 1]));
    let mut char_index: Vec<u16> = vec![0u16; CHAR_INDEX_LEN];

    for (ch, pairs) in all_rows {
        assert!(ch < 0x1_0000, "unexpected non-BMP char in posseg.txt: U+{ch:X}");
        let start = u32::try_from(states_flat.len()).expect("posseg states_flat exceeds u32::MAX");
        let mut bounds = [0u16; NUM_POS + 1];
        for pos in 0..NUM_POS {
            let count = pairs.partition_point(|&(s, _)| (s as usize) / NUM_TAGS <= pos);
            bounds[pos + 1] = u16::try_from(count).expect("posseg row exceeds u16::MAX states");
        }
        let row_idx = u16::try_from(rows_meta.len()).expect("posseg unique chars exceed u16::MAX");
        rows_meta.push((start, bounds));
        char_index[ch as usize] = row_idx;
        for (s, em) in pairs {
            states_flat.push(s);
            emits_flat.push(em);
        }
    }

    // Binary layout (target-native endianness via `CARGO_CFG_TARGET_ENDIAN`,
    // 4-byte aligned sections for zero-copy load on both little- and big-endian):
    // Header (16 bytes):
    //   [0..4]   u32 n_rows (including sentinel row 0)
    //   [4..8]   u32 n_pairs (len of states_flat & emits_flat)
    //   [8..12]  u32 tags_byte_len
    //   [12..16] u32 format/endianness magic (`0x504F_5331` = "POS1")
    // Sections (each 4-byte aligned):
    //   1. start_prob: [f32; 256] (1 KiB)
    //   2. trans_prob: [[f32; 128]; 256] (128 KiB)
    //   3. emits_flat: [f32; n_pairs]
    //   4. rows_meta:  [(u32, [u16; 4]); n_rows] (12 bytes each)
    //   5. char_index: [u16; 65536] (128 KiB)
    //   6. states_flat: [u8; n_pairs] (padded to 4)
    //   7. tags_bytes:  [len: u8, bytes...] × 64 (padded to 4)

    const POSSEG_MAGIC: u32 = 0x504F_5331;
    let big_endian = env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("big");
    let push_u32 = |b: &mut Vec<u8>, v: u32| {
        b.extend_from_slice(&if big_endian { v.to_be_bytes() } else { v.to_le_bytes() });
    };
    let push_u16 = |b: &mut Vec<u8>, v: u16| {
        b.extend_from_slice(&if big_endian { v.to_be_bytes() } else { v.to_le_bytes() });
    };
    let push_f32 = |b: &mut Vec<u8>, v: f32| {
        b.extend_from_slice(&if big_endian { v.to_be_bytes() } else { v.to_le_bytes() });
    };

    let mut tags_buf = Vec::new();
    for tag in &tags {
        tags_buf.push(u8::try_from(tag.len()).expect("posseg tag exceeds u8::MAX bytes"));
        tags_buf.extend_from_slice(tag.as_bytes());
    }

    let mut buf: Vec<u8> = Vec::with_capacity(900_000);
    let pad4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };

    push_u32(
        &mut buf,
        u32::try_from(rows_meta.len()).expect("rows_meta len overflow"),
    );
    push_u32(
        &mut buf,
        u32::try_from(states_flat.len()).expect("states_flat len overflow"),
    );
    push_u32(&mut buf, u32::try_from(tags_buf.len()).expect("tags_buf len overflow"));
    push_u32(&mut buf, POSSEG_MAGIC);

    // 1. start_prob
    for &p in &start_prob {
        push_f32(&mut buf, p);
    }
    // 2. trans_prob (half-matrix: 256 × 128 × f32)
    for row in &trans_prob {
        for &p in row {
            push_f32(&mut buf, p);
        }
    }
    // 3. emits_flat
    for &em in &emits_flat {
        push_f32(&mut buf, em);
    }
    // 4. rows_meta (12 bytes each: start: u32, bounds[1..5]: [u16; 4])
    for &(start, bounds) in &rows_meta {
        push_u32(&mut buf, start);
        for &b in &bounds[1..=NUM_POS] {
            push_u16(&mut buf, b);
        }
    }
    // 5. char_index (65536 × u16)
    for &row_idx in &char_index {
        push_u16(&mut buf, row_idx);
    }
    // 6. states_flat
    buf.extend_from_slice(&states_flat);
    pad4(&mut buf);
    // 7. tags
    buf.extend_from_slice(&tags_buf);
    pad4(&mut buf);

    let mut file = fs::File::create(out_path).expect("failed to create posseg.bin");
    file.write_all(&buf).expect("failed to write posseg.bin");
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_DEFAULT_DICT").is_some() {
        println!("cargo::rerun-if-changed=src/data/posseg.txt");
        let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let out_dir = env::var("OUT_DIR").unwrap();
        compile_posseg(
            &Path::new(&manifest_dir).join("src/data/posseg.txt"),
            &Path::new(&out_dir).join("posseg.bin"),
        );
    }
}
