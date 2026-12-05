use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;

const NUM_POS: usize = 4;
const NUM_TAGS: usize = 64;
const NUM_STATES: usize = NUM_POS * NUM_TAGS;
const MIN_FLOAT_F32: f32 = -1.0e20;

#[inline]
fn state_idx(pos: usize, tag: usize) -> u8 {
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
    let mut trans_entries: Vec<(u8, u8, f32)> = Vec::with_capacity(6000);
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
                    trans_entries.push((state_idx(to_pos, to_tag), from, clamp_f32(prob)));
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
    let mut bmp_chars: Vec<u16> = Vec::with_capacity(all_rows.len());

    for (ch, pairs) in all_rows {
        assert!(ch < 0x1_0000, "unexpected non-BMP char in posseg.txt: U+{ch:X}");
        let start = states_flat.len() as u32;
        let mut bounds = [0u16; NUM_POS + 1];
        for pos in 0..NUM_POS {
            bounds[pos + 1] = pairs.partition_point(|&(s, _)| (s as usize) / NUM_TAGS <= pos) as u16;
        }
        rows_meta.push((start, bounds));
        bmp_chars.push(ch as u16);
        for (s, em) in pairs {
            states_flat.push(s);
            emits_flat.push(em);
        }
    }

    // Binary layout (all little-endian, 4-byte aligned sections):
    // Header:
    //   [0..4]   u32 n_trans
    //   [4..8]   u32 n_rows (including sentinel row 0; bmp_chars has n_rows - 1)
    //   [8..12]  u32 n_pairs (len of states_flat & emits_flat)
    //   [12..16] u32 tags_byte_len (null-separated or length-prefixed, padded to 4)
    // Sections (each 4-byte aligned):
    //   1. start_prob: [f32; 256] (1024 bytes)
    //   2. emits_flat: [f32; n_pairs]
    //   3. rows_meta:  [(u32, [u16; 5], u16 pad); n_rows] (16 bytes each? No: u32 + [u16; 4] = 12 bytes! bounds[0] is always 0!)
    //      Wait: bounds[0] is always 0, so store (start: u32, b1: u16, b2: u16, b3: u16, b4: u16) = 12 bytes (4-byte aligned!).
    //   4. trans_probs: [f32; n_trans]
    //   5. trans_pairs: [(u8, u8); n_trans] (padded to 4)
    //   6. bmp_chars:   [u16; n_rows - 1] (padded to 4)
    //   7. states_flat: [u8; n_pairs] (padded to 4)
    //   8. tags_bytes:  [len: u8, bytes...] × 64 (padded to 4)

    let mut tags_buf = Vec::new();
    for tag in &tags {
        tags_buf.push(tag.len() as u8);
        tags_buf.extend_from_slice(tag.as_bytes());
    }

    let mut buf: Vec<u8> = Vec::with_capacity(650_000);
    let pad4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };

    buf.extend_from_slice(&(trans_entries.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(rows_meta.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(states_flat.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(tags_buf.len() as u32).to_le_bytes());

    // 1. start_prob
    for &p in &start_prob {
        buf.extend_from_slice(&p.to_le_bytes());
    }
    // 2. emits_flat
    for &em in &emits_flat {
        buf.extend_from_slice(&em.to_le_bytes());
    }
    // 3. rows_meta (12 bytes each: start: u32, bounds[1..5]: [u16; 4])
    for &(start, bounds) in &rows_meta {
        buf.extend_from_slice(&start.to_le_bytes());
        for &b in &bounds[1..=NUM_POS] {
            buf.extend_from_slice(&b.to_le_bytes());
        }
    }
    // 4. trans_probs
    for &(_, _, prob) in &trans_entries {
        buf.extend_from_slice(&prob.to_le_bytes());
    }
    // 5. trans_pairs
    for &(to, from, _) in &trans_entries {
        buf.push(to);
        buf.push(from);
    }
    pad4(&mut buf);
    // 6. bmp_chars
    for &ch in &bmp_chars {
        buf.extend_from_slice(&ch.to_le_bytes());
    }
    pad4(&mut buf);
    // 7. states_flat
    buf.extend_from_slice(&states_flat);
    pad4(&mut buf);
    // 8. tags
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
