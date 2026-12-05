use proc_macro::TokenStream;
use std::collections::BTreeMap;

fn format_f32_prob(s: &str) -> String {
    let v: f64 = s.trim().parse().expect("invalid float in hmm.model");
    if v <= -1.0e19 {
        "MIN_FLOAT".to_string()
    } else {
        format!("{:?}f32", v as f32)
    }
}

#[proc_macro]
pub fn generate_hmm_data(_input: TokenStream) -> TokenStream {
    let hmm_data = include_str!("hmm.model");
    let mut output = String::new();
    let mut lines = hmm_data.lines().skip_while(|x| x.starts_with('#'));

    // Initial probabilities
    let init_probs = lines
        .next()
        .expect("Failed to read initial probabilities from hmm.model");

    output.push_str("#[allow(clippy::style)]\n");
    output.push_str("pub static INITIAL_PROBS: [f64; 4] = [");
    output.push_str(&init_probs.replace(' ', ", "));
    output.push_str("];\n\n");

    // Transition probabilities
    output.push_str("#[allow(clippy::style)]\n");
    output.push_str("pub static TRANS_PROBS: [[f64; 4]; 4] = [");
    for line in lines
        .by_ref()
        .skip_while(|x| x.starts_with('#'))
        .take_while(|x| !x.starts_with('#'))
    {
        output.push('[');
        output.push_str(&line.replace(' ', ", "));
        output.push_str("],\n");
    }
    output.push_str("];\n\n");

    // Emission probabilities
    let mut emit_probs: BTreeMap<char, [String; 4]> = BTreeMap::new();
    for (i, line) in lines.filter(|x| !x.starts_with('#')).enumerate() {
        for word_prob in line.split(',') {
            let mut parts = word_prob.split(':');
            let word = parts.next().unwrap();
            let prob = parts.next().unwrap();
            // All emit keys are single characters
            let ch = word.chars().next().unwrap();
            let probs = emit_probs
                .entry(ch)
                .or_insert_with(|| std::array::from_fn(|_| "MIN_FLOAT".to_string()));
            probs[i] = prob.to_string();
        }
    }

    // The segmenter only runs the HMM over `[HMM_HAN_MIN-HMM_HAN_MAX]`
    // blocks (the range is emitted for it to use), so the emission table is
    // a direct index over that range: `EMIT_INDEX` maps `ch - EMIT_MIN_CHAR`
    // to a row of `EMIT_PROBS`, or `EMIT_NONE`. Keys outside the range can
    // never be looked up and are dropped.
    const HMM_HAN_MIN: u32 = 0x4E00;
    const HMM_HAN_MAX: u32 = 0x9FD5;
    let in_range: Vec<(u32, &[String; 4])> = emit_probs
        .iter()
        .map(|(ch, probs)| (*ch as u32, probs))
        .filter(|(ch, _)| (HMM_HAN_MIN..=HMM_HAN_MAX).contains(ch))
        .collect();
    let min_char = in_range.first().map_or(HMM_HAN_MIN, |(ch, _)| *ch);
    let max_char = in_range.last().map_or(HMM_HAN_MIN, |(ch, _)| *ch);
    let index_len = (max_char - min_char + 1) as usize;
    assert!(
        in_range.len() < u16::MAX as usize,
        "too many HMM emission entries for a u16 index"
    );

    let mut index = vec![u16::MAX; index_len];
    for (row, (ch, _)) in in_range.iter().enumerate() {
        index[(ch - min_char) as usize] = row as u16;
    }

    output.push_str(&format!("pub const HMM_HAN_MIN: char = '\\u{{{HMM_HAN_MIN:X}}}';\n"));
    output.push_str(&format!("pub const HMM_HAN_MAX: char = '\\u{{{HMM_HAN_MAX:X}}}';\n"));
    output.push_str(&format!("pub const EMIT_MIN_CHAR: u32 = {min_char:#x};\n"));
    output.push_str("pub const EMIT_NONE: u16 = u16::MAX;\n\n");

    output.push_str("#[allow(clippy::style)]\n");
    output.push_str(&format!("pub static EMIT_INDEX: [u16; {index_len}] = ["));
    for (i, row) in index.iter().enumerate() {
        if i % 32 == 0 {
            output.push('\n');
        }
        output.push_str(&row.to_string());
        output.push(',');
    }
    output.push_str("\n];\n\n");

    output.push_str("#[allow(clippy::style)]\n");
    output.push_str(&format!("pub static EMIT_PROBS: [[f64; 4]; {}] = [\n", in_range.len()));
    for (_, probs) in &in_range {
        output.push_str(&format!("[{}, {}, {}, {}],\n", probs[0], probs[1], probs[2], probs[3]));
    }
    output.push_str("];\n\n");

    output.parse().unwrap()
}

/// Generates compact `f32` HMM tables with a direct 16-byte-aligned lookup table
/// over `U+4E00..=U+9FD5` for SIMD Viterbi decoding.
#[proc_macro]
pub fn generate_hmm_f32_data(_input: TokenStream) -> TokenStream {
    let hmm_data = include_str!("hmm.model");
    let mut output = String::with_capacity(512 * 1024);
    let mut lines = hmm_data.lines().skip_while(|x| x.starts_with('#'));

    // Initial probabilities
    let init_probs = lines
        .next()
        .expect("Failed to read initial probabilities from hmm.model");

    output.push_str("#[allow(clippy::style)]\n");
    output.push_str("pub static INITIAL_PROBS: [f32; 4] = [");
    let init_vals: Vec<String> = init_probs.split_whitespace().map(format_f32_prob).collect();
    output.push_str(&init_vals.join(", "));
    output.push_str("];\n\n");

    // Transition probabilities
    output.push_str("#[allow(clippy::style)]\n");
    output.push_str("pub static TRANS_PROBS: [[f32; 4]; 4] = [");
    for line in lines
        .by_ref()
        .skip_while(|x| x.starts_with('#'))
        .take_while(|x| !x.starts_with('#'))
    {
        output.push('[');
        let vals: Vec<String> = line.split_whitespace().map(format_f32_prob).collect();
        output.push_str(&vals.join(", "));
        output.push_str("],\n");
    }
    output.push_str("];\n\n");

    // Emission probabilities
    let mut emit_probs: BTreeMap<u32, [String; 4]> = BTreeMap::new();
    for (i, line) in lines.filter(|x| !x.starts_with('#')).enumerate() {
        for word_prob in line.split(',') {
            let mut parts = word_prob.split(':');
            let word = parts.next().unwrap();
            let prob = parts.next().unwrap();
            let ch = word.chars().next().unwrap() as u32;
            let probs = emit_probs
                .entry(ch)
                .or_insert_with(|| std::array::from_fn(|_| "MIN_FLOAT".to_string()));
            probs[i] = format_f32_prob(prob);
        }
    }

    // Direct 1-load lookup table over `[HMM_HAN_MIN..=HMM_HAN_MAX]` (20,950 × 16 bytes = 335 KiB,
    // half the size of the previous `EMIT_INDEX` + `f64` `EMIT_PROBS` and eliminating the dependent load).
    const HMM_HAN_MIN: u32 = 0x4E00;
    const HMM_HAN_MAX: u32 = 0x9FD5;
    let table_len = (HMM_HAN_MAX - HMM_HAN_MIN + 1) as usize;

    output.push_str(&format!("pub const HMM_HAN_MIN: char = '\\u{{{HMM_HAN_MIN:X}}}';\n"));
    output.push_str(&format!("pub const HMM_HAN_MAX: char = '\\u{{{HMM_HAN_MAX:X}}}';\n"));
    output.push_str(&format!("pub const HMM_HAN_MIN_U16: u16 = {HMM_HAN_MIN:#x};\n"));
    output.push_str(&format!("pub const HMM_HAN_MAX_U16: u16 = {HMM_HAN_MAX:#x};\n\n"));

    output.push_str("#[repr(align(16))]\n");
    output.push_str("#[allow(clippy::style)]\n");
    output.push_str(&format!(
        "pub struct AlignedEmitTable(pub [[f32; 4]; {table_len}]);\n\n"
    ));
    output.push_str("#[allow(clippy::style)]\n");
    output.push_str("pub static EMIT_TABLE: AlignedEmitTable = AlignedEmitTable([\n");
    for cp in HMM_HAN_MIN..=HMM_HAN_MAX {
        if let Some(probs) = emit_probs.get(&cp) {
            output.push_str(&format!("[{}, {}, {}, {}],\n", probs[0], probs[1], probs[2], probs[3]));
        } else {
            output.push_str("[MIN_FLOAT; 4],\n");
        }
    }
    output.push_str("]);\n\n");

    output.parse().unwrap()
}
