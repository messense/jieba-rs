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
