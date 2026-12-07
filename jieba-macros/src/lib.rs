use proc_macro::TokenStream;
use std::collections::BTreeMap;

const HMM_HAN_MIN: u32 = 0x4E00;
const HMM_HAN_MAX: u32 = 0x9FD5;

struct ParsedHmm {
    init: Vec<String>,
    trans: Vec<Vec<String>>,
    emit: BTreeMap<u32, [String; 4]>,
}

fn parse_hmm(fmt: impl Fn(&str) -> String) -> ParsedHmm {
    let mut lines = include_str!("hmm.model").lines().filter(|l| !l.starts_with('#'));
    let init = lines.next().unwrap().split_whitespace().map(&fmt).collect();
    let trans = lines
        .by_ref()
        .take(4)
        .map(|l| l.split_whitespace().map(&fmt).collect())
        .collect();
    let mut emit: BTreeMap<u32, [String; 4]> = BTreeMap::new();
    for (i, line) in lines.enumerate() {
        for pair in line.split(',') {
            let (w, p) = pair.split_once(':').unwrap();
            emit.entry(w.chars().next().unwrap() as u32)
                .or_insert_with(|| std::array::from_fn(|_| "MIN_FLOAT".into()))[i] = fmt(p);
        }
    }
    ParsedHmm { init, trans, emit }
}

fn emit_header(model: &ParsedHmm, ty: &str) -> String {
    let rows: Vec<String> = model.trans.iter().map(|r| format!("[{}]", r.join(", "))).collect();
    format!(
        "#[allow(clippy::style)]\npub static INITIAL_PROBS: [{ty}; 4] = [{}];\n\
         #[allow(clippy::style)]\npub static TRANS_PROBS: [[{ty}; 4]; 4] = [{}];\n\
         pub const HMM_HAN_MIN: char = '\\u{{{HMM_HAN_MIN:X}}}';\n\
         pub const HMM_HAN_MAX: char = '\\u{{{HMM_HAN_MAX:X}}}';\n",
        model.init.join(", "),
        rows.join(", ")
    )
}

/// Generates `f64` HMM tables from the embedded `hmm.model`.
#[proc_macro]
pub fn generate_hmm_data(_input: TokenStream) -> TokenStream {
    let model = parse_hmm(str::to_string);
    let in_range: Vec<_> = model.emit.range(HMM_HAN_MIN..=HMM_HAN_MAX).collect();
    let min_ch = *in_range[0].0;
    let max_ch = *in_range.last().unwrap().0;
    let mut idx = vec![u16::MAX; (max_ch - min_ch + 1) as usize];
    for (row, &(&ch, _)) in in_range.iter().enumerate() {
        idx[(ch - min_ch) as usize] = row as u16;
    }
    format!(
        "{}\npub const EMIT_MIN_CHAR: u32 = {min_ch:#x};\npub const EMIT_NONE: u16 = u16::MAX;\n\
         #[allow(clippy::style)]\npub static EMIT_INDEX: [u16; {}] = [{}];\n\
         #[allow(clippy::style)]\npub static EMIT_PROBS: [[f64; 4]; {}] = [{}];\n",
        emit_header(&model, "f64"),
        idx.len(),
        idx.iter().map(u16::to_string).collect::<Vec<_>>().join(","),
        in_range.len(),
        in_range
            .iter()
            .map(|(_, p)| format!("[{}]", p.join(", ")))
            .collect::<Vec<_>>()
            .join(",\n"),
    )
    .parse()
    .unwrap()
}

/// Generates compact 16-byte-aligned `f32` HMM tables over `U+4E00..=U+9FD5` for SIMD Viterbi decoding.
///
/// State indices are `Begin = 0, End = 1, Middle = 2, Single = 3`.
/// Each state has exactly two allowed predecessors:
/// - `PREV_STATE_0 = [End(1), Begin(0), Begin(0), End(1)]` -> `TRANS0`
/// - `PREV_STATE_1 = [Single(3), Middle(2), Middle(2), Single(3)]` -> `TRANS1`
#[proc_macro]
pub fn generate_hmm_f32_data(_input: TokenStream) -> TokenStream {
    let model = parse_hmm(|s| match s.trim().parse::<f64>().unwrap() {
        v if v <= -1.0e19 => "MIN_FLOAT".into(),
        v => format!("{:?}f32", v as f32),
    });
    let t = &model.trans;
    let len = (HMM_HAN_MAX - HMM_HAN_MIN + 1) as usize;
    let mut out = format!(
        "{}#[allow(clippy::style)]\npub static TRANS0: [f32; 4] = [{}, {}, {}, {}];\n\
         #[allow(clippy::style)]\npub static TRANS1: [f32; 4] = [{}, {}, {}, {}];\n\
         pub const HMM_HAN_MIN_U16: u16 = {HMM_HAN_MIN:#x};\n\
         pub const HMM_HAN_MAX_U16: u16 = {HMM_HAN_MAX:#x};\n\
         #[repr(align(16))]\n#[allow(clippy::style)]\npub struct AlignedEmitTable(pub [[f32; 4]; {len}]);\n\
         #[allow(clippy::style)]\npub static EMIT_TABLE: AlignedEmitTable = AlignedEmitTable([\n",
        emit_header(&model, "f32"),
        t[1][0],
        t[0][1],
        t[0][2],
        t[1][3],
        t[3][0],
        t[2][1],
        t[2][2],
        t[3][3]
    );
    for cp in HMM_HAN_MIN..=HMM_HAN_MAX {
        match model.emit.get(&cp) {
            Some(p) => out.push_str(&format!("[{}],\n", p.join(", "))),
            None => out.push_str("[MIN_FLOAT; 4],\n"),
        }
    }
    out.push_str("]);\n");
    out.parse().unwrap()
}
