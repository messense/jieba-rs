use proc_macro::TokenStream;
use std::collections::BTreeMap;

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

/// Tables of the compound part-of-speech HMM in `posseg.txt`, so tagging
/// an unknown word does not first spend milliseconds decompressing and
/// parsing the model.
///
/// States are `pos * 64 + tag` for positions B, M, E, S (0 to 3) and the 64
/// tags. Emits:
///
/// - `POSSEG_TAGS: [&str; 64]` and `POSSEG_START: [f64; 256]` (`MIN_FLOAT`
///   for a state the model has no start probability for);
/// - `POSSEG_TRANS: [(u16, u16, f64); _]`, each `(to, from, log-prob)` pair
///   the model lists, once;
/// - one row per character the model knows, `POSSEG_ROW_CHARS`,
///   `POSSEG_ROW_STARTS` and `POSSEG_ROW_BOUNDS`: the row's states are
///   `POSSEG_STATES[start..start + bounds[4]]`, ascending, with their
///   emission log-probs at the same indices of `POSSEG_EMITS`, and
///   `start + bounds[p]..start + bounds[p + 1]` are those with position `p`.
///
/// A character with an explicit state list keeps exactly that list (an
/// emission missing for one of its states is `MIN_FLOAT`). A character with
/// emissions but no state list gets the states it has an emission for.
#[proc_macro]
pub fn generate_posseg_data(_input: TokenStream) -> TokenStream {
    const NUM_TAGS: usize = 64;
    const NUM_STATES: usize = 4 * NUM_TAGS;
    const MIN_FLOAT: f64 = -3.14e100;

    let data = include_str!("posseg.txt");
    let state_idx = |pos: &str, tag: &str| -> u16 {
        let pos: usize = pos.parse().unwrap();
        let tag: usize = tag.parse().unwrap();
        (pos * NUM_TAGS + tag) as u16
    };

    let mut tags: Vec<&str> = Vec::new();
    let mut start_prob = [MIN_FLOAT; NUM_STATES];
    let mut trans: BTreeMap<(u16, u16), f64> = BTreeMap::new();
    let mut emit_prob: BTreeMap<char, Vec<(u16, f64)>> = BTreeMap::new();
    let mut char_state_tab: BTreeMap<char, Vec<u16>> = BTreeMap::new();

    let mut section = "";
    for line in data.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('@') {
            section = line;
            continue;
        }
        match section {
            "@TAGS" => {
                tags = line.split(',').map(str::trim).collect();
                assert_eq!(tags.len(), NUM_TAGS, "expected {NUM_TAGS} POS tags, got {}", tags.len());
            }
            "@START" => {
                let mut parts = line.splitn(3, ',');
                let si = state_idx(parts.next().unwrap(), parts.next().unwrap());
                start_prob[si as usize] = parts.next().unwrap().parse().unwrap();
            }
            "@TRANS" => {
                let mut segments = line.split('|');
                let mut from = segments.next().unwrap().splitn(2, ',');
                let from = state_idx(from.next().unwrap(), from.next().unwrap());
                for seg in segments.map(str::trim).filter(|s| !s.is_empty()) {
                    let mut parts = seg.splitn(3, ',');
                    let to = state_idx(parts.next().unwrap(), parts.next().unwrap());
                    trans.insert((to, from), parts.next().unwrap().parse().unwrap());
                }
            }
            "@EMIT" => {
                let mut segments = line.split('|');
                let mut state = segments.next().unwrap().splitn(2, ',');
                let si = state_idx(state.next().unwrap(), state.next().unwrap());
                for seg in segments.map(str::trim).filter(|s| !s.is_empty()) {
                    let mut parts = seg.rsplitn(2, ',');
                    let prob: f64 = parts.next().unwrap().parse().unwrap();
                    let ch = parts.next().unwrap().chars().next().unwrap();
                    let entries = emit_prob.entry(ch).or_default();
                    match entries.iter_mut().find(|(s, _)| *s == si) {
                        Some(entry) => entry.1 = prob,
                        None => entries.push((si, prob)),
                    }
                }
            }
            "@CHAR_STATE" => {
                let mut segments = line.split('|');
                let ch = segments.next().unwrap().chars().next().unwrap();
                let states: Vec<u16> = segments
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|seg| {
                        let mut parts = seg.splitn(2, ',');
                        state_idx(parts.next().unwrap(), parts.next().unwrap())
                    })
                    .collect();
                // An empty list means "no restriction", the same as no list at all.
                if states.is_empty() {
                    char_state_tab.remove(&ch);
                } else {
                    char_state_tab.insert(ch, states);
                }
            }
            _ => {}
        }
    }

    // One row per character, its states ascending.
    let mut rows: Vec<(char, Vec<(u16, f64)>)> = Vec::new();
    for (ch, states) in char_state_tab {
        let emits = emit_prob.remove(&ch).unwrap_or_default();
        let states = states
            .into_iter()
            .map(|s| (s, emits.iter().find(|(es, _)| *es == s).map_or(MIN_FLOAT, |&(_, p)| p)))
            .collect();
        rows.push((ch, states));
    }
    rows.extend(emit_prob);
    for (_, states) in &mut rows {
        states.sort_by_key(|&(s, _)| s);
    }

    // `{:?}` prints the shortest literal that reads back as the same f64.
    let float = |x: f64| {
        assert!(x.is_finite());
        format!("{x:?}")
    };
    let mut out = String::new();
    let mut array = |decl: &str, len: usize, items: &mut dyn Iterator<Item = String>| {
        // Model data: a log-prob that happens to be close to a constant
        // such as ln 2 is still just data.
        out.push_str(&format!("#[allow(clippy::all)]\npub static {decl}; {len}] = ["));
        for (i, item) in items.enumerate() {
            if i % 16 == 0 {
                out.push('\n');
            }
            out.push_str(&item);
            out.push(',');
        }
        out.push_str("\n];\n\n");
    };
    array(
        "POSSEG_TAGS: [&str",
        tags.len(),
        &mut tags.iter().map(|t| format!("{t:?}")),
    );
    array(
        "POSSEG_START: [f64",
        NUM_STATES,
        &mut start_prob.iter().map(|&p| float(p)),
    );
    array(
        "POSSEG_TRANS: [(u16, u16, f64)",
        trans.len(),
        &mut trans
            .iter()
            .map(|(&(to, from), &p)| format!("({to}, {from}, {})", float(p))),
    );
    array(
        "POSSEG_ROW_CHARS: [char",
        rows.len(),
        &mut rows.iter().map(|(ch, _)| format!("{ch:?}")),
    );
    let mut start = 0u32;
    array(
        "POSSEG_ROW_STARTS: [u32",
        rows.len(),
        &mut rows.iter().map(|(_, states)| {
            let s = start;
            start += states.len() as u32;
            s.to_string()
        }),
    );
    array(
        "POSSEG_ROW_BOUNDS: [[u16; 5]",
        rows.len(),
        &mut rows.iter().map(|(_, states)| {
            let mut bounds = [0usize; 5];
            for pos in 0..4 {
                bounds[pos + 1] = states.partition_point(|&(s, _)| s as usize / NUM_TAGS <= pos);
            }
            format!("{bounds:?}")
        }),
    );
    let total: usize = rows.iter().map(|(_, states)| states.len()).sum();
    array(
        "POSSEG_STATES: [u16",
        total,
        &mut rows
            .iter()
            .flat_map(|(_, states)| states.iter().map(|&(s, _)| s.to_string())),
    );
    array(
        "POSSEG_EMITS: [f64",
        total,
        &mut rows
            .iter()
            .flat_map(|(_, states)| states.iter().map(|&(_, p)| float(p))),
    );
    out.parse().unwrap()
}
