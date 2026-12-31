#![cfg(all(feature = "textrank", feature = "default-dict"))]

use jieba_rs::{Jieba, KeywordExtract, KeywordExtractConfig, TextRank};

#[test]
fn filtered_prefix_keeps_keyword_distances_across_spill() {
    let jieba = Jieba::new();
    let text = "北京。上海北京。广州。上海深圳";
    for span in [0, 1, 2, 5, usize::MAX] {
        let extractor = TextRank::new(span, KeywordExtractConfig::default());
        let expected = extractor.extract_keywords(&jieba, text, 10, vec![]);
        assert!(expected.len() >= 3);
        // Put the first keywords on either side of the 256-token cutoff.
        for n in [253, 255, 256, 300] {
            let padded = format!("{}{text}", "。".repeat(n));
            let actual = extractor.extract_keywords(&jieba, &padded, 10, vec![]);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.keyword, b.keyword);
                assert_eq!(a.tag, b.tag);
                assert!((a.weight - b.weight).abs() <= 1e-4);
            }
        }
    }
}
