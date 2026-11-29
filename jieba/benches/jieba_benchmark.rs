use codspeed_criterion_compat::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use jieba_rs::{Jieba, KeywordExtract, TextRank, TfIdf, TokenizeMode};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::sync::LazyLock;

#[cfg(unix)]
#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);
static EMPTY_JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::empty);
static TFIDF_EXTRACTOR: LazyLock<TfIdf> = LazyLock::new(TfIdf::default);
static TEXTRANK_EXTRACTOR: LazyLock<TextRank> = LazyLock::new(TextRank::default);
static WEICHENG_TXT: &str = include_str!("../../examples/weicheng/src/weicheng.txt");
static SENTENCE: &str = "我是拖拉机学院手扶拖拉机专业的。不用多久，我就会升职加薪，当上CEO，走上人生巅峰。";

fn criterion_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("jieba");
    let dict_len = include_bytes!("../src/data/dict.txt").len() as u64;
    group.throughput(Throughput::Bytes(dict_len));
    group.bench_function("new", |b| {
        b.iter(|| {
            black_box(Jieba::new());
        })
    });
    group.finish();

    // The one-time POS model build that the first `tag` call pays.
    let mut group = c.benchmark_group("jieba");
    group.bench_function("posseg_load", |b| {
        b.iter(|| black_box(jieba_rs::__bench_load_posseg_data()))
    });
    group.finish();

    let mut group = c.benchmark_group("cut");
    group.throughput(Throughput::Bytes(SENTENCE.len() as u64));
    group.bench_function("no_hmm", |b| b.iter(|| JIEBA.cut(black_box(SENTENCE), false)));
    group.bench_function("with_hmm", |b| b.iter(|| JIEBA.cut(black_box(SENTENCE), true)));
    // No dictionary: every character goes through the HMM, as for text
    // full of out-of-vocabulary words.
    group.bench_function("hmm_only", |b| b.iter(|| EMPTY_JIEBA.cut(black_box(SENTENCE), true)));
    group.bench_function("cut_all", |b| b.iter(|| JIEBA.cut_all(black_box(SENTENCE))));
    group.bench_function("cut_for_search", |b| {
        b.iter(|| JIEBA.cut_for_search(black_box(SENTENCE), true))
    });
    group.finish();

    let mut group = c.benchmark_group("tokenize");
    group.throughput(Throughput::Bytes(SENTENCE.len() as u64));
    group.bench_function("default_mode", |b| {
        b.iter(|| JIEBA.tokenize(black_box(SENTENCE), TokenizeMode::Default, true))
    });
    group.bench_function("search_mode", |b| {
        b.iter(|| JIEBA.tokenize(black_box(SENTENCE), TokenizeMode::Search, true))
    });
    group.finish();

    let mut group = c.benchmark_group("jieba");
    group.throughput(Throughput::Bytes(SENTENCE.len() as u64));
    group.bench_function("tag", |b| b.iter(|| JIEBA.tag(black_box(SENTENCE), true)));
    group.bench_function("tag_with_oov", |b| {
        b.iter(|| JIEBA.tag(black_box("李小福是创新办主任也是云计算方面的专家"), true))
    });
    group.finish();

    let mut group = c.benchmark_group("keywords");
    group.throughput(Throughput::Bytes(SENTENCE.len() as u64));
    group.bench_function("tfidf", |b| {
        b.iter(|| TFIDF_EXTRACTOR.extract_keywords(&JIEBA, black_box(SENTENCE), 3, Vec::new()))
    });
    group.bench_function("textrank", |b| {
        b.iter(|| TEXTRANK_EXTRACTOR.extract_keywords(&JIEBA, black_box(SENTENCE), 3, Vec::new()))
    });
    group.finish();

    // Parallel throughput over a whole text. Each iteration is several
    // milliseconds of real work, so the number reflects segmentation rather
    // than rayon's fork-join and thread wake-up latency, which dominated when
    // the same short sentence was cut a thousand times.
    let mut group = c.benchmark_group("multithreaded");
    let lines: Vec<&str> = WEICHENG_TXT.lines().collect();
    group.throughput(Throughput::Bytes(WEICHENG_TXT.len() as u64));
    group.bench_function("single_thread", |b| {
        b.iter(|| {
            for line in &lines {
                black_box(JIEBA.cut(black_box(line), true));
            }
        })
    });
    group.bench_function("multi_thread", |b| {
        b.iter(|| {
            lines.par_iter().with_min_len(4).for_each(|line| {
                black_box(JIEBA.cut(black_box(line), true));
            });
        })
    });
    group.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
