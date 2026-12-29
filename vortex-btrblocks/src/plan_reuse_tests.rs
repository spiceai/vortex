// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Plan reuse across the chunks of one column (`StatefulCompressor`), with the built-in schemes.

use std::cell::Cell;

use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::assert_arrays_eq;
use vortex_array::validity::Validity;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::Encoded;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_temporal::arrays::TemporalArray;
use vortex_temporal::datetime::TimeUnit;

use crate::ArrayAndStats;
use crate::BtrBlocksCompressor;
use crate::BtrBlocksCompressorBuilder;
use crate::CascadingCompressor;
use crate::CompressorContext;
use crate::PlanReuseOptions;
use crate::RunChoice;
use crate::SESSION;
use crate::Scheme;
use crate::SchemeExt;
use crate::SchemeId;
use crate::StatefulCompressor;
use crate::schemes::integer::BitPackingScheme;
use crate::schemes::string::OnPairScheme;

thread_local! {
    /// How many times [`SearchCounter`] was estimated on this thread: once per search of an
    /// integer node, and never by a replay.
    static SEARCHES: Cell<usize> = const { Cell::new(0) };
    /// How many times [`StringSearchCounter`] was estimated on this thread: once per search of a
    /// string chunk.
    static STRING_SEARCHES: Cell<usize> = const { Cell::new(0) };
    /// How many times [`SmallIntsOnly`] compressed on this thread.
    static SMALL_INTS_COMPRESSED: Cell<usize> = const { Cell::new(0) };
}

fn searches() -> usize {
    SEARCHES.with(Cell::get)
}

/// A scheme that never wins, and counts the searches that estimate it.
#[derive(Debug)]
struct SearchCounter;

impl Scheme for SearchCounter {
    fn scheme_name(&self) -> &'static str {
        "test.search_counter"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Primitive(primitive) if primitive.ptype().is_int())
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Samples estimate too; count only the search of the array itself.
        if !compress_ctx.is_sample() {
            SEARCHES.with(|searches| searches.set(searches.get() + 1));
        }
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unreachable!("a skipped scheme is never compressed with")
    }
}

/// [`SearchCounter`] for strings.
#[derive(Debug)]
struct StringSearchCounter;

impl Scheme for StringSearchCounter {
    fn scheme_name(&self) -> &'static str {
        "test.string_search_counter"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::VarBinView(_))
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        Vec::new()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if !compress_ctx.is_sample() {
            STRING_SEARCHES.with(|searches| searches.set(searches.get() + 1));
        }
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        unreachable!("a skipped scheme is never compressed with")
    }
}

fn counting_compressor() -> BtrBlocksCompressor {
    BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .with_new_scheme(&SearchCounter)
        .build()
}

fn stateful(compressor: &BtrBlocksCompressor) -> StatefulCompressor {
    compressor
        .0
        .stateful()
        .expect("plan reuse is on by default")
}

/// Integers drawn uniformly from `0..range`, seeded.
fn ints(rows: usize, range: u64, seed: u64) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(seed);
    PrimitiveArray::from_iter((0..rows).map(|_| rng.next_u64() % range)).into_array()
}

#[test]
fn a_column_replays_its_winner_until_the_challenge() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor();
    let chunks: Vec<ArrayRef> = (0..10).map(|seed| ints(4096, 1000, seed)).collect();

    // Without reuse, every chunk searches: the counter does see searches.
    let before = searches();
    for chunk in &chunks {
        compressor.compress(chunk, &mut ctx)?;
    }
    let stateless = searches() - before;
    assert!(stateless >= chunks.len(), "stateless searches: {stateless}");

    let mut column = stateful(&compressor);
    let mut per_chunk = Vec::new();
    for chunk in &chunks {
        let before = searches();
        let compressed = column.compress(chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
        per_chunk.push(searches() - before);
    }
    // Chunk 0 searches. Chunks 1..=8 replay (the default challenges after 8 replays), and
    // chunk 9 is challenged by a fresh search.
    assert!(per_chunk[0] > 0, "{per_chunk:?}");
    assert_eq!(&per_chunk[1..9], &[0; 8], "{per_chunk:?}");
    assert!(per_chunk[9] > 0, "{per_chunk:?}");
    Ok(())
}

/// Compresses `runs` as the dictionary runs of one column, each of which knows the choice of the
/// last run that was due for a search, and as chunks searched on their own. Returns the runs that
/// searched for their own scheme, and both outputs.
fn compress_runs(
    runs: &[ArrayRef],
    without: &[SchemeId],
) -> VortexResult<(Vec<usize>, Vec<ArrayRef>, Vec<ArrayRef>)> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .with_new_scheme(&StringSearchCounter)
        .exclude_schemes(without.iter().copied())
        .build();
    let searched = runs
        .iter()
        .map(|run| compressor.compress(run, &mut ctx))
        .collect::<VortexResult<_>>()?;
    let shared = compressor
        .0
        .run_compressor()
        .expect("plan reuse is on by default");
    let mut last: Option<RunChoice> = None;
    let mut searches = Vec::new();
    let mut outputs = Vec::new();
    for (index, run) in runs.iter().enumerate() {
        let before = STRING_SEARCHES.with(Cell::get);
        let earlier = last.as_ref().filter(|_| !shared.is_due(index));
        let (compressed, own) = shared.compress(run, earlier, &mut ctx)?;
        assert_arrays_eq!(compressed, run, &mut ctx);
        assert_eq!(own.is_some(), STRING_SEARCHES.with(Cell::get) > before);
        if shared.is_due(index) {
            last = own;
        }
        if STRING_SEARCHES.with(Cell::get) > before {
            searches.push(index);
        }
        outputs.push(compressed);
    }
    Ok((searches, outputs, searched))
}

/// 2,000 log lines that start with `text` and end with `ids` random ids.
fn log_lines(text: &str, ids: usize, rng: &mut StdRng) -> ArrayRef {
    VarBinViewArray::from_iter_str((0..2000).map(|_| {
        let ids: String = (0..ids)
            .map(|_| format!(" id={:016x}", rng.next_u64()))
            .collect();
        format!("{text}{ids}")
    }))
    .into_array()
}

/// Runs whose ratios differ by more than the 10% a stream allows, and which the same scheme
/// suits (OnPair, which would win only the longer lines, is left out), search once every nine runs, and are stored as a search of their own stores them.
#[test]
fn dictionary_runs_replay_the_scheme_of_the_run_itself() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(7);
    let text = "GET /api/v1/orders handled by checkout in 12 ms";
    let longer = format!("{text}, tenant=default region=west zone=a cached=no");
    let runs: Vec<ArrayRef> = (0..20)
        .map(|run| log_lines(if run % 3 == 0 { text } else { &longer }, 1, &mut rng))
        .collect();
    let (searches, outputs, searched) = compress_runs(&runs, &[OnPairScheme::default().id()])?;
    let ratio = |run: usize| runs[run].nbytes() as f64 / searched[run].nbytes() as f64;
    let drift = ratio(1) / ratio(0);
    assert!((1.12..1.2).contains(&drift), "{drift}");
    assert_eq!(searches, [0, 9, 18]);
    assert_eq!(shapes(&outputs), shapes(&searched));
    Ok(())
}

/// Runs 12 to 23 suit another scheme than the runs around them. The much worse ratio leads each
/// run to search until one is due and chooses for its own kind, so the stale scheme costs few
/// bytes.
#[test]
fn a_dictionary_run_with_a_much_worse_ratio_is_searched_afresh() -> VortexResult<()> {
    let mut rng = StdRng::seed_from_u64(7);
    let text = "GET /api/v1/orders handled by checkout in 12 ms, \
                tenant=default region=west zone=a cached=no";
    let runs: Vec<ArrayRef> = (0..30)
        .map(|run| log_lines(text, if (12..24).contains(&run) { 6 } else { 1 }, &mut rng))
        .collect();
    let (searches, outputs, searched) = compress_runs(&runs, &[])?;
    assert_ne!(searched[0].encoding_id(), searched[12].encoding_id());
    // Runs 0, 9, 18 and 27 are due, and run 18 chooses the scheme for its own kind. The better
    // ratios from run 24 on lead to no search.
    assert_eq!(searches, [0, 9, 12, 13, 14, 15, 16, 17, 18, 27]);
    let bytes = |runs: &[ArrayRef]| runs.iter().map(|run| run.nbytes()).sum::<u64>();
    let (shared, own) = (bytes(&outputs), bytes(&searched));
    assert!(shared * 100 <= own * 103, "{shared} bytes, {own} searched");
    Ok(())
}

/// Without a replay limit in the options, a stream searches again only when its ratio drifts. A
/// better ratio never leads a run to search, so runs keep a limit.
#[test]
fn dictionary_runs_always_search_again() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor()
        .0
        .with_plan_reuse(Some(PlanReuseOptions::default().with_challenge_after(None)));
    let shared = compressor.run_compressor().expect("plan reuse is on");
    let mut choice = None;
    let mut per_run = Vec::new();
    for run in 0..10 {
        let before = searches();
        let values = ints(4096, 1000, run as u64);
        let earlier = choice.as_ref().filter(|_| !shared.is_due(run));
        let (_, own) = shared.compress(&values, earlier, &mut ctx)?;
        choice = own.or(choice);
        per_run.push(searches() - before);
    }
    assert!(per_run[0] > 0 && per_run[9] > 0, "{per_run:?}");
    assert_eq!(&per_run[1..9], &[0; 8], "{per_run:?}");
    Ok(())
}

#[test]
fn a_challenge_that_keeps_the_canonical_array_reopens_the_window() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor();
    let mut column = stateful(&compressor);

    // Chunk 0 searches and chunks 1..=8 replay its winner, so the next chunk is due to be
    // challenged and the window narrows to that one chunk.
    for seed in 0..9 {
        let chunk = ints(4096, 1000, seed);
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
    }
    assert_eq!(column.snapshot().max_chunks().get(), 1);

    // Integers over the whole u64 range: no scheme beats the canonical array, so each chunk
    // is searched afresh, stays canonical, and the challenge records no new winner.
    for seed in 100..103 {
        let chunk = ints(4096, u64::MAX, seed);
        let before = searches();
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
        assert!(
            searches() > before,
            "chunk with seed {seed} was not searched afresh"
        );
        assert_eq!(
            compressed.nbytes(),
            chunk.nbytes(),
            "chunk with seed {seed} was compressed, so no scheme lost to the canonical array"
        );
        assert!(
            column.snapshot().max_chunks().get() > 1,
            "the window stays one chunk wide after an incompressible chunk (seed {seed})"
        );
    }
    Ok(())
}

#[test]
fn a_chunk_whose_ratio_drifts_is_searched_again() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor();
    let mut column = stateful(&compressor);
    let mut per_chunk = Vec::new();
    for chunk in [
        ints(4096, 16, 1),
        ints(4096, 16, 2),
        // A much wider range packs into many more bits: the replayed ratio drifts.
        ints(4096, u64::MAX >> 1, 3),
    ] {
        let before = searches();
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
        per_chunk.push(searches() - before);
    }
    assert_eq!(per_chunk[1], 0, "{per_chunk:?}");
    assert!(per_chunk[2] > 0, "{per_chunk:?}");
    Ok(())
}

#[test]
fn disabling_plan_reuse_makes_no_stateful_compressor() {
    let compressor = counting_compressor();
    assert!(
        compressor
            .0
            .clone()
            .with_plan_reuse(None)
            .stateful()
            .is_none()
    );
    assert!(
        compressor
            .0
            .clone()
            .with_plan_reuse(None)
            .run_compressor()
            .is_none()
    );
    let every_chunk = PlanReuseOptions::default().with_challenge_after(Some(0));
    assert!(
        compressor
            .0
            .clone()
            .with_plan_reuse(Some(every_chunk))
            .run_compressor()
            .is_none()
    );
    assert!(
        compressor
            .0
            .with_plan_reuse(Some(PlanReuseOptions::default()))
            .stateful()
            .is_some()
    );
    assert!(
        PlanReuseOptions::default()
            .with_max_ratio_deviation(1.0)
            .is_err()
    );
}

/// The encoding tree and size of each output, to compare runs.
fn shapes(outputs: &[ArrayRef]) -> Vec<(String, u64)> {
    outputs
        .iter()
        .map(|a| (a.display_tree_encodings_only().to_string(), a.nbytes()))
        .collect()
}

#[test]
fn a_window_commits_the_same_state_whatever_order_its_chunks_finish() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor();
    let chunks: Vec<ArrayRef> = (0..40)
        .map(|i| ints(2048, if i % 7 == 6 { 1 << 40 } else { 300 }, i))
        .collect();

    let mut run = |reverse: bool| -> VortexResult<Vec<ArrayRef>> {
        let mut column = stateful(&compressor);
        let mut outputs = Vec::new();
        let mut next = 0;
        while next < chunks.len() {
            let snapshot = column.snapshot();
            let window: Vec<usize> =
                (next..chunks.len().min(next + snapshot.max_chunks().get())).collect();
            let mut results: Vec<Option<_>> = window.iter().map(|_| None).collect();
            let order: Vec<usize> = if reverse {
                (0..window.len()).rev().collect()
            } else {
                (0..window.len()).collect()
            };
            for offset in order {
                results[offset] =
                    Some(snapshot.compress(offset, &chunks[window[offset]], &mut ctx)?);
            }
            let mut updates = Vec::new();
            for result in results {
                let (output, update) = result.expect("every offset compressed");
                outputs.push(output);
                updates.push(update);
            }
            column.commit(updates)?;
            next += window.len();
        }
        Ok(outputs)
    };

    let forward = run(false)?;
    let backward = run(true)?;
    assert_eq!(shapes(&forward), shapes(&backward));
    for (output, chunk) in forward.iter().zip(&chunks) {
        assert_arrays_eq!(output, chunk, &mut ctx);
    }
    Ok(())
}

#[test]
fn a_commit_rejects_foreign_stale_and_out_of_order_updates() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = counting_compressor();
    let chunk = ints(1024, 100, 9);

    let mut column = stateful(&compressor);
    column.compress(&chunk, &mut ctx)?;
    let snapshot = column.snapshot();
    assert!(snapshot.max_chunks().get() > 1);
    let (_, first) = snapshot.compress(0, &chunk, &mut ctx)?;
    let (_, second) = snapshot.compress(1, &chunk, &mut ctx)?;

    // Out of order.
    assert!(column.commit([second]).is_err());
    assert_eq!(column.chunks_committed(), 1);

    // From another compressor.
    let other = stateful(&compressor);
    let (_, foreign) = other.snapshot().compress(0, &chunk, &mut ctx)?;
    assert!(column.commit([foreign]).is_err());
    assert_eq!(column.chunks_committed(), 1);

    // Committed once, then stale.
    let (_, again) = snapshot.compress(0, &chunk, &mut ctx)?;
    column.commit([first])?;
    assert_eq!(column.chunks_committed(), 2);
    assert!(column.commit([again]).is_err());
    assert_eq!(column.chunks_committed(), 2);
    Ok(())
}

fn strings(values: impl IntoIterator<Item = Option<String>>) -> ArrayRef {
    VarBinViewArray::from_iter_nullable_str(values).into_array()
}

/// Chunks of one column whose values change shape between chunks: nulls, an all-null chunk,
/// empty strings, mixed case, JSON, and a sudden change of width.
fn string_chunks() -> Vec<ArrayRef> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut chunks = Vec::new();
    for round in 0..3 {
        chunks.push(strings(
            (0..2048).map(|i| (i % 5 != 0).then(|| format!("Service-{}", i % 7))),
        ));
        chunks.push(strings((0..2048).map(|_| None::<String>)));
        chunks.push(strings((0..2048).map(|i| {
            Some(if i % 2 == 0 {
                String::new()
            } else {
                "x".to_string()
            })
        })));
        chunks.push(strings((0..2048).map(|i| {
            Some(format!(
                "{{\"Key\":\"VaLuE-{}\",\"n\":{}}}",
                i % 11,
                rng.next_u32() % 1_000_000
            ))
        })));
        chunks.push(strings((0..2048).map(|_| {
            let len = rng.next_u32() % 200;
            Some(
                (0..len)
                    .map(|_| char::from(b'!' + u8::try_from(rng.next_u32() % 94).unwrap_or(0)))
                    .collect(),
            )
        })));
        chunks.push(strings((0..2048).map(|i| Some(format!("{round}-{i}")))));
    }
    chunks
}

#[test]
fn stateful_string_chunks_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let mut column = stateful(&compressor);
    for chunk in string_chunks() {
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
    }
    Ok(())
}

#[test]
fn stateful_nested_and_temporal_chunks_roundtrip() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .build();
    let mut structs = stateful(&compressor);
    let mut lists = stateful(&compressor);
    let mut times = stateful(&compressor);
    let mut nullable_ints = stateful(&compressor);
    for i in 0..20u64 {
        let rows = 1024;
        let range = if i % 6 == 5 { 1 << 50 } else { 1000 };
        let a = ints(rows, range, i);
        let names = strings((0..rows).map(|r| Some(format!("Name{}", (r as u64 + i) % 13))));
        let s = StructArray::from_fields(&[("a", a), ("Name", names)])?.into_array();
        let compressed = structs.compress(&s, &mut ctx)?;
        assert_arrays_eq!(compressed, s, &mut ctx);

        let offsets = PrimitiveArray::from_iter(
            (0..=rows).map(|r| i32::try_from(r * 2).vortex_expect("offset fits in i32")),
        )
        .into_array();
        let elements = ints(rows * 2, range, i + 100);
        let list =
            ListArray::try_new(elements, offsets, Validity::NonNullable, &mut ctx)?.into_array();
        let compressed = lists.compress(&list, &mut ctx)?;
        assert_arrays_eq!(compressed, list, &mut ctx);

        let base = 1_766_000_000_000_000i64 + i64::try_from(i).unwrap_or(0) * 1_000_000;
        let micros =
            PrimitiveArray::from_iter((0..rows as i64).map(|r| base + r * 37)).into_array();
        let temporal =
            TemporalArray::new_timestamp(micros, TimeUnit::Microseconds, Some("UTC".into()))
                .into_array();
        let compressed = times.compress(&temporal, &mut ctx)?;
        assert_arrays_eq!(compressed, temporal, &mut ctx);

        let nullable = PrimitiveArray::from_option_iter((0..rows as i64).map(|r| {
            (r % 3 != 0 || i % 4 == 3).then_some(r * i64::try_from(range % 97).unwrap_or(1))
        }))
        .into_array();
        let compressed = nullable_ints.compress(&nullable, &mut ctx)?;
        assert_arrays_eq!(compressed, nullable, &mut ctx);
    }
    Ok(())
}

/// Bit-packs integers under 1,000 and refuses larger ones in its estimate only: its `encode`
/// assumes the estimate was asked, as ALP-RD's does for `f16`.
#[derive(Debug)]
struct SmallIntsOnly;

fn all_small(data: &ArrayAndStats, exec_ctx: &mut ExecutionCtx) -> bool {
    data.array()
        .clone()
        .execute::<PrimitiveArray>(exec_ctx)
        .is_ok_and(|primitive| primitive.as_slice::<u64>().iter().all(|&v| v < 1000))
}

impl Scheme for SmallIntsOnly {
    fn scheme_name(&self) -> &'static str {
        "test.small_ints_only"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        matches!(canonical, Canonical::Primitive(primitive) if primitive.ptype() == vortex_array::dtype::PType::U64)
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        BitPackingScheme::v1().produced_encodings()
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(if all_small(data, exec_ctx) {
            // Win directly without competing on a trial of the sample.
            EstimateVerdict::Ratio(f64::MAX)
        } else {
            EstimateVerdict::Skip
        })
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        assert!(
            all_small(data, exec_ctx),
            "compressed with on data its estimate skips"
        );
        SMALL_INTS_COMPRESSED.with(|count| count.set(count.get() + 1));
        BitPackingScheme::v1().encode(data, compress_ctx, exec_ctx)
    }
}

#[test]
fn a_challenge_that_keeps_the_winner_compresses_the_chunk_once() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .with_new_scheme(&SmallIntsOnly)
        .build();
    let mut column = stateful(&compressor);
    let mut per_chunk = Vec::new();
    for seed in 0..12 {
        let before = SMALL_INTS_COMPRESSED.with(Cell::get);
        let chunk = ints(4096, 1000, seed);
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
        per_chunk.push(SMALL_INTS_COMPRESSED.with(Cell::get) - before);
    }
    // Chunk 9 is challenged, and the search picks the scheme that was just replayed.
    assert_eq!(per_chunk, [1; 12]);
    Ok(())
}

#[test]
fn a_chunk_the_winner_estimates_as_skip_is_not_replayed_with_it() -> VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
        .unrestricted()
        .with_new_scheme(&SmallIntsOnly)
        .build();
    let mut column = stateful(&compressor);
    for chunk in [
        ints(4096, 1000, 1),
        ints(4096, 1 << 40, 2),
        ints(4096, 1000, 3),
    ] {
        let compressed = column.compress(&chunk, &mut ctx)?;
        assert_arrays_eq!(compressed, chunk, &mut ctx);
    }
    Ok(())
}
