# Spice patches carried on this fork

Spice-specific changes to Vortex exist only as commits on this fork's branches. When the
fork is re-cut for a new upstream version (`spiceai-52` → `53` → `54` → …), any patch that
is not deliberately carried forward is lost silently: nothing fails, the code reverts to
upstream behaviour, and the bug returns in the next release.

That has already happened. A reentrant-waker-drop use-after-free was fixed in
`vortex-io/src/runtime/single.rs` in January 2026 (#9) and **was** carried forward
correctly. The identical hazard in `vortex-io/src/runtime/handle.rs` was found three more
times (2026-07-13, 07-19, 07-21), each time fixed on a branch that was never merged, so it
reached **no** shipping branch and produced `SIGSEGV` crashes under ordinary task
cancellation in a released build.

It has happened twice. Arrow `Map` support (row 14) shipped on `spiceai-51`, `-52` and
`-53` and is absent from `-54`: `vortex-array/src/arrow/executor/map.rs` was dropped by the
merge that split `vortex-array/src/arrow` into the `vortex-arrow` crate, and no commit
records the deletion. Half of the patch — the `DType` alias — survived, which is why the
loss surfaced not as a build failure but as a runtime write error on a released build.

This file is the list that upgrade work checks against.

The list is relative to upstream Vortex `0.93.0` (tag `0.93.0`, `c1439e69b`).

**Loss** says how a missing patch shows up: `silent` means Spice still builds and behaves differently, `build`
means spiceai/spiceai no longer compiles, `none` means Spice does not depend on it. **Guard in spiceai/spiceai** is the
test in that repository that fails when the patch is missing, as defined in its ledger, [`docs/dev/fork_patches.md`](https://github.com/spiceai/spiceai/blob/trunk/docs/dev/fork_patches.md): `compiler` when the
build is the guard, `GAP` when there is none.
A fork-side `Verify` command does not replace the guard: a re-cut that drops the patch drops its test too.

## Convention

Follow what the DataFusion fork does:

- Create a **`spiceai-<version>-patches` branch** from each new version branch.
- Cherry-pick every patch below as an **individual commit — never squashed or batched**, so
  the next upgrade can enumerate exactly what needs porting.
- Perform a **patch audit** at every upgrade: for each patch, is it still needed, or did it
  land upstream?

`spiceai-53-patches` exists; there is no `spiceai-54-patches`. That gap is why the July 2026
work had nowhere to land.

## Tracked patches

`Verify` is run from the repository root and must succeed for the patch to be present.

Write these so they cannot pass on a tree that kept the comments and dropped the code —
match the `use` statement itself, not a mention of the crate. Prefer a test where one
exists: a grep proves presence, a test proves behaviour.

| # | Patch | Origin | Fixes | Verify | Loss | Guard in spiceai/spiceai | Upstream? |
|---|---|---|---|---|---|---|---|
| 0 | **This file** | — | Losing the patch list itself, which would defeat every row below | `test -f SPICE_PATCHES.md` | none | not applicable: this file | No |
| 1 | Tokio one-shot in `single.rs` | `b27e89af5` (#9, rebased from `96950b8c2`) | Reentrant waker drop → `"future still here when dropping"` panic / SIGSEGV | `grep -qE '^use tokio::sync::oneshot;$' vortex-io/src/runtime/single.rs` | silent (crash) | `crates/cayenne/tests/vortex_task_cancellation.rs` | No |
| 2 | Tokio one-shot for the spawned `Task` result channel | this change; supersedes `ea51ad3ea` | The same hazard on the `Handle::spawn`/`Task` cancellation path, unconditionally rather than behind the `tokio` feature | `grep -qE '^pub use tokio::sync::oneshot;$' vortex-io/src/runtime/handle.rs` **and** `cargo test -p vortex-io --features tokio --test cancel_stress` | silent (crash) | `crates/cayenne/tests/vortex_task_cancellation.rs` | No |
| 3 | Tokio one-shot for the segment-read result channel | this change | The same hazard on `ReadFuture`, which is polled and then dropped on cancellation | `grep -qE '^use vortex_io::runtime::oneshot;$' vortex-file/src/segments/source.rs` | silent (crash) | `crates/cayenne/tests/vortex_task_cancellation.rs` | No |
| 4 | Fixed-offset timezone resolution | `6cdea73d6` (#75), `5b4bee108` (#78) | Panic `failed to find time zone '+00:00'` for a `timestamptz` column | `test -f vortex-array/src/extension/datetime/timezone.rs` **and** `cargo test -p vortex-array --lib extension::datetime::timezone` | silent (panic) | `fixed_offset_timezone_column_survives_a_vortex_file_write` in `crates/cayenne/tests/fixed_offset_timezone_test.rs` | Partly — 0.93 resolves fixed offsets itself (`resolve_time_zone`) and refuses an unresolvable zone when the dtype is built. On `spiceai-55` 0.93 the upstream resolver delegates to this file's `resolve_timezone`, so `Display`, `unpack_native`, `is_utc_timezone` and dtype validation accept the same zones |
| 5 | Balance `list_contains` OR tree | `d694abda6` (#37) | Plan blowup on large `IN`-list filters | — | silent (crash) | `test_large_in_list_filter_pushdown_stays_evaluable` in `crates/vortex/src/persistent/mod.rs` | **Dropped at 0.93** — upstream rewrote `list_contains` around a prepared set (`PreparedSet`), so a constant list builds no OR tree. Guarded in spiceai/spiceai by `test_large_in_list_filter_pushdown_stays_evaluable` |
| 6 | Avoid session lock re-entry in writer init | `c536c9aed` (#29) | Deadlock in `vortex-file` writer initialisation | — | none | not applicable: dropped | **Dropped** — upstream rewrote writer initialisation to read the session once, and #8919 made the session registry lock-free |
| 7 | `vortex.date` → `vortex.timestamp` extension casts | `7e5b08151` (#28) | Missing cast between extension types | `cargo test -p vortex-array --lib arrays::extension::compute::cast` | silent | `test_date_to_timestamp_extension_cast` in `crates/vortex/src/persistent/mod.rs` | No — 0.93 still refuses the cast |
| 15 | `vortex.date` → `vortex.timestamp` **scalar** cast | `3c5246867` (#93) | Row 7 covers arrays only. A scan casts a file's `min`/`max` statistic — a scalar — through the same expression, and `Scalar::cast` routed an extension source through the *target's* storage type: `date[days]` failed the scan outright, and `date[ms]` shares `i64` with `timestamp[ns]`, so it silently returned an instant 10^6 too small and pruned files that held matching rows (spiceai/spiceai#13624) | `cargo test -p vortex-array --lib scalar::typed_view::extension::tests::test_ext_scalar_cast` | silent (wrong data) | `a_pushed_down_date_to_timestamp_cast_returns_the_matching_rows` and `a_pushed_down_date64_to_timestamp_cast_does_not_prune_the_matching_file` in `crates/vortex/src/persistent/mod.rs` | No — 0.93's `ExtScalar::cast` only casts to the storage type |
| 16 | Timestamp validation uses `storage_range`, and rendering never aborts | `3c5246867` (#93), `4539a2fa6` (#108) | `Timestamp` validated a storage value, and rendered one, by building a Jiff span from it, and a span's limits are not a timestamp's. They stop one short of `i64::MIN` nanoseconds — 1677-09-21, an instant a `timestamp[ns]` array holds — so a scalar built from such a column's statistic was refused although the array carried it. They also run *past* the last instant, and the unchecked constructors abort outside them, so `i64::MAX` seconds panicked rather than being reported. `unpack_native` checks `Timestamp::storage_range` (every `i64` since #108), which is also the range row 15's conversion targets. `Display` takes nanoseconds through `Timestamp::from_nanosecond`, whose range covers every `i64`, renders a count that denotes no instant as itself, and renders the UTC instant when a timezone does not resolve | `cargo test -p vortex-array --lib extension::datetime::timestamp` | silent (wrong data, load failure), and abort | `a_nanosecond_timestamp_scalar_spans_the_whole_i64_range`, `a_timestamp_count_that_is_not_an_instant_renders_instead_of_aborting` and `timestamps_at_the_type_limits_roundtrip_through_a_vortex_file` in `crates/vortex/src/persistent/mod.rs` (three ledger rows: the range check, every `i64` accepted, and datetime parts) | Partly — 0.93 (#10953) also accepts every `i64` and falls back to the raw count, but renders `i64::MIN` nanoseconds as a count and aborts on an unresolvable zone |
| 8 | N-ary `CASE WHEN` expression | `4bfa4331b` (#12), `df23c3797` | Expression support required by pushdown | — | none | not applicable: upstream code | Yes — upstream `case_when` |
| 9 | Unsupported pushdown node bubbles `TRUE` | `8044a8470` (#8) | Pushdown erroring instead of degrading to "keep row"; empty `IN` list | — | silent | `test_empty_in_list_conversion_produces_boolean_literal` and the `can_be_pushed_down` cases in `crates/vortex/src/convert/exprs.rs` | **Not fork state** — `vortex-datafusion` is vendored into spiceai/spiceai as `crates/vortex`; from 0.93 the fork carries upstream's `vortex-datafusion` unmodified |
| 10 | `UncompressedSizeInBytes` statistic handling | `6712e9ffa` (#3) | Incorrect statistic propagation | — | silent | `propagates_per_column_byte_size` in `crates/vortex/src/persistent/format.rs`, for the column size that spiceai/spiceai's vendored copy reports; row 33 is the part still carried here | Yes — 0.93 records `UncompressedSizeInBytes` in the default file statistics when the editions allow it (#10923) |
| 11 | Intra-file decode parallelism | `9d3aafb06`, `26b274c72` (#62) | Scan throughput on large chunk spans | `grep -q 'LayoutSubSplitting { max_rows: u64 }' vortex-layout/src/scan/split_by.rs` | silent (performance) | GAP: performance only | Yes — in upstream 0.93 (vortex-data/vortex#9043), and `split_by.rs` has no fork change. Spice's scan uses `SplitBy::Layout` and does not select `LayoutSubSplitting` |
| 12 | Restore lint checks on forks | `bb80c537b` | Fork CI not running lints | — (CI config) | none | not applicable: CI configuration | Mostly — 0.93's workflows fall back to `ubuntu-latest` off upstream's runner pool. The fork carries the `publish-dry-runs` fallback, fork timeouts and Miri/coverage nextest profiles, fork tool installs (`uv`, `cargo-minimal-versions`), upstream gating for `bench-codspeed-python`, `wasm-test`'s `ahash =0.8.12` pin (upstream #11876), a flatbuffer back-compat check against the base branch rather than `develop`, and every action pinned to a full commit SHA, without which the repository's policy refuses the job |
| 13 | `set_available_parallelism` | this change | Scan and writer fan-out sized from the machine's core count rather than what the host process is entitled to (spiceai/spiceai#12328) | `cargo test -p vortex-utils --test parallelism_declared --test parallelism_declared_too_late` | silent | `spicepod_cores_size_the_runtime_pools` in `bin/spiced/tests/cpu_budget.rs` | Proposed — additive, detection unchanged |
| 14 | Arrow `Map` alias | `1a6dc54f1` (`lukim/map`) | `Map` columns unwritable: `Array encoding not implemented for Arrow data type Map(...)` on every flush (spiceai/spiceai#13524) | `cargo test -p vortex-arrow --lib executor::map` | silent | `map_column_roundtrips_through_a_vortex_file` in `crates/vortex/src/persistent/mod.rs`, and `vortex_encodes_exactly_the_types_not_listed_as_unsupported` in `crates/cayenne/src/schema.rs` | Yes — 0.86.1 native `Map` (`#9111`) |
| 17 | Byte-capped data blocks for string/binary columns, with encodings chosen once per row block | `e5566746d` (#106) | A string or binary column is written in blocks of 8,192 rows whatever its row width, because `effective_block_len` sizes blocks only for fixed-width types; a ~3 KB/row JSON column gets ~12.5 MiB blocks, and a one-row lookup reads and copies a whole block (spiceai/spiceai#15323). `WriteStrategyBuilder::with_data_block_max_bytes` splits such a block into power-of-two row counts under the cap. Searching encodings on each small block costs several full compressions per block (a block of at most 1,024 rows is its own sample), so `CompressingStrategy::with_group_rows` and `CascadingCompressor::plan_for`/`compress_with_plan` choose encodings once per row block, on the sample the compressor would draw from the unsplit block, and apply them to its split blocks (a choice made on the first split block alone fits only it: incompressible rows ahead of JSON picked FSST for the JSON, +15% size and 2.4x `LIKE` CPU) | `cargo test -p vortex-layout --lib repartition::tests::a_block_size_maximum_splits_wide_strings_into_power_of_two_blocks` **and** `cargo test -p vortex-btrblocks --lib tests::a_replayed_plan_roundtrips_other_data_of_the_same_dtype` **and** `cargo test -p vortex-layout --lib compressed::tests::a_group_is_encoded_as_its_unsplit_data_would_be` **and** `cargo test -p vortex-file --test test_write_table test_data_block_max_bytes_roundtrip` | silent (performance) | `btrblocks_full_tier_splits_wide_string_blocks` in `crates/cayenne/src/provider/delta_encoding.rs`, and `a_point_read_of_a_wide_column_reads_one_capped_block` in `crates/vortex/src/persistent/opener.rs` | Proposed — additive; off unless the cap is set |
| 18 | Chunked reads skip chunks a known mask excludes | `e5566746d` (#106) | A point read of one row of a range fetched every capped block of it (spiceai/spiceai#15323) | `cargo test -p vortex-layout --lib chunked::reader::test::test_known_mask_skips_unselected_chunks` | silent (performance) | `a_point_read_of_a_wide_column_reads_one_capped_block` in `crates/vortex/src/persistent/opener.rs` | **Yes at 0.93** — upstream `MaskFuture::peek` and `ChunkedReader` skip the chunks a completed mask excludes; the fork's `MaskFuture::known` is gone |
| 19 | Constant `IN` lists: FSST answers membership on its codes, and a zone is falsified by the list's range and the gaps between its values | `f73241661`, `2f1a22ada`, `af1c5b301`, `6c9ffc507` (#95) | `IN` over an FSST column decompressed every row to compare it; a long sparse `IN` list falsified zones only by its range, so zones lying between list values were read | `cargo test -p vortex-fsst --lib compute::list_contains` **and** `cargo test -p vortex-expr --lib stats::rewrite::builtins::tests::rewrites_list_contains_falsifier` **and** `cargo test -p vortex-layout --test list_contains_pruning` **and** `cargo test -p vortex-array --test in_list_differential` | silent (wrong data, and panic) | `an_in_list_holding_a_null_still_answers_its_other_elements` in `crates/vortex/src/persistent/mod.rs`, and `pushed_down_filters_return_what_datafusion_returns` in `crates/vortex/src/persistent/pushdown_differential.rs` | Partly — 0.93's prepared set (`PreparedSet`) replaces the fork's hash probe, and its falsifier tests each element up to 16 and only the range past that. The fork keeps the FSST kernel (ported to `ListContainsOptions` and prepared sets) and the gap falsifier, which leaves out gaps between consecutive integers. The differential table was re-recorded at 0.93: a null needle answers null (SQL's `NULL IN (...)`), where it answered `false` |
| 20 | Absolute split concurrency, admitted lazily | `4e2d62654` (#87) | A scan's configured concurrency bounded execution but not registered reads — every split's reads were registered up front — and the per-worker multiplier read the machine's cores, so a caller sizing a memory reservation per in-flight split under-reserved | `cargo test -p vortex-layout --lib scan::repeated_scan::tests::absolute_concurrency_bounds_registered_splits` **and** `cargo test -p vortex-layout --lib scan::scan_builder::test::into_stream_bounds_registered_splits` **and** `cargo test -p vortex-layout --lib scan::repeated_scan::tests::scan_starts_one_task_per_split` | build, and silent (memory) | compiler for the method, which `crates/vortex/src/persistent/opener.rs` calls; GAP for the lazy admission: a guard needs the count of registered splits, which the opener does not expose | No — 0.93 builds every split eagerly except for a filtered limit. Re-implemented at 0.93 on upstream's row-limit scan: each split is built inside its one task as the buffer admits it (off the poller, as upstream requires), a limit is reserved in split order, and preparation primes the first admitted wave so its I/O starts early |
| 21 | Flat reader shares in-flight and live decoded arrays via weak references | `e09ec32c4` + this change | Overlapping subrange reads of one flat segment share a single request and live decoded array via `WeakArraySlot`, releasing the decoded array and backing segment once active owners drop | `cargo test -p vortex-layout --lib flat::reader::test::flat_subrange_regressed_query_patterns_reuse_segment_request` **and** `cargo test -p vortex-layout --lib flat::reader::test::flat_reader_releases_decoded_array_after_active_reads_drop` | silent (memory) | `layout_reader_releases_flat_and_dict_segments_after_reads_drop` in `crates/vortex/src/persistent/mod.rs` (shares a ledger row with row 23) | No |
| 22 | File statistics on top of each column's defaults | this change | 0.93 records no `Sum` in a file's statistics by default, and `with_file_statistics` replaces every column's defaults with one list, so asking for `Sum` also replaced a string column's byte-bounded min/max with unbounded ones that put whole values in the footer. spiceai/spiceai answers whole-table `SUM`/`AVG` from the file sum and needs it on every write. `VortexWriteOptions::with_additional_file_statistics` adds aggregates to each column's defaults, skipping the ones a dtype does not support | `cargo test -p vortex-file --lib tests::additional_file_statistics_add_to_each_columns_defaults` **and** `cargo test -p vortex-file --lib tests::an_additional_sum_is_absent_when_a_chunk_overflows` | silent (performance) | `a_written_file_records_its_column_sums` in `crates/vortex/src/persistent/sink.rs` | Proposed — additive |
| 23 | Weak in-flight and live sharing in `DictReader` plus `(Dict, Shared)` sparse take forwarding (`SharedDictTakeKernel`) | this change | `DictReader` shares in-flight futures and live decoded arrays via `WeakArraySlot` so decompressed dictionaries drop when active chunk reads finish; `SharedDictTakeKernel` delegates sparse `Utf8`/`Binary` takes (`codes * 4 < values`) to the source encoding's `TakeExecute` kernel without populating `Shared`'s cache, falling back to cached `Shared` canonicalization whenever the source kernel declines | `cargo test -p vortex-layout --lib dict::reader::tests::dict_reader_releases_values_and_evals_after_active_reads_drop` **and** `cargo test -p vortex-layout --lib arrays::shared::tests::shared_dict_take_kernel_` **and** `cargo test -p vortex-file --lib tests::shared_dict_take_kernel_onpair_` | silent (memory) | `layout_reader_releases_flat_and_dict_segments_after_reads_drop` for the sharing, and `sparse_dict_over_shared_values_avoids_full_dictionary_materialization` for the sparse take, both in `crates/vortex/src/persistent/mod.rs` | No |
| 24 | Default string and binary min/max recorded exactly when they fit the byte bound | this change | A default `BoundedMax`/`BoundedMin` reads back `Inexact` even when it cut nothing, because its partial state does not say whether it did, so a query engine could not answer `MIN`/`MAX` of any string column from file statistics. The defaults are computed as the exact `Max`/`Min` and recorded as such when the value fits the default bound, and as the bounded aggregate, computed over that value, when it does not. spiceai/spiceai answers string `MIN`/`MAX` from the file statistics this produces. An exact min equal to the max also gives DataFusion a distinct count of one, so the expected plan of TPC-DS q70 (`vortex-sqllogictest`) differs from upstream's | `cargo test -p vortex-layout --lib layouts::file_stats::tests::default_varlen_min_max_are_exact_when_they_fit_the_bound` **and** `cargo test -p vortex-file --lib tests::default_string_stats_are_exact_within_the_bound_after_reopening` | silent (performance) | `a_short_string_columns_footer_min_max_are_exact` in `crates/vortex/src/persistent/mod.rs` | Not yet — upstream's own comment on the defaults anticipated a bounded-aggregate V2 that records truncation in its partial state |
| 25 | A cached static filter's file-statistics proof is answered without a per-split future | this change | Since 0.93 (vortex-data/vortex#10894), file pruning builds a future and takes the proof cache's write lock on poll so it can recheck a dynamic filter when its producer changes. Later splits can reuse a static proof already cached by a polled future (spiceai/spiceai#15507). A cached prune returns a completed all-false mask. A cached keep delegates to the child and validates its mask length. Cold, dynamic, and failed proofs run in the pruning future | `cargo test -p vortex-file --lib v2::file_stats_reader::tests` (warm static proof, cold dynamic producer, child mask length, failed proof and nonzero-limit scan, dynamic refresh) **and** `cargo test -p vortex-file --lib tests::a_static_filter_returns_the_matching_rows_whatever_the_file_statistics_prove` | silent (performance) | `a_cached_file_statistics_proof_prunes_without_polling` in `crates/vortex/src/persistent/mod.rs` | Proposed |
| 26 | OnPair `LIKE` on the codes, backported from upstream | `798fcd4eb` (cherry-pick of vortex-data/vortex#11501) | Without it, `LIKE` on an OnPair string column decompresses every value before matching; on log text that decode and its allocations were most of a search's CPU | `cargo test -p vortex-onpair --lib compute::like` | silent (performance) | GAP: performance only | Yes, from 0.94.0: drop at the next upstream merge |
| 27 | Per-column plan reuse across chunks (`StatefulCompressor`, `PlanReuseOptions`, `CompressorPlugin::stateful`, `CompressingStrategy::with_stateful`, `WriteStrategyBuilder::with_plan_reuse`). A port of upstream vortex-data/vortex#13439 (stacked on #13435) to 0.93's `Scheme` API: every cascade node replays the scheme that last won there, if that scheme's estimate does not skip the chunk (as upstream asks it first), while its ratio stays within 10% of its baseline and it has replayed fewer than 8 times in a row, else searches afresh and keeps the smaller output; chunks compress concurrently against a snapshot and commit in chunk order, so output is deterministic. Not ported: upstream's per-scheme state (FSST symbol-table reuse), which needs upstream's `Encoded`/`StateUpdate` scheme API, and `PlanReuseScope`, upstream's way to share one column's state across dictionary runs (row 30 does that differently). An extension node also keeps its storage child's decisions, which upstream drops. As upstream, a child plan a scheme records through another scheme it calls directly (FoR's blocked bit-packing offsets) is not kept, and Variant core storage is not reused. With reuse on, `with_group_rows` (row 17) does not group: a replay checks its ratio, which row 17's unchecked replay did not | this change | Every data block of every column searches every candidate scheme (sampled compressions per candidate, then the same for each child), the largest CPU cost of a Cayenne maintenance write | `cargo test -p vortex-btrblocks --lib plan_reuse_tests` **and** `cargo test -p vortex-compressor --lib compressor::reuse` **and** `cargo test -p vortex-layout --lib compressed::tests::a_stateful_column_does_not_keep_a_first_chunk_choice_that_fits_later_chunks_worse` **and** `cargo test -p vortex-file --test test_write_table plan_reuse_writes_are_lossless_and_deterministic` | silent (performance) | `a_maintenance_write_reuses_encoding_choices_across_data_blocks` in `crates/cayenne/src/provider/delta_encoding.rs` | Not yet — #13439 is an open draft upstream; drop this row at the re-cut that includes it |
| 28 | A sample's winning scheme compresses it once | #119 | Within a sample, a candidate's estimate compresses the whole sample, since a sample is not sampled again. The winner's result was dropped and the winner compressed the same sample a second time, at every level of the cascade. The estimate's result is now the winner's. Only a `DeferredEstimate::Sample` result is reused: a winner chosen by a callback or an immediate verdict still compresses. An array that is not a sample is still compressed again after its estimate: schemes choose differently for a sample, so reusing it could change the file | `cargo test -p vortex-compressor --lib compressor::tests::compressing_a_sample_compresses_the_winner_once` **and** `cargo test -p vortex-compressor --lib compressor::tests::compressing_a_whole_array_does_not_reuse_its_estimate` **and** `cargo test -p vortex-compressor --lib compressor::tests::compressing_an_array_long_enough_to_sample_compresses_all_of_it_after_its_sample` (each checks the decoded values as well as the count) | silent (performance) | GAP: performance only | Not yet — additive |
| 29 | Per-column plan reuse (row 27) keeps a replay when the fresh search picks the scheme it replayed | this change | When a replay's ratio leaves the 10% band, or after 8 replays, the chunk is searched afresh. If the search picked the scheme that had just compressed the chunk, the chunk was compressed with it a second time for the same result, which could make reuse dearer than no reuse on a column whose neighbouring chunks compress very differently | `cargo test -p vortex-btrblocks --lib plan_reuse_tests::a_challenge_that_keeps_the_winner_compresses_the_chunk_once` | silent (performance) | `a_maintenance_write_compresses_no_data_block_again_for_reusing_its_encoding` in `crates/cayenne/src/provider/delta_encoding.rs` | Not yet — goes with row 27 |
| 30 | The dictionary runs of one column share the choice of encoding for their values (`CascadingCompressor::run_compressor`, `DictStrategy::with_run_compressor`) | this change | A dictionary-encoded column is written in runs, and the values of each run are a stream of one chunk. Per-column plan reuse (row 27) never sees a second chunk there, so every run searches every string scheme, which takes much of the CPU of writing text. With the default options every ninth run is now due for a search. The dictionary writer sees the runs in order and hands that search to the CPU pool, so the task that polls the column's dictionary stream goes on to the next runs at once. The runs after it, up to the next search, wait for its scheme before they compress; a run of equal values or a failed search chooses nothing, and the runs after it keep the scheme before it. A run also searches if its ratio is more than a third below that search's, or if no search has chosen a scheme. Only the scheme of the values themselves is shared: their children choose afresh in every run, because they depend on each run's values. The output is deterministic. The dictionary writer compresses the values itself, with BtrBlocks compressors only; an opaque `CompressorPlugin` compresses every run on its own as before. Upstream's `PlanReuseScope` shares whole plans and its output depends on scheduling | `cargo test -p vortex-btrblocks --lib plan_reuse_tests` **and** `cargo test -p vortex-layout --lib dict::` (including `dict::runs::tests::a_due_search_runs_on_the_cpu_pool_and_does_not_hold_up_the_runs_after_it`) **and** `cargo test -p vortex-file --test test_write_table dictionary_runs_share_their_encoding_choice` | silent (performance) | `a_maintenance_write_reuses_the_encoding_choice_across_dictionary_runs` in `crates/cayenne/src/provider/delta_encoding.rs` for the shared choice; GAP for the search on the CPU pool: performance only, and the bytes are the same either way | Not yet — goes with row 27 |
| 32 | Filtered columns stay decoded for the rest of their split (`FilterArrayPin`) | `7e2e5df4d` (#112) | Rows 21 and 23 release a decoded column as soon as no read holds it. A later filter or the projection of the same split then fetched and decoded that column again | `cargo test -p vortex-layout --lib scan::tasks` | build, and silent (performance) | `filtered_projected_scan_and_point_read_access_each_segment_once` in `crates/vortex/src/persistent/opener.rs` | No |
| 33 | A dictionary take keeps the source's `UncompressedSizeInBytes` and `IsConstant` statistics, as estimates | `a9ef29dea`, `315abb8b0` | Upstream's take keeps only the minimum and maximum, so the size estimate of the values is lost after a take | `grep -q 'Stat::UncompressedSizeInBytes' vortex-array/src/arrays/dict/take.rs` | silent (unverified, by reading) | GAP: no ledger row | No |
| 34 | `GoosefsStore` accepted in the Python `open()` types, and documentation fixes | `5db5650b6`, `300108037` | Type hints and comments only | `grep -q GoosefsStore vortex-python/python/vortex/file.py` | none (unverified, by reading): Spice does not build the Python bindings | GAP: no ledger row | No |
| 35 | `VortexSession::set`, an alias of `with_some` | `9b4bde99d` | What is left of the session-stored `WriteStrategyBuilder`, dropped at 0.93 | `grep -q 'pub fn set<V: VortexSessionVar>' vortex-session/src/session.rs` | none (unverified, by reading): no call found in spiceai/spiceai | GAP: no ledger row | No |

**0.93 re-cut (`spiceai-55` + `0.93.0`):** every row was checked against the merged tree, and its `Verify` command run. Also dropped: the session-stored `WriteStrategyBuilder` (`9b4bde99d`, #6) — 0.93 builds the strategy from the session's compressors, and spiceai/spiceai passes its strategy to the writer directly — and the per-`ExecutionCtx` kernel snapshot (`ccaa55627`), which 0.93 implements itself (`execute_parent_snapshot`).

**Confidence:** rows 1–4, 13 and 14 are verified against the branches. Rows 5–12 are seeded from an
audit of non-merge commits on `spiceai-54` authored by Spice engineers; their descriptions
come from commit subjects rather than from reading each diff, and some may be upstream
cherry-picks rather than Spice patches. Anyone touching a row should confirm it and fill in
its `Verify` command.

## Every commit

Each non-merge commit on this line over `0.93.0`, by the row it belongs to. A commit that carries several patches is listed
under each.

| Row | Commits |
|---|---|
| 0 | `53b08c10c`, `1f29cde3b`, `75d81931f`, `9fd253970` |
| 1 | `b27e89af5` |
| 2, 3 | `53b08c10c` |
| 4 | `6cdea73d6`, `5b4bee108`, `e4fe6fa07` (test names) |
| 5 | `d694abda6` |
| 6 | `c536c9aed` |
| 7 | `7e5b08151`, `1a6dc54f1`, `d41e094cf`, `3c5246867` |
| 8 | `4bfa4331b`, `2e5af89e8`, `3e77695f4`, `0259de9cd`, `2b65b68c0` |
| 9 | `8044a8470`, `f46666c8a`, `995c5e39f`, `8aedcb4de` |
| 10 | `6712e9ffa` |
| 11 | `26b274c72` |
| 12 | `bb80c537b`, `b5498e8e1`, `8d2efe7a7`, `300108037`, `e4fe6fa07`, `169e84efe`, `8b0f3368c` |
| 13 | `579c9962d`, `a70767284`, `92284354f` |
| 14 | `1a6dc54f1`, `840e746a9`, `3e7fa40d3`, `d41e094cf` |
| 15 | `3c5246867` |
| 16 | `3c5246867`, `4539a2fa6` |
| 17, 18 | `e5566746d` |
| 19 | `f73241661`, `aff66352b`, `af1c5b301`, `2f1a22ada`, `95d40c8bb`, `6c9ffc507` |
| 20 | `4e2d62654`, `d5b5e7d35` |
| 21 | `e09ec32c4`, `e4fe6fa07` |
| 22 | `647e50874` |
| 23 | `e4fe6fa07` |
| 24 | `cd26cd924`, `f75c852cb` |
| 25 | `84add30d5` |
| 26 | `798fcd4eb` |
| 27 | `8676b9b62`, `55764c55d`, `0776d781d` |
| 28 | `810e55c13`, `685d8daf3`, `d3465e127`, `685d6dbf2`; `304d48d1a`, `ede9eb620`, `3020ef899` and `f273743f5` only remove, restore and remove again a second change |
| 29 | `c348ccbec` |
| 30 | `f26e5a54b`, `685d6dbf2` |
| 32 | `7e2e5df4d` |
| 33 | `a9ef29dea`, `315abb8b0` |
| 34 | `5db5650b6` (its `min_max` error for unions is upstream code in 0.93), `300108037` |
| 35 | `9b4bde99d` |
| none: `vortex-datafusion`, which spiceai/spiceai vendors as `crates/vortex` | `995c5e39f`, `8aedcb4de`, `c55e9c0b9`, `222e5134b`, `3a7ae8a1f`, `30810fb1c`, `5baa218e5`, `2e9b9c4e8`, `31e5a44f4`, `bbc10decc`, `0259de9cd`, `2b65b68c0`, `8a09bc796` |
| none: kernel snapshot, which 0.93 implements itself | `ccaa55627`, `ab4f0b177` |
| none: session-stored `WriteStrategyBuilder`, dropped at 0.93 | `9b4bde99d`, `d8b806b63` (#6) |
| none: `log` dependency of `vortex-io`, no longer different from upstream | `a263f0248`, `3e251fb00`, `42648c64e` |
| none: upstream commits picked early, part of 0.93 | `68badd689` (vortex-data/vortex#8672), `ea3890528` (vortex-data/vortex#8895) |

Row 31 is left free: the DataFusion 56 line uses that number.

The decimal to floating-point cast that applies the scale (#51) is upstream code since 0.86.1 and has no commit here. Its
guard stays: `test_decimal_to_float_cast_applies_scale` in `crates/vortex/src/persistent/mod.rs` in spiceai/spiceai.

## Known remaining exposure

The `oneshot` crate is still used elsewhere, and the same hazard applies anywhere a receiver
is polled and then dropped while its sender completes:

- `vortex-layout/src/layouts/dict/writer.rs` awaits `values_rx` inside a future handed to a
  consumer, and the sender explicitly handles `"values receiver dropped"`, so the window
  exists. Whether a consumer polls and then drops it is unproven — audit before assuming it
  is safe.
- `vortex-file/src/read/driver.rs` creates channels only inside `#[cfg(test)]`, and drops
  those receivers without polling, so it is not exposed.

## Unlanded work

These branches carry changes that exist on no shipping branch. Each should be landed or
explicitly closed out with a reason, then reflected above. No pull requests exist for any of
them, so none is currently owned.

| Branch | Commit | What it is |
|---|---|---|
| `sgrebnov/cold-stall-vortex-oneshot-handle` | `ea51ad3ea` (branch tip) | The `handle.rs` receiver swap — superseded by row 2 |
| `sgrebnov/cold-stall-vortex-dumper` | `051470dc9` (ancestor; tip is `2e52f5cd0`) | Tokio one-shot for the spawned-task result channel; overlaps row 2. The branch tip also carries an unrelated kanal bump, so cherry-pick rather than merge |
| `spiceai-54-tokio-channels` | `1551a2ae8` (branch tip) | Replaces `kanal` and `oneshot`-crate waits in the **write path** with tokio primitives. **Not covered by rows 2–3** — same hazard class, different sites |
| `sgrebnov/cold-stall-vortex-diag` | — | Diagnostics for the same investigation |
| `spiceai-54-kanal-fix`, `spiceai-54-vortex-0.75.0` | — | Untriaged |

## Upgrade checklist

1. Carry this file forward first, then create **`spiceai-<new>-patches`** from the new
   version branch.
2. Cherry-pick every tracked patch as an individual commit. Never squash.
3. Run each `Verify` command against the new branch. A missing patch must be a recorded
   decision, not an omission.
4. For each patch, check whether it landed upstream in the new release; if so, drop it and
   note that here.
5. Update the table: new SHAs, new upstream status.
6. Run `cargo test -p vortex-io --features tokio`. The `cancel_stress` test is the
   mechanical guard for row 2 and fails, by crashing, if that patch is lost.

## Keeping the list honest

- A patch is tracked only once it has a `Verify` command that matches code rather than
  prose. Comments survive a bad re-cut; code does not.
- When adding a patch to this fork, add its row here in the same change.
