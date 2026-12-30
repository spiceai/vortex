// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use futures::StreamExt;
use futures::pin_mut;
use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::struct_::StructArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_array::dtype::FieldNames;
use vortex_array::field_path;
use vortex_array::stream::ArrayStreamExt;
use vortex_array::validity::Validity;
use vortex_btrblocks::ArrayAndStats;
use vortex_btrblocks::BtrBlocksCompressor;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CascadingCompressor;
use vortex_btrblocks::CompressorContext;
use vortex_btrblocks::Scheme;
use vortex_buffer::ByteBuffer;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;
use vortex_io::session::RuntimeSession;
use vortex_layout::layouts::compressed::CompressingStrategy;
use vortex_layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_layout::layouts::table::TableStrategy;
use vortex_layout::session::LayoutSession;
use vortex_session::VortexSession;

use crate::common::enable_all_registered_array_encodings;

static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    let session = VortexSession::empty()
        .with::<LayoutSession>()
        .with::<RuntimeSession>();

    vortex_file::register_default_encodings(&session);
    enable_all_registered_array_encodings(&session);

    session
});

#[tokio::test]
async fn test_file_roundtrip() {
    let mut ctx = SESSION.create_execution_ctx();
    // Create a simple roundtrip
    let nums = PrimitiveArray::from_iter((0..1024).cycle().take(16_384)).into_array();

    let a_array = StructArray::new(
        FieldNames::from(["raw", "compressed"]),
        vec![nums.clone(), nums.clone()],
        16_384,
        Validity::NonNullable,
    )
    .into_array();

    let b_array = PrimitiveArray::from_iter((1024..2048).cycle().take(16_384)).into_array();

    let data = StructArray::new(
        FieldNames::from(["a", "b"]),
        vec![a_array, b_array],
        16_384,
        Validity::NonNullable,
    )
    .into_array();

    // Create a writer which by default uses the BtrBlocks compressor for a.compressed, but leaves
    // the b and the a.raw columns uncompressed.
    let default_strategy = Arc::new(CompressingStrategy::new(
        FlatLayoutStrategy::default(),
        BtrBlocksCompressor::from_session(&SESSION),
    ));

    let writer = Arc::new(
        TableStrategy::new(Arc::new(FlatLayoutStrategy::default()), default_strategy)
            .with_field_writer(field_path!(a.raw), Arc::new(FlatLayoutStrategy::default()))
            .with_field_writer(field_path!(b), Arc::new(FlatLayoutStrategy::default())),
    );

    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .with_strategy(writer)
        .write(&mut bytes, data.to_array_stream())
        .await
        .expect("write");

    let bytes = ByteBuffer::from(bytes);
    let vxf = SESSION.open_options().open_buffer(bytes).expect("open");

    // Read the data back
    let stream = vxf
        .scan()
        .expect("scan")
        .into_stream()
        .expect("into_stream");

    pin_mut!(stream);

    let mut chunks = Vec::new();
    while let Some(next) = stream.next().await {
        let next = next.expect("next");
        chunks.push(next.clone());
        let next = next.execute::<StructArray>(&mut ctx).unwrap();
        let a = next
            .unmasked_field_by_name("a")
            .unwrap()
            .clone()
            .execute::<StructArray>(&mut ctx)
            .unwrap();
        let b = next.unmasked_field_by_name("b").unwrap();

        let raw = a.unmasked_field_by_name("raw").unwrap();
        let compressed = a.unmasked_field_by_name("compressed").unwrap();

        assert!(raw.is_canonical());
        assert!(!compressed.is_canonical());

        assert!(b.is_canonical());
        assert!(raw.nbytes() > compressed.nbytes());
    }
    let result = ChunkedArray::try_new(chunks, data.dtype().clone()).unwrap();
    assert_arrays_eq!(result, data, &mut ctx);
}

/// Regression test: writing a Dict<ListView> where the list has
/// Validity::Array(BoolArray) and the dict codes are nullable used to fail
/// with "Array vortex.fill_null does not support serialization".
#[tokio::test]
async fn test_dict_listview_validity_roundtrip() {
    let mut ctx = SESSION.create_execution_ctx();
    let elements = PrimitiveArray::from_iter(vec![1i32, 2, 3, 4, 5]).into_array();
    let offsets = PrimitiveArray::from_iter(vec![0u32, 2, 4]).into_array();
    let sizes = PrimitiveArray::from_iter(vec![2u32, 2, 1]).into_array();
    let list_validity = Validity::Array(BoolArray::from_iter([true, false, true]).into_array());
    let listview =
        ListViewArray::new(elements, offsets, sizes, list_validity, &mut ctx).into_array();

    let codes = PrimitiveArray::new(
        vortex_buffer::buffer![0u32, 0, 1, 0, 2],
        Validity::from_iter(vec![true, false, true, true, true]),
    )
    .into_array();

    let dict = DictArray::new(codes, listview).into_array();

    let data = StructArray::from_fields(&[("col", dict)])
        .expect("from_fields")
        .into_array();

    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .write(&mut bytes, data.to_array_stream())
        .await
        .expect("write should not fail with fill_null serialization error");

    let bytes = ByteBuffer::from(bytes);
    let vxf = SESSION.open_options().open_buffer(bytes).expect("open");

    let stream = vxf
        .scan()
        .expect("scan")
        .into_stream()
        .expect("into_stream");
    pin_mut!(stream);

    let chunk = stream
        .next()
        .await
        .unwrap()
        .expect("read back should succeed");
    vortex_array::assert_arrays_eq!(data, chunk, &mut SESSION.create_execution_ctx());
    assert!(stream.next().await.is_none(), "expected a single chunk");
}

/// Regression test: writing a zero-row table with a nullable struct column used to
/// panic in `CollectStrategy` ("must have visited at least one chunk").
#[tokio::test]
async fn test_write_empty_nullable_struct_column() {
    let inner = StructArray::new(
        FieldNames::from(["a"]),
        vec![PrimitiveArray::from_iter(Vec::<i32>::new()).into_array()],
        0,
        Validity::AllValid,
    )
    .into_array();

    let data = StructArray::new(
        FieldNames::from(["c0"]),
        vec![inner],
        0,
        Validity::NonNullable,
    )
    .into_array();

    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .write(&mut bytes, data.to_array_stream())
        .await
        .expect("writing an empty nullable struct column should not panic");

    let bytes = ByteBuffer::from(bytes);
    let vxf = SESSION.open_options().open_buffer(bytes).expect("open");
    let stream = vxf
        .scan()
        .expect("scan")
        .into_stream()
        .expect("into_stream");
    pin_mut!(stream);

    let mut rows = 0usize;
    while let Some(next) = stream.next().await {
        rows += next.expect("read back should succeed").len();
    }
    assert_eq!(rows, 0);
}

/// Writes `data` with the default strategy and an optional data block maximum, and returns the
/// file read back with its segment count.
async fn roundtrip_with_block_max(
    data: vortex_array::ArrayRef,
    max_bytes: Option<u64>,
) -> vortex_error::VortexResult<(vortex_array::ArrayRef, usize)> {
    let strategy = vortex_file::WriteStrategyBuilder::from_session(&SESSION)
        .with_data_block_max_bytes(max_bytes)
        .build();
    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .with_strategy(strategy)
        .write(&mut bytes, data.to_array_stream())
        .await?;
    let vxf = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(bytes))?;
    let segments = vxf.footer().segment_map().len();
    let read = vxf.scan()?.into_array_stream()?.read_all().await?;
    Ok((read, segments))
}

/// A data block maximum splits the blocks of a wide string column and changes no value: every
/// row, including nulls and rows of other columns, reads back as written.
#[tokio::test]
async fn test_data_block_max_bytes_roundtrip() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let rows = 20_000;
    let wide = vortex_array::arrays::VarBinViewArray::from_iter_nullable_str(
        (0..rows)
            .map(|i| (i % 97 != 0).then(|| format!("{i:08}-{}", "payload ".repeat(70 + i % 13)))),
    )
    .into_array();
    let ids = PrimitiveArray::from_iter(0..rows as i64).into_array();
    let data = StructArray::new(
        FieldNames::from(["id", "wide"]),
        vec![ids, wide],
        rows,
        Validity::NonNullable,
    )
    .into_array();

    let (default_read, default_segments) = roundtrip_with_block_max(data.clone(), None).await?;
    let (split_read, split_segments) =
        roundtrip_with_block_max(data.clone(), Some(256 * 1024)).await?;

    vortex_array::assert_arrays_eq!(default_read, data, &mut ctx);
    vortex_array::assert_arrays_eq!(split_read, data, &mut ctx);
    // ~600-byte rows: a 256 KiB maximum splits each 8,192-row block of `wide` into 256-row
    // blocks, so the file holds many more segments than without it.
    assert!(
        split_segments > default_segments * 4,
        "expected the maximum to split `wide`: {split_segments} segments vs {default_segments}"
    );
    Ok(())
}

/// Random bytes, `width` per row: no compression scheme shrinks them.
fn random_binary(rows: usize, width: usize, seed: u64) -> vortex_array::ArrayRef {
    let mut state = seed;
    let values: Vec<Vec<u8>> = (0..rows)
        .map(|_| {
            (0..width)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 56) as u8
                })
                .collect()
        })
        .collect();
    vortex_array::arrays::VarBinViewArray::from_iter_bin(values.iter().map(Vec::as_slice))
        .into_array()
}

/// Writes `data` with `max`, through BtrBlocks or a compressor that stores chunks as they are,
/// and returns the file size and its largest segment, checking the values read back.
async fn file_and_largest_segment(
    data: &vortex_array::ArrayRef,
    max: Option<u64>,
    pass_through: bool,
) -> vortex_error::VortexResult<(usize, u32)> {
    let mut builder =
        vortex_file::WriteStrategyBuilder::from_session(&SESSION).with_data_block_max_bytes(max);
    if pass_through {
        builder =
            builder.with_compressor(|chunk: &vortex_array::ArrayRef, _: &mut ExecutionCtx| {
                Ok(chunk.clone())
            });
    }
    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .with_strategy(builder.build())
        .write(&mut bytes, data.to_array_stream())
        .await?;
    let file_len = bytes.len();
    let vxf = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(bytes))?;
    let largest = vxf
        .footer()
        .segment_map()
        .iter()
        .map(|s| s.length)
        .max()
        .unwrap_or(0);
    let read = vxf.scan()?.into_array_stream()?.read_all().await?;
    vortex_array::assert_arrays_eq!(read, data.clone(), &mut SESSION.create_execution_ctx());
    Ok((file_len, largest))
}

/// Splitting a block must not store its whole data buffer in every piece: when nothing shrinks
/// the bytes (random binary, or a compressor that stores chunks as they are), each piece's
/// segment holds only its own rows. Covers a block split as it arrives and one rebuilt by
/// coalescing two separately allocated chunks.
#[tokio::test]
async fn split_blocks_of_incompressible_binary_store_only_their_rows()
-> vortex_error::VortexResult<()> {
    let one_block = random_binary(8192, 1000, 7);
    // 100-byte rows (~0.9 MiB, under the coalescing minimum), then 480-byte rows (~3.9 MiB).
    let coalesced = ChunkedArray::try_new(
        vec![random_binary(8192, 100, 11), random_binary(8192, 480, 13)],
        one_block.dtype().clone(),
    )?
    .into_array();
    let maximum: u64 = 4 << 20;
    for (name, data) in [("one block", &one_block), ("coalesced", &coalesced)] {
        for pass_through in [false, true] {
            let (plain, _) = file_and_largest_segment(data, None, pass_through).await?;
            let (split, largest) =
                file_and_largest_segment(data, Some(maximum), pass_through).await?;
            assert!(
                split <= plain + plain / 50,
                "{name}, pass-through {pass_through}: split file {split} bytes vs {plain}"
            );
            assert!(
                u64::from(largest) <= maximum,
                "{name}, pass-through {pass_through}: largest split segment {largest} bytes"
            );
        }
    }
    Ok(())
}

/// A multi-chunk table whose columns change shape between row blocks: nullable integers that
/// widen, strings with nulls, empty strings, mixed case and JSON, and a wide string column.
fn shifting_table(rows: usize) -> vortex_array::ArrayRef {
    let ids = PrimitiveArray::from_option_iter((0..rows as i64).map(|i| {
        (i % 13 != 0).then_some(if (i / 8192) % 3 == 2 {
            i << 30
        } else {
            i % 1000
        })
    }))
    .into_array();
    let names = vortex_array::arrays::VarBinViewArray::from_iter_nullable_str((0..rows).map(|i| {
        match (i / 8192) % 4 {
            0 => (i % 5 != 0).then(|| format!("Service-{}", i % 7)),
            1 => None,
            2 => Some(if i % 2 == 0 {
                String::new()
            } else {
                "MiXeD".to_string()
            }),
            _ => Some(format!(
                "{{\"Key\":\"v{}\",\"n\":{}}}",
                i % 11,
                i * 7919 % 100_003
            )),
        }
    }))
    .into_array();
    let wide = vortex_array::arrays::VarBinViewArray::from_iter_nullable_str(
        (0..rows)
            .map(|i| (i % 97 != 0).then(|| format!("{i:08}-{}", "payload ".repeat(30 + i % 13)))),
    )
    .into_array();
    StructArray::new(
        FieldNames::from(["id", "Name", "wide"]),
        vec![ids, names, wide],
        rows,
        Validity::NonNullable,
    )
    .into_array()
}

async fn write_bytes(
    data: &vortex_array::ArrayRef,
    builder: vortex_file::WriteStrategyBuilder,
) -> vortex_error::VortexResult<Vec<u8>> {
    let mut bytes = Vec::new();
    SESSION
        .write_options()
        .with_strategy(builder.build())
        .write(&mut bytes, data.to_array_stream())
        .await?;
    Ok(bytes)
}

static STRING_SEARCHES: AtomicUsize = AtomicUsize::new(0);

/// A scheme that never wins, and counts the searches of string chunks that estimate it.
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
            STRING_SEARCHES.fetch_add(1, Ordering::Relaxed);
        }
        CompressionEstimate::Verdict(EstimateVerdict::Skip)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> vortex_error::VortexResult<vortex_array::ArrayRef> {
        unreachable!("a skipped scheme is never compressed with")
    }
}

/// A column written as many dictionary runs searches for the encoding of its values less than a
/// third as often as when every run searches. It takes at most 1% more bytes, and the same ones in
/// every write.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dictionary_runs_share_their_encoding_choice() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    // Every line twice in a row, in 512-row stretches of short and long lines: 1 MiB of values
    // ends a run, so these 30 MiB make about 30 runs.
    let rows = 120_000;
    let lines = vortex_array::arrays::VarBinViewArray::from_iter_str((0..rows).map(|row| {
        let line = row as u64 / 2;
        let ids = if (line / 256).is_multiple_of(2) {
            8
        } else {
            48
        };
        let ids: String = (0..ids)
            .map(|id| {
                format!(
                    " {:016x}",
                    (line * 64 + id).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                )
            })
            .collect();
        format!("GET /api/v1/orders/{line} handled by checkout{ids}")
    }))
    .into_array();
    let data = StructArray::new(
        FieldNames::from(["line"]),
        vec![lines],
        rows,
        Validity::NonNullable,
    )
    .into_array();
    let builder = || {
        vortex_file::WriteStrategyBuilder::from_session(&SESSION)
            .with_dict_max_bytes(1 << 20)
            .with_btrblocks_builder(
                BtrBlocksCompressorBuilder::from_session(&SESSION)
                    .with_new_scheme(&StringSearchCounter),
            )
    };
    let without = write_bytes(&data, builder().with_plan_reuse(None)).await?;
    let searches_without = STRING_SEARCHES.swap(0, Ordering::Relaxed);
    let first = write_bytes(&data, builder()).await?;
    let searches = STRING_SEARCHES.swap(0, Ordering::Relaxed);
    assert!(
        searches_without >= 30,
        "too few searches to compare: {searches_without}"
    );
    assert!(
        searches * 3 < searches_without,
        "{searches} searches with reuse, {searches_without} without"
    );
    assert!(
        first.len() * 100 <= without.len() * 101,
        "{} bytes with reuse, {} without",
        first.len(),
        without.len()
    );
    for _ in 0..2 {
        assert!(
            write_bytes(&data, builder()).await? == first,
            "a rewrite changed the bytes"
        );
    }
    let read = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(first))?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(read, data, &mut ctx);
    Ok(())
}

/// With plan reuse (the default), a file reads back exactly as written and is byte-identical
/// from one write to the next, though its columns compress chunks concurrently.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plan_reuse_writes_are_lossless_and_deterministic() -> vortex_error::VortexResult<()> {
    let mut ctx = SESSION.create_execution_ctx();
    let data = shifting_table(100_000);
    let builder = || {
        vortex_file::WriteStrategyBuilder::from_session(&SESSION)
            .with_data_block_max_bytes(Some(256 * 1024))
    };
    let first = write_bytes(&data, builder()).await?;
    for _ in 0..3 {
        assert!(
            write_bytes(&data, builder()).await? == first,
            "a rewrite changed the bytes"
        );
    }
    let read = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(first))?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(read, data, &mut ctx);

    let without = write_bytes(&data, builder().with_plan_reuse(None)).await?;
    let read = SESSION
        .open_options()
        .open_buffer(ByteBuffer::from(without))?
        .scan()?
        .into_array_stream()?
        .read_all()
        .await?;
    assert_arrays_eq!(read, data, &mut ctx);
    Ok(())
}
