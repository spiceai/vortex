// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compresses the values of a column's dictionary runs, which share the choice of a scheme.

use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::VortexSessionExecute;
use vortex_array::expr::stats::Stat;
use vortex_btrblocks::RunChoice;
use vortex_btrblocks::RunCompressor;
use vortex_error::VortexResult;
use vortex_io::session::RuntimeSessionExt;
use vortex_session::VortexSession;

use crate::layouts::compressed::compute_chunk_stats;

/// Makes the choices for the values of one column's runs, which it sees in order.
///
/// A run that is due for a search is compressed right here. So every later run is handed its
/// choice, and no run waits for another one.
pub(super) struct RunChoices {
    compressor: RunCompressor,
    next: usize,
    last: Option<RunChoice>,
}

/// The values of a run.
pub(super) enum RunValues {
    /// To be written as they are, or the error of their compression.
    Ready(VortexResult<ArrayRef>),
    /// To be compressed with the choice of an earlier run.
    Uncompressed(ArrayRef, RunCompressor, Option<RunChoice>),
}

impl RunChoices {
    pub(super) fn new(compressor: RunCompressor) -> Self {
        Self {
            compressor,
            next: 0,
            last: None,
        }
    }

    /// Takes the values of the column's next run, in column order.
    pub(super) fn next_run(&mut self, values: ArrayRef, ctx: &mut ExecutionCtx) -> RunValues {
        let run = self.next;
        self.next += 1;
        if !self.compressor.is_due(run) {
            let compressor = self.compressor.clone();
            return RunValues::Uncompressed(values, compressor, self.last.clone());
        }
        let compressed = compress(&self.compressor, &values, None, ctx);
        RunValues::Ready(compressed.map(|(compressed, choice)| {
            // A run of equal values chooses nothing.
            self.last = choice.or_else(|| self.last.take());
            compressed
        }))
    }
}

impl RunValues {
    /// Compresses the values if that is still to be done.
    pub(super) async fn compress(self, session: &VortexSession) -> VortexResult<ArrayRef> {
        match self {
            Self::Ready(values) => values,
            Self::Uncompressed(values, compressor, choice) => {
                let mut ctx = session.create_execution_ctx();
                session
                    .handle()
                    .spawn_cpu(move || {
                        let (compressed, _) =
                            compress(&compressor, &values, choice.as_ref(), &mut ctx)?;
                        Ok(compressed)
                    })
                    .await
            }
        }
    }
}

fn compress(
    compressor: &RunCompressor,
    values: &ArrayRef,
    choice: Option<&RunChoice>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ArrayRef, Option<RunChoice>)> {
    let stats: Vec<Stat> = Stat::all().collect();
    compute_chunk_stats(values, &stats, ctx)?;
    compressor.compress(values, choice, ctx)
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_btrblocks::BtrBlocksCompressorBuilder;
    use vortex_error::VortexExpect;

    use super::*;
    use crate::test::SESSION;

    /// Runs 0, 9, 18, ... are compressed at once, and every other run is handed the last of their
    /// choices. Run 18 has equal values and so chooses nothing.
    #[test]
    fn every_run_is_handed_the_last_choice() -> VortexResult<()> {
        let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
            .unrestricted()
            .build()
            .run_compressor()
            .vortex_expect("plan reuse is on by default");
        let mut ctx = SESSION.create_execution_ctx();
        let mut choices = RunChoices::new(compressor.clone());
        let mut last = String::new();
        for run in 0..40_u32 {
            // The narrower the values, the better the ratio.
            let bound = if run == 18 { 1 } else { 5 << (run / 2) };
            let values: PrimitiveArray = (0..4096).map(|i| (i * 40_503) % bound).collect();
            let values = values.into_array();
            let own = format!("{:?}", compressor.compress(&values, None, &mut ctx)?.1);
            match choices.next_run(values, &mut ctx) {
                RunValues::Ready(compressed) => {
                    compressed?;
                    assert_eq!(run % 9, 0, "run {run}");
                    assert_eq!(own == "None", run == 18, "run {run}");
                    if run != 18 {
                        assert_ne!(own, last, "run {run}");
                        last = own;
                    }
                }
                RunValues::Uncompressed(_, _, choice) => {
                    assert_ne!(run % 9, 0, "run {run}");
                    assert_eq!(format!("{choice:?}"), last, "run {run}");
                }
            }
        }
        Ok(())
    }
}
