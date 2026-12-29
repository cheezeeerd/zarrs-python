use pyo3::PyResult;
use zarrs::array::{
    ArrayCodecTraits, CodecOptions, RecommendedConcurrency,
    concurrency::calc_concurrency_outer_inner,
};

use crate::{CodecPipelineImpl, chunk_item::ChunkItem, utils::PyCodecErrExt as _};

fn chunk_concurrency(
    num_chunks: usize,
    minimum: usize,
    maximum: usize,
    num_threads: usize,
) -> RecommendedConcurrency {
    // A zero limit is unconstrained. A smaller explicit cap takes precedence
    // over the preferred minimum, even when the minimum comes from the defaults.
    let mut upper = num_chunks;
    for limit in [maximum, num_threads] {
        if limit != 0 {
            upper = upper.min(limit);
        }
    }
    RecommendedConcurrency::new(minimum.min(upper)..upper)
}

pub trait ChunkConcurrentLimitAndCodecOptions {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions)>>;
}

impl ChunkConcurrentLimitAndCodecOptions for Vec<ChunkItem> {
    fn get_chunk_concurrent_limit_and_codec_options(
        &self,
        codec_pipeline_impl: &CodecPipelineImpl,
    ) -> PyResult<Option<(usize, CodecOptions)>> {
        let num_chunks = self.len();
        let Some(item) = self.first() else {
            return Ok(None);
        };

        let codec_concurrency = codec_pipeline_impl
            .codec_chain
            .recommended_concurrency(&item.shape, &codec_pipeline_impl.data_type)
            .map_codec_err()?;

        let chunks = chunk_concurrency(
            num_chunks,
            codec_pipeline_impl.chunk_concurrent_minimum,
            codec_pipeline_impl.chunk_concurrent_maximum,
            codec_pipeline_impl.num_threads,
        );
        let (chunk_concurrent_limit, codec_concurrent_limit) = calc_concurrency_outer_inner(
            codec_pipeline_impl.num_threads,
            &chunks,
            &codec_concurrency,
        );
        let codec_options = codec_pipeline_impl
            .codec_options
            .with_concurrent_target(codec_concurrent_limit);
        Ok(Some((chunk_concurrent_limit, codec_options)))
    }
}

#[test]
fn chunk_limits_bound_the_default_minimum() {
    for (count, maximum, threads, expected) in [
        (24, 2, 8, (2, 2)),
        (24, 8, 1, (1, 1)),
        (2, 8, 8, (2, 2)),
        (24, 6, 8, (4, 6)),
        (24, 8, 0, (4, 8)),
        (24, 0, 3, (3, 3)),
    ] {
        let chunks = chunk_concurrency(count, 4, maximum, threads);
        assert_eq!((chunks.min(), chunks.max()), expected);
    }
}
