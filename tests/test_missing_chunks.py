from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr
import zarr.errors

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not hasattr(zarr.errors, "ChunkNotFoundError"),
    reason="zarr does not support read_missing_chunks",
)


@pytest.mark.parametrize("shards", [None, (4,)])
def test_missing_chunks(tmp_path: Path, shards: tuple[int] | None) -> None:
    with zarr.config.set({"codec_pipeline.strict": True}):
        a = zarr.create_array(
            tmp_path,
            shape=(12,),
            chunks=(2,) if shards else (4,),
            shards=shards,
            dtype="int32",
            fill_value=-1,
            config={"read_missing_chunks": False},
        )
    a[:2] = [1, 2]
    a[8:] = [3, 4, 5, 6]
    # An absent inner chunk of a present shard uses the fill value.
    np.testing.assert_array_equal(a[:4], [1, 2, -1, -1])
    np.testing.assert_array_equal(a[1:3], [2, -1])
    for selection in (slice(None), slice(3, 6), slice(6, 10)):
        with pytest.raises(zarr.errors.ChunkNotFoundError, match="chunk 'c/1'"):
            a[selection]


def test_missing_chunks_with_python_fallback(tmp_path: Path) -> None:
    a = zarr.create_array(
        tmp_path,
        shape=(8,),
        chunks=(4,),
        dtype="int32",
        config={"read_missing_chunks": False},
    )
    a[:4] = [1, 2, 3, 4]
    # A strided selection uses the Python pipeline.
    np.testing.assert_array_equal(a[:4:2], [1, 3])
    with pytest.raises(zarr.errors.ChunkNotFoundError, match="chunk 'c/1'"):
        a[::2]
