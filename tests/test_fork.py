from __future__ import annotations

import multiprocessing
from typing import TYPE_CHECKING

import numpy as np
import pytest
import zarr

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_fork_after_pipeline_use(tmp_path: Path) -> None:
    path = tmp_path / "array"
    values = np.arange(32, dtype=np.int32)
    array = zarr.create_array(path, shape=values.shape, chunks=(4,), dtype=values.dtype)
    array[:] = values
    np.testing.assert_array_equal(array[:], values)

    def check_child() -> None:
        with pytest.raises(RuntimeError, match="spawn"):
            array[:]
        with pytest.raises(RuntimeError, match="spawn"):
            array[:] = 0
        # A freshly opened array would still use the inherited worker pool.
        with pytest.raises(RuntimeError, match="spawn"):
            zarr.open_array(path, mode="r")[:]

    process = multiprocessing.get_context("fork").Process(target=check_child)
    process.start()
    try:
        process.join(timeout=10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
    np.testing.assert_array_equal(array[:], values)
