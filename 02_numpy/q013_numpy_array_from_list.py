"""Q013: Create a NumPy array from a Python list."""

from typing import Any
import numpy as np


def list_to_array(values: list[Any], dtype: np.dtype[Any] | type | None = None) -> np.ndarray:
    """Convert a Python list (1D or nested) into a NumPy ndarray."""
    return np.asarray(values, dtype=dtype)


if __name__ == "__main__":
    arr_1d = list_to_array([1, 2, 3, 4])
    assert isinstance(arr_1d, np.ndarray)
    assert arr_1d.shape == (4,)
    assert np.array_equal(arr_1d, np.array([1, 2, 3, 4]))

    arr_2d = list_to_array([[1, 2], [3, 4]], dtype=float)
    assert arr_2d.shape == (2, 2)
    assert arr_2d.dtype == np.float64
