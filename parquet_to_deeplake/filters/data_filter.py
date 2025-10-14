"""Data filtering utilities for invalid data handling."""
from typing import Union, List, Set
import numpy as np


class InvalidDataFilter:
    """Handles filtering of invalid data based on index sets."""

    def __init__(self, invalid_indices: Set[int]):
        """Initialize filter with set of invalid indices.

        Args:
            invalid_indices: Set of indices to filter out
        """
        self.invalid_indices = invalid_indices

    def apply_to_array(self, arr: np.ndarray) -> np.ndarray:
        """Apply filter to numpy array.

        Args:
            arr: Numpy array to filter

        Returns:
            Filtered numpy array with invalid indices removed
        """
        if not self.invalid_indices:
            return arr

        valid_mask = np.ones(len(arr), dtype=bool)
        invalid_array = np.array(list(self.invalid_indices), dtype=np.intp)
        valid_mask[invalid_array] = False

        filtered = arr[valid_mask]
        return np.ascontiguousarray(filtered) if not filtered.flags['C_CONTIGUOUS'] else filtered

    def apply_to_list(self, data: List) -> List:
        """Apply filter to Python list.

        Args:
            data: List to filter

        Returns:
            Filtered list with invalid indices removed
        """
        if not self.invalid_indices:
            return data

        valid_mask = np.ones(len(data), dtype=bool)
        invalid_array = np.array(list(self.invalid_indices), dtype=np.intp)
        valid_mask[invalid_array] = False

        return [data[i] for i, is_valid in enumerate(valid_mask) if is_valid]

    def apply(self, data: Union[np.ndarray, List]) -> Union[np.ndarray, List]:
        """Apply filter to data (auto-detects type).

        Args:
            data: Data to filter (numpy array or list)

        Returns:
            Filtered data
        """
        if isinstance(data, np.ndarray):
            return self.apply_to_array(data)
        elif isinstance(data, list):
            return self.apply_to_list(data)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
