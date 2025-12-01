"""PyArrow to numpy converters for various data types."""
from abc import ABC, abstractmethod
from typing import Union, Tuple, Set, Optional
import numpy as np
import pyarrow as pa

from ..filters.data_filter import InvalidDataFilter


class ArrowConverter(ABC):
    """Base class for PyArrow array converters."""

    @abstractmethod
    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> Union[np.ndarray, list, Tuple[np.ndarray, Set[int]]]:
        """Convert PyArrow array to appropriate Python type.

        Args:
            column_array: PyArrow array to convert
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            Converted data (type depends on converter implementation)
        """
        pass

    @staticmethod
    def _to_numpy_safe(column_array: pa.Array) -> np.ndarray:
        """Convert PyArrow array to numpy with fallback.

        Args:
            column_array: PyArrow array to convert

        Returns:
            Numpy array
        """
        try:
            return column_array.to_numpy(zero_copy_only=True)
        except (pa.ArrowInvalid, ValueError):
            return column_array.to_numpy(zero_copy_only=False)

    @staticmethod
    def _ensure_contiguous(arr: np.ndarray) -> np.ndarray:
        """Ensure array is C-contiguous.

        Args:
            arr: Numpy array

        Returns:
            C-contiguous array
        """
        return arr if arr.flags['C_CONTIGUOUS'] else np.ascontiguousarray(arr)


class PrimitiveArrayConverter(ArrowConverter):
    """Converter for primitive types (int, float, bool, etc.)."""

    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> np.ndarray:
        """Convert primitive PyArrow array to numpy array.

        Args:
            column_array: PyArrow array with primitive type
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            Numpy array (filtered if invalid_indices provided)
        """
        arr = self._to_numpy_safe(column_array)

        if invalid_indices:
            filter_obj = InvalidDataFilter(invalid_indices)
            return filter_obj.apply_to_array(arr)

        return self._ensure_contiguous(arr)


class ListArrayConverter(ArrowConverter):
    """Converter for list/array types."""

    def __init__(self, embedding_columns: Optional[Set[str]] = None):
        """Initialize converter.

        Args:
            embedding_columns: Set of embedding column names (need special handling)
        """
        self.embedding_columns = embedding_columns or set()

    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, Set[int]]]:
        """Convert list PyArrow array to numpy array.

        Args:
            column_array: PyArrow array with list type
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            For embedding column: (numpy array, set of invalid indices)
            For other columns: numpy array (filtered if invalid_indices provided)
        """
        arr = self._to_numpy_safe(column_array).tolist()

        # Special handling for embedding columns
        if column_name in self.embedding_columns:
            return self._convert_embedding_array(arr)

        # Apply filtering if needed
        if invalid_indices:
            filter_obj = InvalidDataFilter(invalid_indices)
            arr = filter_obj.apply_to_list(arr)

        # Convert to typed numpy array
        array_type = column_array.type
        result = np.asarray(arr, dtype=array_type.value_type.to_pandas_dtype())
        return self._ensure_contiguous(result)

    def _convert_embedding_array(self, arr: list) -> Tuple[np.ndarray, Set[int]]:
        """Convert embedding array and identify invalid entries.

        Args:
            arr: List of embeddings

        Returns:
            Tuple of (valid embeddings array, set of invalid indices)
        """
        valid_embeddings = []
        invalid_idx = set()

        for i, emb in enumerate(arr):
            if emb is None or not isinstance(emb, (list, np.ndarray)) or len(emb) == 0:
                invalid_idx.add(i)
            else:
                valid_embeddings.append(emb)

        return np.array(valid_embeddings, dtype=object), invalid_idx


class StringArrayConverter(ArrowConverter):
    """Converter for string types."""

    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> list:
        """Convert string PyArrow array to list of strings.

        Args:
            column_array: PyArrow array with string type
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            List of strings (filtered if invalid_indices provided)
        """
        arr = self._to_numpy_safe(column_array)
        result = arr.tolist()

        if invalid_indices:
            filter_obj = InvalidDataFilter(invalid_indices)
            result = filter_obj.apply_to_list(result)

        return result


class NullArrayConverter(ArrowConverter):
    """Converter for null types."""

    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> list:
        """Convert null PyArrow array to list of None values.

        Args:
            column_array: PyArrow array with null type
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            List of None values (filtered if invalid_indices provided)
        """
        arr = self._to_numpy_safe(column_array)
        result = arr.tolist()

        if invalid_indices:
            filter_obj = InvalidDataFilter(invalid_indices)
            result = filter_obj.apply_to_list(result)

        return result


class StructArrayConverter(ArrowConverter):
    """Converter for struct types (converted to dicts)."""

    def convert(
        self, column_array: pa.Array, column_name: str, invalid_indices: Optional[Set[int]] = None
    ) -> np.ndarray:
        """Convert struct PyArrow array to numpy array of dicts.

        Args:
            column_array: PyArrow array with struct type
            column_name: Name of the column
            invalid_indices: Optional set of indices to filter out

        Returns:
            Numpy object array containing dicts (filtered if invalid_indices provided)
        """
        result = []
        for item in column_array:
            if item is None or not item.is_valid:
                result.append(None)
            else:
                item_list = item.as_py()
                result.append(item_list if item_list is not None else None)

        result_array = np.array(result, dtype=object)

        if invalid_indices:
            filter_obj = InvalidDataFilter(invalid_indices)
            result_array = filter_obj.apply_to_array(result_array)

        return self._ensure_contiguous(result_array)
