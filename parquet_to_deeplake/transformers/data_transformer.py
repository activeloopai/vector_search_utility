"""Data transformers for converting batch data to DeepLake format."""
from abc import ABC, abstractmethod
from typing import Dict, Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


class DataTransformer(ABC):
    """Base class for data transformers."""

    @abstractmethod
    def transform(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        """Transform batch data.

        Args:
            batch_data: Raw batch data

        Returns:
            Transformed data ready for insertion
        """
        pass


class DeepLakeTransformer(DataTransformer):
    """Transforms batch data into DeepLake format."""

    def __init__(self, config: 'SchemaConfig'):
        """Initialize transformer.

        Args:
            config: Schema configuration object
        """
        self.config = config

    def transform(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        """Transform batch data into DeepLake format.

        Args:
            batch_data: Raw batch data with converted arrays

        Returns:
            Dictionary with properly formatted data for all columns
        """
        # Get batch size from the first available column
        first_col = next(iter(batch_data.keys()))
        batch_size = len(batch_data[first_col])

        result = {}

        # Add columns by type
        self._add_string_columns(result, batch_data, batch_size)
        self._add_timestamp_columns(result, batch_data, batch_size)
        self._add_integer_columns(result, batch_data, batch_size)
        self._add_long_columns(result, batch_data, batch_size)
        self._add_float_columns(result, batch_data, batch_size)
        self._add_double_columns(result, batch_data, batch_size)
        self._add_boolean_columns(result, batch_data, batch_size)
        self._add_array_columns(result, batch_data, batch_size)
        self._add_dict_columns(result, batch_data, batch_size)

        # Add special 'name' column if it exists but isn't in other categories
        if "name" not in result:
            result["name"] = self._get_column_or_none("name", batch_data, batch_size, np.str_)

        return result

    def _get_column_or_none(
        self, col: str, batch_data: Dict[str, Any], batch_size: int, dtype
    ) -> np.ndarray:
        """Get column data or create None array.

        Args:
            col: Column name
            batch_data: Batch data dictionary
            batch_size: Size of batch
            dtype: Numpy dtype for None array

        Returns:
            Column data or None array
        """
        if col in batch_data:
            return batch_data[col]
        else:
            return np.array([None] * batch_size, dtype=dtype)

    def _add_string_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add string columns to result."""
        for col in getattr(self.config, "STRING_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.str_)

    def _add_timestamp_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add timestamp columns to result."""
        for col in getattr(self.config, "TIMESTAMP_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.int64)

    def _add_integer_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add integer columns to result."""
        for col in getattr(self.config, "INT_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.int32)

    def _add_long_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add long columns to result."""
        for col in getattr(self.config, "LONG_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.int64)

    def _add_float_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add float columns to result."""
        for col in getattr(self.config, "FLOAT_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.float32)

    def _add_double_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add double columns to result."""
        for col in getattr(self.config, "DOUBLE_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.float64)

    def _add_boolean_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add boolean columns to result."""
        for col in getattr(self.config, "BOOL_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.bool_)

    def _add_array_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add array columns (including embeddings) to result."""
        for col in getattr(self.config, "ARRAY_COLUMNS", []):
            result[col] = self._get_column_or_none(col, batch_data, batch_size, np.float32)

    def _add_dict_columns(
        self, result: Dict[str, Any], batch_data: Dict[str, Any], batch_size: int
    ) -> None:
        """Add dict columns (complex arrays as dicts) to result."""
        for col in getattr(self.config, "DICT_COLUMNS", []):
            if col in batch_data:
                result[col] = batch_data[col]
            else:
                result[col] = np.array([{}] * batch_size, dtype=object)
