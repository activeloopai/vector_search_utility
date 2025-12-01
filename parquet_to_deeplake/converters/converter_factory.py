"""Factory for creating appropriate converters based on PyArrow types."""
import pyarrow as pa
from typing import Set

from .arrow_converters import (
    ArrowConverter,
    PrimitiveArrayConverter,
    ListArrayConverter,
    StringArrayConverter,
    NullArrayConverter,
    StructArrayConverter
)


class ConverterFactory:
    """Factory for creating PyArrow converters based on column type."""

    def __init__(self, embedding_columns: Set[str], dict_columns: Set[str] = None):
        """Initialize factory.

        Args:
            embedding_columns: Set of embedding column names
            dict_columns: Set of column names that should be treated as dicts
        """
        self.embedding_columns = embedding_columns
        self.dict_columns = dict_columns or set()

    def get_converter(self, column_array: pa.Array, column_name: str) -> ArrowConverter:
        """Get appropriate converter for the given column.

        Args:
            column_array: PyArrow array to convert
            column_name: Name of the column

        Returns:
            Appropriate ArrowConverter instance

        Raises:
            ValueError: If array type is not supported
        """
        arr = column_array.to_numpy(zero_copy_only=False)
        array_type = column_array.type

        # Primitive types (not object dtype)
        if arr.dtype != object or pa.types.is_primitive(array_type):
            return PrimitiveArrayConverter()

        # List types
        if pa.types.is_list(array_type):
            # Check if this should be treated as a dict column
            if column_name in self.dict_columns:
                return StructArrayConverter()
            return ListArrayConverter(embedding_columns=self.embedding_columns)

        # String types
        if pa.types.is_string(array_type):
            return StringArrayConverter()

        # Null types
        if pa.types.is_null(array_type):
            return NullArrayConverter()

        raise ValueError(
            f"Unsupported dtype for column {column_name}: {array_type}"
        )
