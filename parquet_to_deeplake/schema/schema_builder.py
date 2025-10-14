"""DeepLake schema builder for creating dataset schemas."""
import deeplake
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


class DeepLakeSchemaBuilder:
    """Builds DeepLake dataset schemas from configuration."""

    def __init__(self, config: 'SchemaConfig'):
        """Initialize schema builder.

        Args:
            config: Schema configuration object
        """
        self.config = config

    def build_schema(self, dataset: deeplake.Dataset) -> None:
        """Build complete dataset schema.

        Args:
            dataset: DeepLake dataset to add schema to
        """
        print("Creating dataset schema...")
        self._add_string_columns(dataset)
        self._add_numeric_columns(dataset)
        self._add_boolean_columns(dataset)
        self._add_embedding_columns(dataset)
        self._add_dict_columns(dataset)
        dataset.commit()

    def _add_string_columns(self, dataset: deeplake.Dataset) -> None:
        """Add string columns with appropriate indexing.

        Args:
            dataset: DeepLake dataset to add columns to
        """
        for col in getattr(self.config, "STRING_COLUMNS", []):
            if col == self.config.INVERTED_COLUMN:
                dataset.add_column(col, deeplake.types.Text(deeplake.types.Inverted))
            elif col == self.config.UNIQUE_ID_COLUMN:
                dataset.add_column(col, deeplake.types.Text(deeplake.types.Exact))
            else:
                dataset.add_column(col, deeplake.types.Text(chunk_compression=None))

    def _add_numeric_columns(self, dataset: deeplake.Dataset) -> None:
        """Add numeric columns (int, long, float, double, timestamp).

        Args:
            dataset: DeepLake dataset to add columns to
        """
        # Timestamp columns
        for col in getattr(self.config, "TIMESTAMP_COLUMNS", []):
            dataset.add_column(col, "int64")

        # Long columns
        for col in getattr(self.config, "LONG_COLUMNS", []):
            dataset.add_column(col, "int64")

        # Integer columns
        for col in getattr(self.config, "INT_COLUMNS", []):
            dataset.add_column(col, "int32")

        # Float columns
        for col in getattr(self.config, "FLOAT_COLUMNS", []):
            dataset.add_column(col, "float32")

        # Double columns
        for col in getattr(self.config, "DOUBLE_COLUMNS", []):
            dataset.add_column(col, "float64")

    def _add_boolean_columns(self, dataset: deeplake.Dataset) -> None:
        """Add boolean columns.

        Args:
            dataset: DeepLake dataset to add columns to
        """
        for col in getattr(self.config, "BOOL_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Bool())

    def _add_embedding_columns(self, dataset: deeplake.Dataset) -> None:
        """Add embedding column with vector indexing.

        Args:
            dataset: DeepLake dataset to add columns to
        """
        embedding_col = getattr(self.config, "EMBEDDING_COLUMN", "title_emb")
        embedding_size = getattr(self.config, "EMBEDDING_SIZE", 768)

        dataset.add_column(
            embedding_col,
            deeplake.types.Embedding(
                size=embedding_size,
                index_type=deeplake.types.EmbeddingIndex(
                    deeplake.types.ClusteredQuantized
                ),
            ),
        )

        # Add other simple array columns (non-embedding arrays)
        for col in getattr(self.config, "ARRAY_COLUMNS", []):
            if col != embedding_col:
                # Can be extended if needed for other array types
                pass

    def _add_dict_columns(self, dataset: deeplake.Dataset) -> None:
        """Add dict columns (complex arrays with nested structures).

        Args:
            dataset: DeepLake dataset to add columns to
        """
        for col in getattr(self.config, "DICT_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Dict())
