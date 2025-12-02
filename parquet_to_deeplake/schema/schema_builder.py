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
            if col == self.config.BM25_COLUMN:
                dataset.add_column(col, deeplake.types.Text(deeplake.types.BM25))
            else:
                dataset.add_column(col, deeplake.types.Text(index_type=deeplake.types.Inverted, chunk_compression=None))

    def _add_numeric_columns(self, dataset: deeplake.Dataset) -> None:
        """Add numeric columns (int, long, float, double, timestamp).

        Args:
            dataset: DeepLake dataset to add columns to
        """
        # Timestamp columns
        for col in getattr(self.config, "TIMESTAMP_COLUMNS", []):
            dataset.add_column(col, "int64")
            dataset[col].create_index(deeplake.types.NumericIndex(deeplake.types.Inverted))

        # Long columns
        for col in getattr(self.config, "LONG_COLUMNS", []):
            dataset.add_column(col, "int64")
            dataset[col].create_index(deeplake.types.NumericIndex(deeplake.types.Inverted))

        # Integer columns
        for col in getattr(self.config, "INT_COLUMNS", []):
            dataset.add_column(col, "int32")
            dataset[col].create_index(deeplake.types.NumericIndex(deeplake.types.Inverted))

        # Float columns
        for col in getattr(self.config, "FLOAT_COLUMNS", []):
            dataset.add_column(col, "float32")
            dataset[col].create_index(deeplake.types.NumericIndex(deeplake.types.Inverted))

        # Double columns
        for col in getattr(self.config, "DOUBLE_COLUMNS", []):
            dataset.add_column(col, "float64")
            dataset[col].create_index(deeplake.types.NumericIndex(deeplake.types.Inverted))

    def _add_boolean_columns(self, dataset: deeplake.Dataset) -> None:
        """Add boolean columns.

        Args:
            dataset: DeepLake dataset to add columns to
        """
        for col in getattr(self.config, "BOOL_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Bool())

    def _add_embedding_columns(self, dataset: deeplake.Dataset) -> None:
        """Add embedding columns with vector indexing.

        Args:
            dataset: DeepLake dataset to add columns to
        """
        embedding_configs = getattr(self.config, "EMBEDDING_COLUMNS", [])

        for emb_config in embedding_configs:
            # Determine index type based on quantized flag
            if emb_config.matrix:
                index_type = deeplake.types.EmbeddingIndex(deeplake.types.PooledQuantized)
            elif emb_config.quantized:
                index_type = deeplake.types.EmbeddingIndex(deeplake.types.ClusteredQuantized)
            else:
                index_type = deeplake.types.EmbeddingIndex(deeplake.types.Clustered)

            dataset.add_column(
                emb_config.column_name,
                deeplake.types.Embedding(
                    size=emb_config.size,
                    index_type=index_type,
                ),
            )

        # Add other simple array columns (non-embedding arrays)
        embedding_column_names = self.config.embedding_column_names
        for col in getattr(self.config, "ARRAY_COLUMNS", []):
            if col not in embedding_column_names:
                # Can be extended if needed for other array types
                pass

    def _add_dict_columns(self, dataset: deeplake.Dataset) -> None:
        """Add dict columns (complex arrays with nested structures).

        Args:
            dataset: DeepLake dataset to add columns to
        """
        for col in getattr(self.config, "DICT_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Dict())
