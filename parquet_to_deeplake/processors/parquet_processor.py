"""Refactored parquet processor using modular components."""
from typing import Union, Dict, Any, TYPE_CHECKING
from tqdm import tqdm
import deeplake

from ..converters.converter_factory import ConverterFactory
from ..transformers.data_transformer import DeepLakeTransformer
from ..io.file_handler import ParquetFileHandler
from ..operations.upsert_handler import UpsertHandler
from ..processors.batch_processor import BatchProcessor

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


class ParquetProcessor:
    """Handles parquet file processing with memory optimization."""

    def __init__(self, config: 'SchemaConfig'):
        """Initialize processor.

        Args:
            config: Schema configuration object
        """
        self.config = config
        # Get all embedding column names for the converter factory
        embedding_columns = set(config.embedding_column_names)
        self.converter_factory = ConverterFactory(
            embedding_columns=embedding_columns,
            dict_columns=set(getattr(config, "DICT_COLUMNS", []))
        )
        self.transformer = DeepLakeTransformer(config)
        self.batch_processor = BatchProcessor(config)

    def process_file(
        self, file_path: Union[str, bytes], dataset: deeplake.Dataset
    ) -> None:
        """Process a single parquet file and append to DeepLake dataset.

        Args:
            file_path: Path to parquet file or bytes content
            dataset: DeepLake dataset to append to
        """
        parquet_file, file_name = ParquetFileHandler.load_file(file_path)

        def process_batch(batch):
            """Process a single batch."""
            # Convert all embedding columns first to identify invalid rows
            batch_data = {}
            all_invalid_indices = set()

            # Process each embedding column and collect invalid indices
            for emb_config in self.config.EMBEDDING_COLUMNS:
                embedding_col = emb_config.column_name
                converter = self.converter_factory.get_converter(batch[embedding_col], embedding_col)
                embedding_data, invalid_indices = converter.convert(batch[embedding_col], embedding_col)

                # Accumulate invalid indices from all embeddings
                all_invalid_indices.update(invalid_indices)
                batch_data[embedding_col] = embedding_data

            # If all rows are invalid across all embeddings, skip batch
            if len(all_invalid_indices) == len(batch[self.config.EMBEDDING_COLUMNS[0].column_name]):
                return

            # Convert all other columns with the combined invalid indices
            for col in self.config.all_columns:
                if col not in self.config.embedding_column_names:
                    converter = self.converter_factory.get_converter(batch[col], col)
                    batch_data[col] = converter.convert(batch[col], col, all_invalid_indices)

            # Transform and append
            transformed_data = self.transformer.transform(batch_data)
            dataset.append(transformed_data)
            dataset.indexing_mode = deeplake.IndexingMode.Off
            dataset.commit()

        self.batch_processor.process_batches(
            parquet_file, file_name, process_batch, desc_prefix="Processing"
        )
