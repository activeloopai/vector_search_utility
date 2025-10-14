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
        self.converter_factory = ConverterFactory(
            embedding_column=config.EMBEDDING_COLUMN,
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
            # Convert embedding column first to identify invalid rows
            embedding_col = self.config.EMBEDDING_COLUMN
            converter = self.converter_factory.get_converter(batch[embedding_col], embedding_col)
            embedding_data, invalid_indices = converter.convert(batch[embedding_col], embedding_col)

            # Skip batch if no valid embeddings
            if len(embedding_data) == 0:
                return

            # Convert all columns
            batch_data = {embedding_col: embedding_data}
            for col in self.config.all_columns:
                if col != embedding_col:
                    converter = self.converter_factory.get_converter(batch[col], col)
                    batch_data[col] = converter.convert(batch[col], col, invalid_indices)

            # Transform and append
            transformed_data = self.transformer.transform(batch_data)
            dataset.append(transformed_data)
            dataset.commit()

        self.batch_processor.process_batches(
            parquet_file, file_name, process_batch, desc_prefix="Processing"
        )

    def process_file_upsert(
        self, file_path: Union[str, bytes], dataset: deeplake.Dataset
    ) -> None:
        """Process a single parquet file with upsert logic.

        Args:
            file_path: Path to parquet file or bytes content
            dataset: DeepLake dataset to upsert to
        """
        parquet_file, file_name = ParquetFileHandler.load_file(file_path)
        upsert_handler = UpsertHandler(dataset, self.config.UNIQUE_ID_COLUMN)

        def process_batch_upsert(batch):
            """Process a single batch with upsert logic."""
            # Convert embedding column first to identify invalid rows
            embedding_col = self.config.EMBEDDING_COLUMN
            converter = self.converter_factory.get_converter(batch[embedding_col], embedding_col)
            embedding_data, invalid_indices = converter.convert(batch[embedding_col], embedding_col)

            # Skip batch if no valid embeddings
            if len(embedding_data) == 0:
                return

            # Convert all columns
            batch_data = {embedding_col: embedding_data}
            for col in self.config.all_columns:
                if col != embedding_col:
                    converter = self.converter_factory.get_converter(batch[col], col)
                    batch_data[col] = converter.convert(batch[col], col, invalid_indices)

            # Get unique IDs and find existing records
            unique_ids = batch_data[self.config.UNIQUE_ID_COLUMN]
            if hasattr(unique_ids, 'tolist'):
                unique_ids = unique_ids.tolist()

            existing_indices = upsert_handler.find_existing_records(unique_ids)

            # Separate records into update and append
            records_to_update = {}
            records_to_append = []

            for batch_idx, uid in enumerate(unique_ids):
                if uid in existing_indices:
                    records_to_update[uid] = batch_idx
                else:
                    records_to_append.append(batch_idx)

            # Update existing records (batch operation for performance)
            if records_to_update:
                dataset_indices = []
                batch_indices = []
                import time
                start_time = time.time()
                for uid, batch_idx in records_to_update.items():
                    dataset_indices.append(existing_indices[uid])
                    batch_indices.append(batch_idx)

                upsert_handler.update_records_batch(dataset_indices, batch_data, batch_indices)

            # Append new records
            if records_to_append:
                new_records_data = upsert_handler.extract_records_by_indices(
                    batch_data, records_to_append
                )
                transformed_data = self.transformer.transform(new_records_data)
                dataset.append(transformed_data)

            dataset.commit()

        self.batch_processor.process_batches(
            parquet_file, file_name, process_batch_upsert, desc_prefix="Upserting"
        )
