"""Batch processing utilities for parquet files."""
import gc
from typing import Union, Dict, Any, Callable, TYPE_CHECKING
import pyarrow.parquet as pq
from tqdm import tqdm

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


class BatchProcessor:
    """Handles batch iteration and processing with memory management."""

    def __init__(self, config: 'SchemaConfig'):
        """Initialize batch processor.

        Args:
            config: Schema configuration object
        """
        self.config = config

    def process_batches(
        self,
        parquet_file: pq.ParquetFile,
        file_name: str,
        batch_callback: Callable[[Any], None],
        desc_prefix: str = "Processing"
    ) -> None:
        """Process batches from parquet file with memory cleanup.

        Args:
            parquet_file: PyArrow ParquetFile object
            file_name: Name of file being processed (for progress display)
            batch_callback: Function to call for each batch
            desc_prefix: Prefix for progress bar description
        """
        total_rows = parquet_file.metadata.num_rows
        total_batches = (
            total_rows + self.config.BATCH_SIZE - 1
        ) // self.config.BATCH_SIZE

        batch_iterator = parquet_file.iter_batches(
            batch_size=self.config.BATCH_SIZE, columns=self.config.all_columns
        )

        for batch in tqdm(
            batch_iterator,
            desc=f"{desc_prefix} {file_name}",
            total=total_batches,
            position=1,
            leave=False,
        ):
            batch_callback(batch)
            gc.collect()

    def calculate_batch_count(self, total_rows: int) -> int:
        """Calculate number of batches for given row count.

        Args:
            total_rows: Total number of rows

        Returns:
            Number of batches needed
        """
        return (total_rows + self.config.BATCH_SIZE - 1) // self.config.BATCH_SIZE
