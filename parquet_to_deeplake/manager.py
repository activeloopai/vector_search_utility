"""Main manager classes for DeepLake dataset and conversion orchestration."""
import os
from typing import List, TYPE_CHECKING
from multiprocessing import Pool
import deeplake
from tqdm import tqdm

from .schema.schema_builder import DeepLakeSchemaBuilder
from .processors.parquet_processor import ParquetProcessor
from .io.file_handler import ParquetFileHandler

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


def _process_file_worker(args):
    """Worker function for multiprocessing - processes a single file.

    Each worker opens its own dataset connection to avoid pickling issues.

    Args:
        args: Tuple of (file_path, s3_path, config, mode)
            - file_path: Path to parquet file to process
            - s3_path: S3 path for DeepLake dataset
            - config: Schema configuration object
            - mode: 'append' or 'upsert'

    Returns:
        Tuple of (file_path, success, error_message)
    """
    file_path, s3_path, config, mode = args

    try:
        # Open dataset in this worker process
        dataset = deeplake.open(s3_path)
        dataset.indexing_mode = deeplake.IndexingMode.Off

        # Create processor
        processor = ParquetProcessor(config)

        # Process file based on mode
        if mode == 'append':
            processor.process_file(file_path, dataset)
        elif mode == 'upsert':
            processor.process_file_upsert(file_path, dataset)
        else:
            raise ValueError(f"Invalid mode: {mode}")

        return (file_path, True, None)
    except Exception as e:
        return (file_path, False, str(e))


class DeepLakeManager:
    """Manages DeepLake dataset creation and configuration."""

    def __init__(self, config: 'SchemaConfig', s3_path: str):
        """Initialize manager.

        Args:
            config: Schema configuration object
            s3_path: S3 path for DeepLake dataset
        """
        self.config = config
        self.s3_path = s3_path
        self._dataset = None
        self.schema_builder = DeepLakeSchemaBuilder(config)

    def get_dataset(self) -> deeplake.Dataset:
        """Get or create the DeepLake dataset.

        Returns:
            DeepLake dataset instance
        """
        if self._dataset is not None:
            return self._dataset

        try:
            self._dataset = deeplake.create(self.s3_path)
            self.schema_builder.build_schema(self._dataset)
        except deeplake.LogExistsError:
            self._dataset = deeplake.open(self.s3_path)

        self._dataset.indexing_mode = deeplake.IndexingMode.Off
        return self._dataset


class ParquetToDeepLakeConverter:
    """Main converter class orchestrating the conversion process."""

    def __init__(self, s3_path: str, config: 'SchemaConfig', num_workers: int = 1):
        """Initialize converter.

        Args:
            s3_path: S3 path for DeepLake dataset
            config: Schema configuration object
            num_workers: Number of parallel workers for processing (default: 1)
        """
        self.config = config
        self.s3_path = s3_path
        self.num_workers = max(1, num_workers)
        self.db_manager = DeepLakeManager(config, s3_path)
        self.processor = ParquetProcessor(config)

    def get_parquet_files(self, folder_path: str) -> List[str]:
        """Get list of parquet files from folder or S3 path.

        Args:
            folder_path: Path to folder containing parquet files (local or S3)

        Returns:
            List of parquet file names (local) or full S3 paths
        """
        if ParquetFileHandler.is_s3_path(folder_path):
            return ParquetFileHandler.list_s3_parquet_files(folder_path)
        return ParquetFileHandler.get_parquet_files(folder_path)

    def convert_folder(self, folder_path: str) -> None:
        """Convert all parquet files in a folder or S3 path to DeepLake format.

        Args:
            folder_path: Path to folder containing parquet files (local or S3)
        """
        parquet_files = self.get_parquet_files(folder_path)
        if not parquet_files:
            print(f"No parquet files found in {folder_path}")
            return

        # Convert to full paths (for local files only, S3 paths are already full)
        if ParquetFileHandler.is_s3_path(folder_path):
            full_paths = parquet_files
        else:
            full_paths = [os.path.join(folder_path, f) for f in parquet_files]

        self.convert_files(full_paths)

    def _process_files_parallel(self, file_paths: List[str], mode: str) -> None:
        """Process files in parallel using multiprocessing.

        Args:
            file_paths: List of file paths to process
            mode: Processing mode ('append' or 'upsert')
        """
        file_paths = file_paths[:600]
        # Prepare arguments for workers
        worker_args = [
            (file_path, self.s3_path, self.config, mode)
            for file_path in file_paths
        ]

        # Process files in parallel
        with Pool(processes=self.num_workers) as pool:
            results = list(tqdm(
                pool.imap(_process_file_worker, worker_args),
                total=len(file_paths),
                desc=f"Processing files ({self.num_workers} workers)",
                position=0
            ))

        # Check for errors
        failed_files = [(path, error) for path, success, error in results if not success]
        if failed_files:
            print(f"\nWarning: {len(failed_files)} files failed to process:")
            for path, error in failed_files[:5]:  # Show first 5 errors
                print(f"  - {path}: {error}")
            if len(failed_files) > 5:
                print(f"  ... and {len(failed_files) - 5} more")

        successful_count = sum(1 for _, success, _ in results if success)
        print(f"\nSuccessfully processed {successful_count}/{len(file_paths)} files")

    def convert_files(self, file_paths: List[str]) -> None:
        """Convert a list of parquet files to DeepLake format.

        Args:
            file_paths: List of full paths to parquet files
        """
        if not file_paths:
            print("No parquet files provided")
            return

        # Validate files
        valid_files = ParquetFileHandler.validate_files(file_paths)
        if not valid_files:
            print("No valid parquet files to process")
            return

        print(f"Processing {len(valid_files)} parquet files with {self.num_workers} worker(s)")

        # Ensure dataset exists before parallel processing
        self.db_manager.get_dataset()

        if self.num_workers > 1:
            # Parallel processing
            self._process_files_parallel(valid_files, 'append')
        else:
            # Sequential processing
            dataset = self.db_manager.get_dataset()
            for file_path in tqdm(valid_files, desc="Converting files", position=0):
                self.processor.process_file(file_path, dataset)

        print("Conversion completed successfully!")

    def upsert_files(self, file_paths: List[str]) -> None:
        """Upsert a list of parquet files to DeepLake format.

        Note: Upsert is always single-process to maintain data consistency.

        Args:
            file_paths: List of full paths to parquet files
        """
        if not file_paths:
            print("No parquet files provided")
            return

        # Validate files
        valid_files = ParquetFileHandler.validate_files(file_paths)
        if not valid_files:
            print("No valid parquet files to process")
            return

        print(f"Upserting {len(valid_files)} parquet files (single process)")

        dataset = self.db_manager.get_dataset()

        for file_path in tqdm(valid_files, desc="Upserting files", position=0):
            self.processor.process_file_upsert(file_path, dataset)

        print("Upsert completed successfully!")
