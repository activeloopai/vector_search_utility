"""Main manager classes for DeepLake dataset and conversion orchestration."""
import os
from typing import List, TYPE_CHECKING
import deeplake
from tqdm import tqdm

from .schema.schema_builder import DeepLakeSchemaBuilder
from .processors.parquet_processor import ParquetProcessor
from .io.file_handler import ParquetFileHandler

if TYPE_CHECKING:
    from schema_parser import SchemaConfig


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

    def __init__(self, s3_path: str, config: 'SchemaConfig'):
        """Initialize converter.

        Args:
            s3_path: S3 path for DeepLake dataset
            config: Schema configuration object
        """
        self.config = config
        self.db_manager = DeepLakeManager(config, s3_path)
        self.processor = ParquetProcessor(config)

    def get_parquet_files(self, folder_path: str) -> List[str]:
        """Get list of parquet files from folder.

        Args:
            folder_path: Path to folder containing parquet files

        Returns:
            List of parquet file names
        """
        return ParquetFileHandler.get_parquet_files(folder_path)

    def convert_folder(self, folder_path: str) -> None:
        """Convert all parquet files in a folder to DeepLake format.

        Args:
            folder_path: Path to folder containing parquet files
        """
        parquet_files = self.get_parquet_files(folder_path)
        if not parquet_files:
            print(f"No parquet files found in {folder_path}")
            return

        # Convert to full paths
        full_paths = [os.path.join(folder_path, f) for f in parquet_files]
        self.convert_files(full_paths)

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

        dataset = self.db_manager.get_dataset()

        print(f"Processing {len(valid_files)} parquet files")
        for file_path in tqdm(valid_files, desc="Converting files", position=0):
            self.processor.process_file(file_path, dataset)

        print("Conversion completed successfully!")

    def upsert_files(self, file_paths: List[str]) -> None:
        """Upsert a list of parquet files to DeepLake format.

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

        dataset = self.db_manager.get_dataset()

        for file_path in tqdm(valid_files, desc="Upserting files", position=0):
            self.processor.process_file_upsert(file_path, dataset)

        print("Upsert completed successfully!")
