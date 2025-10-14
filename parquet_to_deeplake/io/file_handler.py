"""File handling utilities for parquet files."""
import os
from io import BytesIO
from pathlib import Path
from typing import Union, List, Tuple
import pyarrow.parquet as pq


class ParquetFileHandler:
    """Handles parquet file loading and discovery."""

    @staticmethod
    def load_file(file_path: Union[str, bytes]) -> Tuple[pq.ParquetFile, str]:
        """Load parquet file from path or bytes.

        Args:
            file_path: Path to parquet file or bytes content

        Returns:
            Tuple of (ParquetFile object, file name)
        """
        if isinstance(file_path, bytes):
            parquet_file = pq.ParquetFile(BytesIO(file_path))
            file_name = "bytes_input"
        else:
            parquet_file = pq.ParquetFile(file_path)
            file_name = Path(file_path).name

        return parquet_file, file_name

    @staticmethod
    def get_parquet_files(folder_path: str) -> List[str]:
        """Get list of parquet files from folder.

        Args:
            folder_path: Path to folder containing parquet files

        Returns:
            List of parquet file names (not full paths)

        Raises:
            FileNotFoundError: If folder doesn't exist
        """
        try:
            files = os.listdir(folder_path)
            parquet_files = [f for f in files if f.endswith(".parquet")]
            return parquet_files
        except FileNotFoundError:
            print(f"Folder '{folder_path}' not found")
            return []

    @staticmethod
    def validate_files(file_paths: List[str]) -> List[str]:
        """Validate that files exist and filter out missing ones.

        Args:
            file_paths: List of file paths to validate

        Returns:
            List of valid file paths
        """
        valid_files = []
        for file_path in file_paths:
            if os.path.exists(file_path):
                valid_files.append(file_path)
            else:
                print(f"Warning: File not found, skipping: {file_path}")
        return valid_files
