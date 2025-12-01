"""File handling utilities for parquet files."""
import os
from io import BytesIO
from pathlib import Path
from typing import Union, List, Tuple
import pyarrow.parquet as pq
import pyarrow.fs as pafs
import boto3
from azure.storage.blob import BlobServiceClient
from azure.identity import ClientSecretCredential, DefaultAzureCredential


class ParquetFileHandler:
    """Handles parquet file loading and discovery."""

    @staticmethod
    def _get_azure_credential():
        """Get Azure credential from environment variables.

        Returns:
            Azure credential object (ClientSecretCredential or DefaultAzureCredential)

        Raises:
            ValueError: If required environment variables are not set
        """
        client_id = os.environ.get('AZURE_CLIENT_ID')
        client_secret = os.environ.get('AZURE_CLIENT_SECRET')
        tenant_id = os.environ.get('AZURE_TENANT_ID')

        # If all service principal credentials are provided, use them
        if client_id and client_secret and tenant_id:
            return ClientSecretCredential(
                tenant_id=tenant_id,
                client_id=client_id,
                client_secret=client_secret
            )

        # Otherwise, try to use DefaultAzureCredential (for managed identity, etc.)
        try:
            return DefaultAzureCredential()
        except Exception as e:
            raise ValueError(
                "Azure credentials not found. Please set AZURE_CLIENT_ID, "
                "AZURE_CLIENT_SECRET, and AZURE_TENANT_ID environment variables, "
                "or configure other Azure authentication methods."
            ) from e

    @staticmethod
    def load_file(file_path: Union[str, bytes]) -> Tuple[pq.ParquetFile, str]:
        """Load parquet file from path or bytes.

        Args:
            file_path: Path to parquet file or bytes content (local, S3, or Azure)

        Returns:
            Tuple of (ParquetFile object, file name)
        """
        if isinstance(file_path, bytes):
            parquet_file = pq.ParquetFile(BytesIO(file_path))
            file_name = "bytes_input"
        elif isinstance(file_path, str):
            if ParquetFileHandler.is_s3_path(file_path):
                # Use S3FileSystem for S3 paths
                # PyArrow expects path without 's3://' prefix
                s3_fs = pafs.S3FileSystem()
                s3_path_without_prefix = file_path.replace('s3://', '')
                parquet_file = pq.ParquetFile(s3_path_without_prefix, filesystem=s3_fs)
                file_name = file_path.split('/')[-1]
            elif ParquetFileHandler.is_azure_path(file_path):
                # Use Azure Blob Storage for Azure paths
                # Format: azure://account_name/container/blob/path or az://account_name/container/blob/path
                credential = ParquetFileHandler._get_azure_credential()

                # Parse Azure path: azure://account_name/container/blob/path
                path_without_prefix = file_path.replace('azure://', '').replace('az://', '')
                parts = path_without_prefix.split('/', 2)

                if len(parts) < 3:
                    raise ValueError(
                        f"Invalid Azure path format: {file_path}. "
                        "Expected format: azure://account_name/container/blob/path"
                    )

                account_name = parts[0]
                container_name = parts[1]
                blob_path = parts[2]

                # Create blob service client
                account_url = f"https://{account_name}.blob.core.windows.net"
                blob_service_client = BlobServiceClient(account_url=account_url, credential=credential)
                blob_client = blob_service_client.get_blob_client(container=container_name, blob=blob_path)

                # Download blob to memory
                blob_data = blob_client.download_blob().readall()
                parquet_file = pq.ParquetFile(BytesIO(blob_data))
                file_name = blob_path.split('/')[-1]
            else:
                # Local file path
                parquet_file = pq.ParquetFile(file_path)
                file_name = Path(file_path).name
        else:
            raise TypeError(f"Unsupported file_path type: {type(file_path)}")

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
            file_paths: List of file paths to validate (local, S3, or Azure)

        Returns:
            List of valid file paths
        """
        valid_files = []
        for file_path in file_paths:
            # S3 and Azure paths are assumed valid (already listed from cloud storage)
            if ParquetFileHandler.is_s3_path(file_path):
                valid_files.append(file_path)
            elif ParquetFileHandler.is_azure_path(file_path):
                valid_files.append(file_path)
            elif os.path.exists(file_path):
                valid_files.append(file_path)
            else:
                print(f"Warning: File not found, skipping: {file_path}")
        return valid_files

    @staticmethod
    def list_s3_parquet_files(s3_path: str) -> List[str]:
        """List all parquet files from S3 path.

        Args:
            s3_path: S3 path (e.g., 's3://bucket/prefix/')

        Returns:
            List of full S3 paths to parquet files
        """
        if not s3_path.startswith('s3://'):
            raise ValueError(f"Invalid S3 path: {s3_path}")

        # Parse S3 path
        path_parts = s3_path.replace('s3://', '').split('/', 1)
        bucket = path_parts[0]
        prefix = path_parts[1] if len(path_parts) > 1 else ''

        # List objects from S3
        s3_client = boto3.client('s3')
        parquet_files = []

        try:
            paginator = s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                if 'Contents' not in page:
                    continue

                for obj in page['Contents']:
                    key = obj['Key']
                    if key.endswith('.parquet'):
                        parquet_files.append(f"s3://{bucket}/{key}")

            return parquet_files
        except Exception as e:
            print(f"Error listing S3 files: {e}")
            return []

    @staticmethod
    def list_azure_parquet_files(azure_path: str) -> List[str]:
        """List all parquet files from Azure Blob Storage path.

        Args:
            azure_path: Azure path (e.g., 'azure://account_name/container/prefix/')

        Returns:
            List of full Azure paths to parquet files
        """
        if not ParquetFileHandler.is_azure_path(azure_path):
            raise ValueError(f"Invalid Azure path: {azure_path}")

        # Parse Azure path: azure://account_name/container/prefix/
        path_without_prefix = azure_path.replace('azure://', '').replace('az://', '')
        parts = path_without_prefix.rstrip('/').split('/', 2)

        if len(parts) < 2:
            raise ValueError(
                f"Invalid Azure path format: {azure_path}. "
                "Expected format: azure://account_name/container/prefix/"
            )

        account_name = parts[0]
        container_name = parts[1]
        prefix = parts[2] if len(parts) > 2 else ''

        # Get Azure credential and create blob service client
        credential = ParquetFileHandler._get_azure_credential()
        account_url = f"https://{account_name}.blob.core.windows.net"
        blob_service_client = BlobServiceClient(account_url=account_url, credential=credential)

        parquet_files = []

        try:
            container_client = blob_service_client.get_container_client(container_name)

            # List blobs with prefix
            for blob in container_client.list_blobs(name_starts_with=prefix):
                if blob.name.endswith('.parquet'):
                    parquet_files.append(f"azure://{account_name}/{container_name}/{blob.name}")

            return parquet_files
        except Exception as e:
            print(f"Error listing Azure blobs: {e}")
            return []

    @staticmethod
    def is_s3_path(path: str) -> bool:
        """Check if path is an S3 path.

        Args:
            path: Path to check

        Returns:
            True if S3 path, False otherwise
        """
        return path.startswith('s3://')

    @staticmethod
    def is_azure_path(path: str) -> bool:
        """Check if path is an Azure path.

        Args:
            path: Path to check

        Returns:
            True if Azure path, False otherwise
        """
        return path.startswith('azure://') or path.startswith('az://')

