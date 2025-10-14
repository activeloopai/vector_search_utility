import os
import gc
from io import BytesIO
from typing import Union, List, Dict, Any
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import deeplake
from tqdm import tqdm

from schema_parser import SchemaConfig


class ParquetProcessor:
    """Handles parquet file processing with memory optimization."""

    def __init__(self, config: SchemaConfig):
        self.config = config

    def _convert_arrow_array(
        self, column_array: pa.Array, column_name: str, invalid_indices: set = None
    ) -> Union[np.ndarray, tuple]:
        """Convert PyArrow array to numpy with proper type handling.

        For embedding column: returns (filtered_array, invalid_indices_set)
        For other columns: returns filtered_array (if invalid_indices provided)
        """
        embedding_col = self.config.EMBEDDING_COLUMN

        try:
            arr = column_array.to_numpy(zero_copy_only=True)
        except (pa.ArrowInvalid, ValueError):
            arr = column_array.to_numpy(zero_copy_only=False)

        if arr.dtype != object:
            if invalid_indices:
                valid_mask = np.ones(len(arr), dtype=bool)
                if invalid_indices:
                    invalid_array = np.array(list(invalid_indices), dtype=np.intp)
                    valid_mask[invalid_array] = False
                filtered = arr[valid_mask]
                return np.ascontiguousarray(filtered) if not filtered.flags['C_CONTIGUOUS'] else filtered
            return arr if arr.flags['C_CONTIGUOUS'] else np.ascontiguousarray(arr)

        array_type = column_array.type

        if pa.types.is_list(array_type):
            dict_columns = getattr(self.config, "DICT_COLUMNS", [])
            if column_name in dict_columns:
                result = self._convert_struct_array_to_dicts(column_array)
                if invalid_indices:
                    valid_mask = np.ones(len(result), dtype=bool)
                    invalid_array = np.array(list(invalid_indices), dtype=np.intp)
                    valid_mask[invalid_array] = False
                    filtered = result[valid_mask]
                    return np.ascontiguousarray(filtered) if not filtered.flags['C_CONTIGUOUS'] else filtered
                return result if result.flags['C_CONTIGUOUS'] else np.ascontiguousarray(result)

            arr = arr.tolist()

            if column_name == embedding_col:
                valid_embeddings = []
                invalid_idx = set()

                for i, emb in enumerate(arr):
                    if emb is None or not isinstance(emb, (list, np.ndarray)) or len(emb) == 0:
                        invalid_idx.add(i)
                    else:
                        valid_embeddings.append(emb)

                return np.array(valid_embeddings, dtype=object), invalid_idx

            if invalid_indices:
                # Fast filtering: use numpy boolean mask
                valid_mask = np.ones(len(arr), dtype=bool)
                invalid_array = np.array(list(invalid_indices), dtype=np.intp)
                valid_mask[invalid_array] = False
                arr = [arr[i] for i, is_valid in enumerate(valid_mask) if is_valid]

            result = np.asarray(arr, dtype=array_type.value_type.to_pandas_dtype())
            return result if result.flags['C_CONTIGUOUS'] else np.ascontiguousarray(result)

        elif pa.types.is_string(array_type):
            result = arr.tolist()
            if invalid_indices:
                valid_mask = np.ones(len(result), dtype=bool)
                invalid_array = np.array(list(invalid_indices), dtype=np.intp)
                valid_mask[invalid_array] = False
                result = [result[i] for i, is_valid in enumerate(valid_mask) if is_valid]
            return result

        elif pa.types.is_null(array_type):
            result = arr.tolist()
            if invalid_indices:
                valid_mask = np.ones(len(result), dtype=bool)
                invalid_array = np.array(list(invalid_indices), dtype=np.intp)
                valid_mask[invalid_array] = False
                result = [result[i] for i, is_valid in enumerate(valid_mask) if is_valid]
            return result

        else:
            raise ValueError(
                f"Unsupported dtype for column {column_name}: {array_type}"
            )

    def _convert_struct_array_to_dicts(self, column_array: pa.Array) -> np.ndarray:
        """Convert PyArrow array of structs to numpy array of dicts."""
        result = []
        for item in column_array:
            if item is None or not item.is_valid:
                result.append(None)
            else:
                # Convert list of structs to list of dicts
                item_list = item.as_py()  # Convert to Python objects
                result.append(item_list if item_list is not None else None)
        return np.array(result, dtype=object)

    def _transform_batch_data(
        self, batch_data: Dict[str, np.ndarray]
    ) -> Dict[str, Any]:
        """Transform batch data into DeepLake format."""
        # Get batch size from the first available column
        first_col = next(iter(batch_data.keys()))
        batch_size = len(batch_data[first_col])

        # Helper function to get column data or None array
        def get_column_or_none(col: str, dtype) -> np.ndarray:
            if col in batch_data:
                return batch_data[col]
            else:
                return np.array([None] * batch_size, dtype=dtype)

        result = {}

        # Add string columns
        for col in getattr(self.config, "STRING_COLUMNS", []):
            result[col] = get_column_or_none(col, np.str_)

        # Add timestamp columns
        for col in getattr(self.config, "TIMESTAMP_COLUMNS", []):
            result[col] = get_column_or_none(col, np.int64)

        # Add integer columns
        for col in getattr(self.config, "INT_COLUMNS", []):
            result[col] = get_column_or_none(col, np.int32)

        # Add long columns
        for col in getattr(self.config, "LONG_COLUMNS", []):
            result[col] = get_column_or_none(col, np.int64)

        # Add float columns
        for col in getattr(self.config, "FLOAT_COLUMNS", []):
            result[col] = get_column_or_none(col, np.float32)

        # Add double columns
        for col in getattr(self.config, "DOUBLE_COLUMNS", []):
            result[col] = get_column_or_none(col, np.float64)

        # Add boolean columns
        for col in getattr(self.config, "BOOL_COLUMNS", []):
            result[col] = get_column_or_none(col, np.bool_)

        # Add array columns (including embeddings)
        for col in getattr(self.config, "ARRAY_COLUMNS", []):
            result[col] = get_column_or_none(col, np.float32)

        # Add dict columns (complex arrays as dicts)
        for col in getattr(self.config, "DICT_COLUMNS", []):
            if col in batch_data:
                result[col] = batch_data[col]
            else:
                result[col] = np.array([{}] * batch_size, dtype=object)

        # Add special 'name' column if it exists but isn't in other categories
        if "name" not in result:
            result["name"] = get_column_or_none("name", np.str_)

        return result

    def process_file(
        self, file_path: Union[str, bytes], dataset: deeplake.Dataset
    ) -> None:
        """Process a single parquet file and append to DeepLake dataset."""
        if isinstance(file_path, bytes):
            parquet_file = pq.ParquetFile(BytesIO(file_path))
            file_name = "bytes_input"
        else:
            parquet_file = pq.ParquetFile(file_path)
            file_name = Path(file_path).name

        total_rows = parquet_file.metadata.num_rows
        total_batches = (
            total_rows + self.config.BATCH_SIZE - 1
        ) // self.config.BATCH_SIZE

        batch_iterator = parquet_file.iter_batches(
            batch_size=self.config.BATCH_SIZE, columns=self.config.all_columns
        )

        for batch in tqdm(
            batch_iterator,
            # desc=f"Processing {file_name}",
            total=total_batches,
            position=1,
            leave=False,
        ):
            embedding_col = self.config.EMBEDDING_COLUMN
            embedding_data, invalid_indices = self._convert_arrow_array(
                batch[embedding_col], embedding_col
            )

            if len(embedding_data) == 0:
                continue

            batch_data = {embedding_col: embedding_data}
            for col in self.config.all_columns:
                if col != embedding_col:
                    batch_data[col] = self._convert_arrow_array(
                        batch[col], col, invalid_indices
                    )

            transformed_data = self._transform_batch_data(batch_data)
            dataset.append(transformed_data)
            dataset.commit()

            del batch_data, transformed_data
            gc.collect()

    def process_file_upsert(
        self, file_path: Union[str, bytes], dataset: deeplake.Dataset
    ) -> None:
        """Process a single parquet file with upsert logic (update or append)."""
        if isinstance(file_path, bytes):
            parquet_file = pq.ParquetFile(BytesIO(file_path))
            file_name = "bytes_input"
        else:
            parquet_file = pq.ParquetFile(file_path)
            file_name = Path(file_path).name

        total_rows = parquet_file.metadata.num_rows
        total_batches = (
            total_rows + self.config.BATCH_SIZE - 1
        ) // self.config.BATCH_SIZE

        batch_iterator = parquet_file.iter_batches(
            batch_size=self.config.BATCH_SIZE, columns=self.config.all_columns
        )

        unique_id_col = self.config.UNIQUE_ID_COLUMN
        total_updated = 0
        total_appended = 0

        for batch in tqdm(
            batch_iterator,
            # desc=f"Upserting {file_name}",
            total=total_batches,
            position=1,
            leave=False,
        ):
            embedding_col = self.config.EMBEDDING_COLUMN
            embedding_data, invalid_indices = self._convert_arrow_array(
                batch[embedding_col], embedding_col
            )

            if len(embedding_data) == 0:
                continue

            batch_data = {embedding_col: embedding_data}
            for col in self.config.all_columns:
                if col != embedding_col:
                    batch_data[col] = self._convert_arrow_array(
                        batch[col], col, invalid_indices
                    )

            unique_ids = batch_data[unique_id_col]
            if isinstance(unique_ids, np.ndarray):
                unique_ids = unique_ids.tolist()

            existing_indices = self._find_existing_records(dataset, unique_id_col, unique_ids)

            records_to_update = {}
            records_to_append = []

            for batch_idx, uid in enumerate(unique_ids):
                if uid in existing_indices:
                    records_to_update[uid] = batch_idx
                else:
                    records_to_append.append(batch_idx)

            if records_to_update:
                for uid, batch_idx in records_to_update.items():
                    dataset_idx = existing_indices[uid]
                    self._update_record(dataset, dataset_idx, batch_data, batch_idx)
                total_updated += len(records_to_update)

            if records_to_append:
                new_records_data = self._extract_records_by_indices(batch_data, records_to_append)
                transformed_data = self._transform_batch_data(new_records_data)
                dataset.append(transformed_data)
                total_appended += len(records_to_append)

            dataset.commit()

            del batch_data
            gc.collect()


    def _find_existing_records(
        self, dataset: deeplake.Dataset, unique_id_col: str, unique_ids: List[str]
    ) -> Dict[str, int]:
        """Find existing records by unique IDs and return mapping of unique_id -> dataset_index."""
        str_ids = ', '.join([f"'{id}'" for id in unique_ids])
        view = dataset.query(f"SELECT * from (SELECT {unique_id_col}, ROW_NUMBER() as r_id) WHERE {unique_id_col} IN ({str_ids})")

        view.summary()
        found_ids = view[unique_id_col][:]
        row_numbers = view['r_id'][:]

        return {
            uid: row_num for uid, row_num in zip(found_ids, row_numbers)
        }

    def _update_record(
        self, dataset: deeplake.Dataset, dataset_idx: int, batch_data: Dict[str, Any], batch_idx: int
    ) -> None:
        """Update a single record in the dataset."""
        for col, values in batch_data.items():
            dataset[col][dataset_idx] = values[batch_idx]

    def _extract_records_by_indices(
        self, batch_data: Dict[str, Any], indices: List[int]
    ) -> Dict[str, Any]:
        """Extract specific records from batch data by indices."""
        extracted = {}
        for col, values in batch_data.items():
            if isinstance(values, np.ndarray):
                extracted[col] = values[indices]
            elif isinstance(values, list):
                extracted[col] = [values[i] for i in indices]
            else:
                extracted[col] = values[indices]
        return extracted


class DeepLakeManager:
    """Manages DeepLake dataset creation and configuration."""

    def __init__(self, config: SchemaConfig, s3_path: str):
        self.config = config
        self.s3_path = s3_path
        self._dataset = None

    def _create_schema(self, dataset: deeplake.Dataset) -> None:
        """Create the dataset schema with proper column types."""
        print("Creating dataset schema...")
        for key in getattr(self.config, "STRING_COLUMNS", []):
            if key == self.config.INVERTED_COLUMN:
                dataset.add_column(key, deeplake.types.Text(deeplake.types.Inverted))
            elif key == self.config.UNIQUE_ID_COLUMN:
                dataset.add_column(key, deeplake.types.Text(deeplake.types.Exact))
            else:
                dataset.add_column(key, deeplake.types.Text(chunk_compression=None))

        for col in getattr(self.config, "TIMESTAMP_COLUMNS", []):
            dataset.add_column(col, "int64")

        for col in getattr(self.config, "LONG_COLUMNS", []):
            dataset.add_column(col, "int64")

        for col in getattr(self.config, "INT_COLUMNS", []):
            dataset.add_column(col, "int32")

        for col in getattr(self.config, "FLOAT_COLUMNS", []):
            dataset.add_column(col, "float32")

        for col in getattr(self.config, "DOUBLE_COLUMNS", []):
            dataset.add_column(col, "float64")

        for col in getattr(self.config, "BOOL_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Bool())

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
                pass  # Can be extended if needed

        # Add dict columns (complex arrays with nested structures)
        for col in getattr(self.config, "DICT_COLUMNS", []):
            dataset.add_column(col, deeplake.types.Dict())

        dataset.commit()

    def get_dataset(self) -> deeplake.Dataset:
        """Get or create the DeepLake dataset."""
        if self._dataset is not None:
            return self._dataset

        try:
            self._dataset = deeplake.create(self.s3_path)
            self._create_schema(self._dataset)
        except deeplake.LogExistsError:
            self._dataset = deeplake.open(self.s3_path)

        self._dataset.indexing_mode = deeplake.IndexingMode.Off
        return self._dataset


class ParquetToDeepLakeConverter:
    """Main converter class orchestrating the conversion process."""

    def __init__(self, s3_path: str, config: SchemaConfig):
        self.config = config
        self.db_manager = DeepLakeManager(self.config, s3_path)
        self.processor = ParquetProcessor(self.config)

    def get_parquet_files(self, folder_path: str) -> List[str]:
        """Get list of parquet files from folder."""
        try:
            files = os.listdir(folder_path)
            parquet_files = [f for f in files if f.endswith(".parquet")]
            return parquet_files
        except FileNotFoundError:
            print(f"Folder '{folder_path}' not found")
            return []

    def convert_folder(self, folder_path: str) -> None:
        """Convert all parquet files in a folder to DeepLake format."""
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

        dataset = self.db_manager.get_dataset()

        print(f"Processing {len(file_paths)} parquet files")
        for file_path in tqdm(file_paths, desc="Converting files", position=0):
            if not os.path.exists(file_path):
                print(f"Warning: File not found, skipping: {file_path}")
                continue
            self.processor.process_file(file_path, dataset)

        print("Conversion completed successfully!")

    def upsert_files(self, file_paths: List[str]) -> None:
        """Upsert a list of parquet files to DeepLake format (update existing or append new).

        Args:
            file_paths: List of full paths to parquet files
        """
        if not file_paths:
            print("No parquet files provided")
            return

        dataset = self.db_manager.get_dataset()

        for file_path in tqdm(file_paths, desc="Upserting files", position=0):
            if not os.path.exists(file_path):
                print(f"Warning: File not found, skipping: {file_path}")
                continue
            self.processor.process_file_upsert(file_path, dataset)

        print("✓ Upsert completed successfully!")
