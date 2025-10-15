"""Upsert operations handler for DeepLake datasets."""
from typing import Dict, List, Any
import deeplake
import numpy as np


class UpsertHandler:
    """Handles upsert operations (update existing or append new records)."""

    def __init__(self, dataset: deeplake.Dataset, unique_id_col: str):
        """Initialize upsert handler.

        Args:
            dataset: DeepLake dataset to perform operations on
            unique_id_col: Column name used as unique identifier
        """
        self.dataset = dataset
        self.unique_id_col = unique_id_col

    def find_existing_records(self, unique_ids: List[str]) -> Dict[str, int]:
        """Find existing records by unique IDs.

        Args:
            unique_ids: List of unique identifiers to search for

        Returns:
            Dictionary mapping unique_id -> dataset row index
        """
        # Build SQL query with proper string formatting
        str_ids = ', '.join([f"'{id}'" for id in unique_ids])
        query = (
            f"SELECT * FROM (SELECT {self.unique_id_col}, ROW_NUMBER() as r_id) "
            f"WHERE {self.unique_id_col} IN ({str_ids})"
        )

        view = self.dataset.query(query)

        # Extract results
        found_ids = view[self.unique_id_col][:]
        row_numbers = view['r_id'][:]

        return {
            uid: row_num for uid, row_num in zip(found_ids, row_numbers)
        }

    def update_record(
        self, dataset_idx: int, batch_data: Dict[str, Any], batch_idx: int
    ) -> None:
        """Update a single record in the dataset.

        Args:
            dataset_idx: Index in the dataset to update
            batch_data: Batch data containing new values
            batch_idx: Index in the batch data
        """
        for col, values in batch_data.items():
            self.dataset[col][dataset_idx] = values[batch_idx]

    def update_records(self, records_map: Dict[str, int], batch_data: Dict[str, Any]) -> int:
        """Update multiple existing records.

        Args:
            records_map: Dictionary mapping unique_id -> (dataset_idx, batch_idx)
            batch_data: Batch data containing new values

        Returns:
            Number of records updated
        """
        for uid, batch_idx in records_map.items():
            # Find dataset index from unique_ids
            existing_indices = self.find_existing_records([uid])
            if uid in existing_indices:
                dataset_idx = existing_indices[uid]
                self.update_record(dataset_idx, batch_data, batch_idx)

        return len(records_map)

    def extract_records_by_indices(
        self, batch_data: Dict[str, Any], indices: List[int]
    ) -> Dict[str, Any]:
        """Extract specific records from batch data by indices.

        Args:
            batch_data: Full batch data
            indices: List of indices to extract

        Returns:
            Dictionary with extracted records
        """
        extracted = {}
        for col, values in batch_data.items():
            if isinstance(values, np.ndarray):
                extracted[col] = values[indices]
            elif isinstance(values, list):
                extracted[col] = [values[i] for i in indices]
            else:
                extracted[col] = values[indices]
        return extracted

    def delete_records_batch(self, dataset_indices: List[int]) -> None:
        """Delete multiple records from the dataset efficiently.

        Args:
            dataset_indices: List of dataset row indices to delete (will be sorted in reverse)
        """
        # Sort in reverse order to avoid index shifting during deletion
        sorted_indices = sorted(dataset_indices, reverse=True)
        for idx in sorted_indices:
            self.dataset.delete(idx)


    def append_records(self, records_data: Dict[str, Any]) -> int:
        """Append new records to the dataset.

        Args:
            records_data: Dictionary of records to append (already transformed)

        Returns:
            Number of records appended
        """
        self.dataset.append(records_data)
        # Get batch size from first column
        first_col = next(iter(records_data.keys()))
        return len(records_data[first_col])
