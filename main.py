import argparse
import os
from pathlib import Path
from typing import List, Optional

import deeplake
import requests

from schema_parser import parse_schema_file
from parquet_to_deeplake import ParquetToDeepLakeConverter


# Configuration
ACTIVELOOP_TOKEN = os.environ.get(
    "ACTIVELOOP_TOKEN",
    "",
)
BASE_URL = os.environ.get("VECTOR_SEARCH_API_URL", "http://0.0.0.0:8080/api")


def get_auth_headers() -> dict:
    """Generate authentication headers for API requests."""
    return {"Authorization": f"BEARER {ACTIVELOOP_TOKEN}"}


def update_dataset_request(org_id: str, ds_name: str) -> None:
    """Notify the vector search API to update dataset index.

    Args:
        org_id: Organization ID
        ds_name: Dataset name

    Raises:
        requests.HTTPError: If the API request fails
    """
    url = f"{BASE_URL}/vector-search/update/{org_id}/{ds_name}"

    try:
        print(f"Notifying API to update dataset {org_id}/{ds_name}...")
        response = requests.patch(url, headers=get_auth_headers(), timeout=30)
        response.raise_for_status()
        print(f"✓ Dataset {org_id}/{ds_name} update notification sent successfully.")
    except requests.RequestException as e:
        print(f"✗ Failed to notify API for dataset {org_id}/{ds_name}: {e}")
        if hasattr(e, "response") and e.response is not None:
            print(f"  Response: {e.response.text}")
        raise


def enable_indexing(output_path: str) -> None:
    """Enable indexing mode on the dataset.

    Args:
        output_path: Path to the DeepLake dataset
    """
    print("\nEnabling indexing mode...")
    ds = deeplake.open(output_path)
    ds.indexing_mode = deeplake.IndexingMode.Always
    ds.commit()
    print("✓ Indexing enabled and committed.")

def main():
    parser = argparse.ArgumentParser(
        description="Convert Parquet files to DeepLake format with the given schema."
    )
    parser.add_argument(
        "--schema", type=str, required=True, help="Schema configuration file path"
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Source folder containing parquet files",
    )
    parser.add_argument(
        "--files",
        type=str,
        nargs="+",
        help="List of parquet file paths to process",
    )
    parser.add_argument(
        "--org-id",
        type=str,
        required=True,
        help="Organization ID for API update notification",
    )
    parser.add_argument(
        "--ds-name",
        type=str,
        required=True,
        help="Dataset name for API update notification",
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output DeepLake dataset path"
    )
    parser.add_argument(
        "--embedding", type=str, help="Embedding column name", default="title_emb"
    )
    parser.add_argument(
        "--embedding-size", type=int, help="Size of the embedding vectors", default=768
    )
    parser.add_argument(
        "--inverted-column",
        type=str,
        help="The string column to index with inverted index",
        default="title1",
    )
    parser.add_argument(
        "--unique-id-column",
        type=str,
        help="The column to use as unique ID for each record",
        default="video_id",
    )
    parser.add_argument(
        "--upsert",
        action="store_true",
        help="Enable upsert mode: update existing records or append new ones based on unique-id-column",
        default=False,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Number of parallel workers for processing (default: 1, only for append mode)",
        default=1,
    )

    args = parser.parse_args()

    if not args.source and not args.files:
        parser.error("Either --source or --files must be provided")

    schema_path = Path(args.schema)
    if not schema_path.exists():
        print(f"Error: Schema file not found at {args.schema}")
        return

    print(f"Parsing schema from {args.schema}...")
    config = parse_schema_file(
        args.schema,
        args.embedding,
        args.embedding_size,
        args.inverted_column,
        args.unique_id_column,
    )

    print(f"\nParsed Schema Configuration:")
    print(f"  String columns: {len(config.STRING_COLUMNS)}")
    print(f"  Integer columns: {len(config.INT_COLUMNS)}")
    print(f"  Long columns: {len(config.LONG_COLUMNS)}")
    print(f"  Float columns: {len(config.FLOAT_COLUMNS)}")
    print(f"  Double columns: {len(config.DOUBLE_COLUMNS)}")
    print(f"  Boolean columns: {len(config.BOOL_COLUMNS)}")
    print(f"  Timestamp columns: {len(config.TIMESTAMP_COLUMNS)}")
    print(f"  Array columns (simple): {len(config.ARRAY_COLUMNS)}")
    print(f"  Dict columns (complex): {len(config.DICT_COLUMNS)}")
    if config.DICT_COLUMNS:
        print(f"    -> {', '.join(config.DICT_COLUMNS)}")
    print(f"  Embedding column: {config.EMBEDDING_COLUMN}")
    print(f"  Embedding size: {config.EMBEDDING_SIZE}")
    print(f"  Total columns: {len(config.all_columns)}\n")

    converter = ParquetToDeepLakeConverter(args.output, config, num_workers=args.num_workers)

    if args.upsert and not args.files:
        parser.error("--upsert mode requires --files (list of parquet files)")

    if args.upsert:
        print(f"Upserting {len(args.files)} parquet files to {args.output}...")
        converter.upsert_files(args.files)
    elif args.files:
        print(f"Converting {len(args.files)} parquet files to {args.output}...")
        converter.convert_files(args.files)
    else:
        print(f"Converting parquet files from {args.source} to {args.output}...")
        converter.convert_folder(args.source)

    enable_indexing(args.output)

    try:
        if args.files:
            update_dataset_request(args.org_id, args.ds_name)
    except requests.RequestException as e:
        print(f"Warning: API notification failed, but dataset conversion succeeded: {e}")

    print("\n✓ Conversion completed successfully!")


if __name__ == "__main__":
    main()
