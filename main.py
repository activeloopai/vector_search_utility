import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import deeplake
import requests

from schema_parser import parse_schema_file, EmbeddingConfig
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
        "--output", type=str, required=True, help="Output DeepLake dataset path"
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        help='JSON string with embedding configurations, e.g., \'[{"column_name":"title_emb","size":768,"quantized":false}]\'',
        default=None,
    )
    parser.add_argument(
        "--embedding",
        type=str,
        help="(Legacy) Single embedding column name (for backward compatibility)",
        default=None,
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        help="(Legacy) Size of the embedding vectors (for backward compatibility)",
        default=768
    )
    parser.add_argument(
        "--bm25-column",
        type=str,
        help="The string column to index with bm25 index",
        default="title1",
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

    # Parse embedding configurations
    embedding_configs = None
    if args.embeddings:
        # New way: JSON configuration for multiple embeddings
        try:
            embeddings_list = json.loads(args.embeddings)
            embedding_configs = [
                EmbeddingConfig(
                    column_name=emb["column_name"],
                    size=emb.get("size", 768),
                    quantized=emb.get("quantized", False)
                )
                for emb in embeddings_list
            ]
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Error parsing --embeddings JSON: {e}")
            print("Expected format: '[{\"column_name\":\"title_emb\",\"size\":768,\"quantized\":false}]'")
            return

    config = parse_schema_file(
        args.schema,
        embedding_configs=embedding_configs,
        embedding_column=args.embedding,
        embedding_size=args.embedding_size,
        bm25_column=args.bm25_column,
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
    print(f"  Embedding columns: {len(config.EMBEDDING_COLUMNS)}")
    for emb in config.EMBEDDING_COLUMNS:
        print(f"    -> {emb.column_name}: size={emb.size}, quantized={emb.quantized}")
    print(f"  Total columns: {len(config.all_columns)}\n")

    converter = ParquetToDeepLakeConverter(args.output, config, num_workers=args.num_workers)
    converter.convert_folder(args.source)

    enable_indexing(args.output)

    print("\n✓ Conversion completed successfully!")


if __name__ == "__main__":
    main()
