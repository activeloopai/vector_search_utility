import argparse
from pathlib import Path
from schema_parser import parse_schema_file
from parquet_to_deeplake import ParquetToDeepLakeConverter
import deeplake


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
        required=True,
        help="Source folder containing parquet files",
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

    args = parser.parse_args()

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

    print(f"Converting parquet files from {args.source} to {args.output}...")
    converter = ParquetToDeepLakeConverter(args.output, config)
    converter.convert_folder(args.source)

    print("\nIndexing dataset...")
    ds = deeplake.open(args.output)
    ds.indexing_mode = deeplake.IndexingMode.Always
    ds.commit()
    print("\nConversion completed successfully!")


if __name__ == "__main__":
    main()
