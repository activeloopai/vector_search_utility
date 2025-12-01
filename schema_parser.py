"""Schema parser for converting schema.txt to DeepLake SchemaConfig."""

import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class EmbeddingConfig:
    """Configuration for a single embedding column."""

    column_name: str
    size: int = 768
    quantized: bool = False
    matrix: bool = False


@dataclass
class SchemaConfig:
    """Dynamic schema configuration parsed from schema file."""

    STRING_COLUMNS: List[str]
    INT_COLUMNS: List[str]
    LONG_COLUMNS: List[str]
    FLOAT_COLUMNS: List[str]
    DOUBLE_COLUMNS: List[str]
    BOOL_COLUMNS: List[str]
    TIMESTAMP_COLUMNS: List[str]
    ARRAY_COLUMNS: List[str]  # Simple arrays (e.g., embeddings with primitive types)
    DICT_COLUMNS: List[str]  # Complex arrays with struct/nested types
    EMBEDDING_COLUMNS: List[EmbeddingConfig]  # List of embedding configurations
    BM25_COLUMN: str
    BATCH_SIZE: int = 200_000  # Default batch size for processing

    # Backward compatibility properties
    @property
    def EMBEDDING_COLUMN(self) -> str:
        """Return the first embedding column name for backward compatibility."""
        return self.EMBEDDING_COLUMNS[0].column_name if self.EMBEDDING_COLUMNS else ""

    @property
    def EMBEDDING_SIZE(self) -> int:
        """Return the first embedding size for backward compatibility."""
        return self.EMBEDDING_COLUMNS[0].size if self.EMBEDDING_COLUMNS else 768

    @property
    def embedding_column_names(self) -> List[str]:
        """Return list of all embedding column names."""
        return [emb.column_name for emb in self.EMBEDDING_COLUMNS]

    @property
    def all_columns(self) -> List[str]:
        """Return all column names in processing order."""
        return (
            self.STRING_COLUMNS
            + self.LONG_COLUMNS
            + self.INT_COLUMNS
            + self.FLOAT_COLUMNS
            + self.DOUBLE_COLUMNS
            + self.BOOL_COLUMNS
            + self.TIMESTAMP_COLUMNS
            + self.ARRAY_COLUMNS
            + self.DICT_COLUMNS
        )


class SchemaParser:
    """Parses schema.txt files in Spark schema format."""

    TYPE_MAPPING = {
        "string": "STRING",
        "long": "LONG",
        "integer": "INT",
        "float": "FLOAT",
        "double": "DOUBLE",
        "boolean": "BOOL",
        "timestamp": "TIMESTAMP",
    }

    def __init__(
        self,
        schema_path: str,
        embedding_configs: Optional[List[EmbeddingConfig]] = None,
        embedding_column: Optional[str] = None,
        embedding_size: int = 768,
        bm25_column: str = "title1",
    ):
        """
        Initialize schema parser.

        Args:
            schema_path: Path to schema.txt file
            embedding_configs: List of EmbeddingConfig objects (preferred)
            embedding_column: Name of the embedding column (legacy, for backward compatibility)
            embedding_size: Size of embedding vectors (legacy, for backward compatibility)
            bm25_column: Name of the column to index with bm25 index
        """
        self.schema_path = schema_path
        self.bm25_column = bm25_column

        # Handle backward compatibility: if embedding_configs not provided, use legacy params
        if embedding_configs is not None:
            self.embedding_configs = embedding_configs
        elif embedding_column is not None:
            # Legacy mode: single embedding column
            self.embedding_configs = [
                EmbeddingConfig(
                    column_name=embedding_column,
                    size=embedding_size,
                    quantized=False
                )
            ]
        else:
            # Default: single embedding with default name
            self.embedding_configs = [
                EmbeddingConfig(
                    column_name="title_emb",
                    size=768,
                    quantized=False
                )
            ]

    def parse(self) -> SchemaConfig:
        """Parse schema file and return SchemaConfig."""
        columns_by_type = {
            "STRING": [],
            "INT": [],
            "LONG": [],
            "FLOAT": [],
            "DOUBLE": [],
            "BOOL": [],
            "TIMESTAMP": [],
            "ARRAY": [],
            "DICT": [],
        }

        with open(self.schema_path, "r") as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            parsed = self._parse_line(line)
            if parsed:
                column_name, column_type = parsed

                if column_type == "ARRAY":
                    if i + 1 < len(lines):
                        next_line = lines[i + 1]
                        if "struct" in next_line:
                            # Complex array -> treat as dict
                            columns_by_type["DICT"].append(column_name)
                        else:
                            # Simple array (e.g., float elements)
                            columns_by_type["ARRAY"].append(column_name)
                elif column_type in columns_by_type:
                    columns_by_type[column_type].append(column_name)

        return SchemaConfig(
            STRING_COLUMNS=columns_by_type["STRING"],
            INT_COLUMNS=columns_by_type["INT"],
            LONG_COLUMNS=columns_by_type["LONG"],
            FLOAT_COLUMNS=columns_by_type["FLOAT"],
            DOUBLE_COLUMNS=columns_by_type["DOUBLE"],
            BOOL_COLUMNS=columns_by_type["BOOL"],
            TIMESTAMP_COLUMNS=columns_by_type["TIMESTAMP"],
            ARRAY_COLUMNS=columns_by_type["ARRAY"],
            DICT_COLUMNS=columns_by_type["DICT"],
            EMBEDDING_COLUMNS=self.embedding_configs,
            BM25_COLUMN=self.bm25_column,
            BATCH_SIZE=200_000,
        )

    def _parse_line(self, line: str) -> Tuple[str, str] | None:
        """
        Parse a single schema line.

        Format: " |-- column_name: type (nullable = true)"

        Returns:
            Tuple of (column_name, type_category) or None if not a column definition
        """
        match = re.match(r"\s*\|--\s+(\w+):\s+(\w+)", line)
        if not match:
            return None

        column_name = match.group(1)
        column_type = match.group(2)

        if column_type == "array":
            return (column_name, "ARRAY")

        type_category = self.TYPE_MAPPING.get(column_type)
        if type_category:
            return (column_name, type_category)

        return None


def parse_schema_file(
    schema_path: str,
    embedding_configs: Optional[List[EmbeddingConfig]] = None,
    embedding_column: Optional[str] = None,
    embedding_size: int = 768,
    bm25_column: str = "title1",
) -> SchemaConfig:
    """
    Convenience function to parse a schema file.

    Args:
        schema_path: Path to schema.txt file
        embedding_configs: List of EmbeddingConfig objects (preferred way)
        embedding_column: Name of the embedding column (legacy, for backward compatibility)
        embedding_size: Size of embedding vectors (legacy, for backward compatibility)
        bm25_column: Name of the column to index with bm25 index

    Returns:
        SchemaConfig object

    Examples:
        # New way: multiple embeddings with different configurations
        embeddings = [
            EmbeddingConfig("title_emb", size=768, quantized=False),
            EmbeddingConfig("description_emb", size=1024, quantized=True),
        ]
        config = parse_schema_file("schema.txt", embedding_configs=embeddings)

        # Legacy way: single embedding (backward compatible)
        config = parse_schema_file("schema.txt", embedding_column="title_emb", embedding_size=768)
    """
    parser = SchemaParser(
        schema_path=schema_path,
        embedding_configs=embedding_configs,
        embedding_column=embedding_column,
        embedding_size=embedding_size,
        bm25_column=bm25_column,
    )
    return parser.parse()
