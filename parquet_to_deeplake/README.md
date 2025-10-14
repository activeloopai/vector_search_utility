# Parquet to DeepLake Converter - Modular Architecture

A refactored, modular implementation of the Parquet to DeepLake converter with improved separation of concerns and testability.

## Architecture

```
parquet_to_deeplake/
├── converters/          # PyArrow to numpy type converters
│   ├── arrow_converters.py      # Individual converter classes
│   └── converter_factory.py     # Factory for creating converters
├── filters/             # Data filtering utilities
│   └── data_filter.py           # Invalid data filtering
├── schema/              # Schema building
│   └── schema_builder.py        # DeepLake schema construction
├── processors/          # Core processing logic
│   ├── batch_processor.py       # Batch iteration and memory mgmt
│   └── parquet_processor.py     # Main parquet processing
├── operations/          # Dataset operations
│   └── upsert_handler.py        # Upsert logic (update/append)
├── transformers/        # Data transformation
│   └── data_transformer.py      # Batch data transformation
├── io/                  # File handling
│   └── file_handler.py          # Parquet file I/O
└── manager.py           # High-level orchestration
```

## Key Components

### Converters
- **ArrowConverter**: Base class for all converters
- **PrimitiveArrayConverter**: Handles int, float, bool types
- **ListArrayConverter**: Handles array/list types (including embeddings)
- **StringArrayConverter**: Handles string types
- **StructArrayConverter**: Handles struct types (converted to dicts)
- **ConverterFactory**: Creates appropriate converter based on data type

### Processors
- **BatchProcessor**: Manages batch iteration with memory optimization
- **ParquetProcessor**: Orchestrates conversion with dependency injection

### Operations
- **UpsertHandler**: Handles update/append logic for existing datasets

### Transformers
- **DeepLakeTransformer**: Transforms batch data to DeepLake format

## Usage

### Basic Usage (Same API as before)

```python
from parquet_to_deeplake import ParquetToDeepLakeConverter
from schema_parser import SchemaConfig

# Load configuration
config = SchemaConfig.from_json("schema.json")

# Create converter
converter = ParquetToDeepLakeConverter("s3://your-bucket/dataset", config)

# Convert files
converter.convert_files(["/path/to/file1.parquet", "/path/to/file2.parquet"])

# Or upsert files
converter.upsert_files(["/path/to/file.parquet"])
```

### Advanced Usage (Using Individual Components)

```python
from parquet_to_deeplake.converters import ConverterFactory
from parquet_to_deeplake.processors import ParquetProcessor
from parquet_to_deeplake.schema import DeepLakeSchemaBuilder

# Create custom components
converter_factory = ConverterFactory(
    embedding_column="my_embeddings",
    dict_columns={"custom_dict_col"}
)

# Use processors directly
processor = ParquetProcessor(config)
processor.process_file("data.parquet", dataset)
```

## Benefits

1. **Modularity**: Each component has a single, well-defined responsibility
2. **Testability**: Components can be unit tested independently
3. **Extensibility**: Easy to add new converters or operations
4. **Reusability**: Components can be used in different contexts
5. **Maintainability**: Smaller, focused classes are easier to understand

## Backward Compatibility

The original API is maintained through `parquet_to_deeplake_v2.py` which wraps the new modular implementation.

## Migration Guide

Existing code using the old `parquet_to_deeplake.py` will continue to work. To migrate:

1. Update imports:
   ```python
   # Old
   from parquet_to_deeplake import ParquetToDeepLakeConverter

   # New (same API)
   from parquet_to_deeplake import ParquetToDeepLakeConverter
   ```

2. The API remains the same, so no code changes needed!

3. To use new modular features:
   ```python
   from parquet_to_deeplake.converters import ListArrayConverter
   from parquet_to_deeplake.filters import InvalidDataFilter
   ```

## Testing

Basic import test:
```bash
python3 -c "from parquet_to_deeplake import ParquetToDeepLakeConverter; print('Success!')"
```

## Future Enhancements

- Add unit tests for each module
- Add logging support
- Add retry logic for S3 operations
- Support for additional data types
- Performance profiling and optimization
