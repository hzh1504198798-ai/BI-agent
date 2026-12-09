"""Ingestion facade: sources, typed tables, schema profiles and documents."""

from bi_agent.ingestion.doc_loader import DocumentSummary, load_documents, read_documents, store_documents, summarise
from bi_agent.ingestion.profiler import (
    infer_joins,
    profile_database,
    quote_ident,
    read_profiles,
    schema_text,
)
from bi_agent.ingestion.sources import (
    DOCUMENTS,
    MAX_FILES,
    TABULAR,
    Source,
    SourceError,
    decode_bytes,
    expand_sources,
    normalise_sources,
)
from bi_agent.ingestion.table_loader import IngestResult, ingest_tabular_files, infer_types, normalise_column

__all__ = [
    "DOCUMENTS",
    "MAX_FILES",
    "TABULAR",
    "DocumentSummary",
    "IngestResult",
    "Source",
    "SourceError",
    "decode_bytes",
    "expand_sources",
    "infer_joins",
    "infer_types",
    "ingest_tabular_files",
    "load_documents",
    "normalise_column",
    "normalise_sources",
    "profile_database",
    "quote_ident",
    "read_documents",
    "read_profiles",
    "schema_text",
    "store_documents",
    "summarise",
]
