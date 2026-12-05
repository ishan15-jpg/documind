"""PDF Processing Service for Documind.

Extracts text and tables from uploaded PDFs, converts tables to Markdown,
and chunks the content into overlapping segments with metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, runtime_checkable, Iterator, Generator
import io

import pymupdf
import pdfplumber


@dataclass
class ChunkMetadata:
    """Metadata attached to each chunk."""

    filename: str
    page: int
    chunk_index: int


@dataclass
class Chunk:
    """A segment of text extracted from a PDF, with metadata."""

    text: str
    metadata: ChunkMetadata


@runtime_checkable
class PDFProcessor(Protocol):
    """Protocol for PDF processing services."""

    def process(self, file_bytes: bytes, chunk_metadata: ChunkMetadata) -> List[Chunk]:
        """Extract text and tables from PDF bytes.

        Args:
            file_bytes: Raw PDF file bytes.

        Returns:
            List of Chunk objects with text and metadata.
        """
        ...


@runtime_checkable
class Chunker(Protocol):
    """Protocol for chunking services."""

    def chunk(self, text: str, metadata: ChunkMetadata) -> List[Chunk]:
        """Split text into overlapping chunks.

        Args:
            text: Text to chunk.
            metadata: Metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        ...


class FixedSizeChunker:
    """Fixed-size chunker with overlap (default: 1000 chars, 200 overlap)."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: ChunkMetadata) -> List[Chunk]:
        """Split text into fixed-size overlapping chunks.

        Args:
            text: Text to chunk.
            metadata: Metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        if not text or not text.strip():
            return []

        chunks: List[Chunk] = []
        start = 0
        index = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_text = text[start:end]

            if not chunk_text.strip():
                break

            chunks.append(Chunk(text=chunk_text, metadata=ChunkMetadata(
                filename=metadata.filename,
                page=metadata.page,
                chunk_index=index,
            )))

            index += 1
            # Advance: move start forward by (chunk_size - overlap)
            start += self.chunk_size - self.overlap

        return chunks


class PyMuPDFPDFProcessor:
    """PDF processor using PyMuPDF for text extraction and pdfplumber for tables."""

    def process(self, file_bytes: bytes, chunk_metadata: ChunkMetadata) -> List[Chunk]:
        """Extract text and tables from PDF bytes.

        Args:
            file_bytes: Raw PDF file bytes.

        Returns:
            List of Chunk objects with text and metadata.
        """
        chunks: List[Chunk] = []
        for chunk in self.process_streaming(file_bytes, chunk_metadata):
            chunks.append(chunk)
        return chunks

    def process_streaming(self, file_bytes: bytes, chunk_metadata: ChunkMetadata) -> Generator[Chunk, None, None]:
        """Extract text and tables from PDF bytes page-by-page (streaming).

        This method yields chunks incrementally without loading the entire
        PDF into memory at once, suitable for large PDFs.

        Args:
            file_bytes: Raw PDF file bytes.
            chunk_metadata: Base metadata for chunks.

        Yields:
            Chunk objects with text and metadata, one at a time.
        """
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        chunk_metadata.filename = chunk_metadata.filename or "example.pdf"
        chunk_index = 0

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # Extract text
            text = page.get_text("text", sort=True) or ""

            # Extract tables using pdfplumber
            table_markdown_parts: List[str] = []
            try:
                with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                    if page_num < len(pdf.pages):
                        page_pdf = pdf.pages[page_num]
                        tables = page_pdf.extract_tables()
                        for table in tables:
                            if table:
                                markdown = table_to_markdown(table)
                                if markdown:
                                    table_markdown_parts.append(markdown)
            except Exception:
                # pdfplumber may fail on some PDFs; continue with text-only
                pass

            # Merge text + tables, preserving page order
            if table_markdown_parts:
                text = f"{text}\n\n[Tables]\n" + "\n\n".join(table_markdown_parts)

            metadata = ChunkMetadata(
                filename=chunk_metadata.filename,
                page=page_num + 1,
                chunk_index=chunk_index,
            )

            page_chunks = FixedSizeChunker().chunk(text, ChunkMetadata(
                filename=metadata.filename,
                page=page_num + 1,
                chunk_index=chunk_index,
            ))
            chunk_index += 1
            for chunk in page_chunks:
                yield chunk

        doc.close()


def table_to_markdown(table: List[List[str]]) -> str:
    """Convert a table (list of rows, each row is list of cell strings) to Markdown.

    Args:
        table: Table data from pdfplumber.extract_tables().

    Returns:
        Markdown string representation of the table, or empty string if no content.
    """
    if not table or not any(row for row in table):
        return ""

    # Filter out rows where all cells are empty
    filtered = [row for row in table if any(cell.strip() for cell in row)]
    if not filtered:
        return ""

    # Ensure all rows have the same number of columns (pad with empty strings)
    n_cols = max(len(row) for row in filtered)
    for row in filtered:
        while len(row) < n_cols:
            row.append("")

    lines: List[str] = []
    # Header row
    header = " | ".join(cell.replace("|", "\\|") if cell else "" for cell in filtered[0])
    lines.append(f"| {header} |")
    lines.append("| " + " | ".join("---" for _ in filtered[0]) + " |")

    # Data rows
    for row in filtered[1:]:
        cells = " | ".join(cell.replace("|", "\\|") if cell else "" for cell in row)
        lines.append(f"| {cells} |")

    return "\n".join(lines)


def process_pdf(file_bytes: bytes, chunk_metadata: ChunkMetadata, processor: PDFProcessor | None = None,
                chunker: FixedSizeChunker | None = None) -> List[Chunk]:
    """Convenience function to process a PDF and return chunks.

    Args:
        file_bytes: Raw PDF file bytes.
        processor: PDFProcessor instance (uses PyMuPDFPDFProcessor if None).
        chunker: FixedSizeChunker instance (uses default if None).

    Returns:
        List of Chunk objects.
    """
    processor = processor or PyMuPDFPDFProcessor()
    chunk_metadata = chunk_metadata or ChunkMetadata(filename="")
    chunker = chunker or FixedSizeChunker()

    chunks = processor.process(file_bytes, chunk_metadata)

    # Ensure all chunks have proper filename metadata
    # (will be set by the caller/upload handler)
    for chunk in chunks:
        if chunk.metadata.filename == "":
            chunk.metadata = ChunkMetadata(
                filename="",
                page=chunk.metadata.page,
                chunk_index=chunk.metadata.chunk_index,
            )

    return chunks


if __name__ == "__main__":
    import sys

    # Simple CLI test
    if len(sys.argv) < 2:
        print("Usage: python -m pdf_processor <pdf_path>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    with open(pdf_path, "rb") as f:
        file_bytes = f.read()

    chunks = process_pdf(file_bytes)
    print(f"Extracted {len(chunks)} chunks from {pdf_path}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} (page {chunk.metadata.page}) ---")
        print(chunk.text[:200] + ("..." if len(chunk.text) > 200 else ""))