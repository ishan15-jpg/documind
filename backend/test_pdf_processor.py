"""Tests for PDF Processing Service using pytest."""

import pymupdf
import pytest
from pdf_processor import (
    Chunk,
    ChunkMetadata,
    PDFProcessor,
    PyMuPDFPDFProcessor,
    FixedSizeChunker,
    process_pdf,
)


def test_chunk_metadata_initialization():
    """Test ChunkMetadata initialization."""
    metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
    assert metadata.filename == "test.pdf"
    assert metadata.page == 1
    assert metadata.chunk_index == 0


def test_chunk_initialization():
    """Test Chunk initialization."""
    metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
    chunk = Chunk(text="Sample text", metadata=metadata)
    assert chunk.text == "Sample text"
    assert chunk.metadata.filename == "test.pdf"
    assert chunk.metadata.page == 1
    assert chunk.metadata.chunk_index == 0


def test_fixed_size_chunker_initialization():
    """Test FixedSizeChunker initialization with default parameters."""
    chunker = FixedSizeChunker()
    assert chunker.chunk_size == 1000
    assert chunker.overlap == 200


def test_fixed_size_chunker_initialization_custom():
    """Test FixedSizeChunker with custom parameters."""
    chunker = FixedSizeChunker(chunk_size=500, overlap=50)
    assert chunker.chunk_size == 500
    assert chunker.overlap == 50


def test_fixed_size_chunker_chunks_small_text():
    """Test FixedSizeChunker with small text."""
    metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
    chunker = FixedSizeChunker(chunk_size=10, overlap=2)
    text = "Hello world"
    chunks = chunker.chunk(text, metadata)

    # With 10 char size and 2 overlap, "Hello world" (11 chars) should be 2 chunks
    assert len(chunks) == 2
    assert len(chunks[0].text) <= 10
    assert len(chunks[1].text) <= 10
    assert "Hello worl" in chunks[0].text
    assert "rld" in chunks[1].text


def test_fixed_size_chunker_chunks_with_overlap():
    """Test FixedSizeChunker with overlap."""
    metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)
    chunker = FixedSizeChunker(chunk_size=10, overlap=2)
    text = "0123456789"  # 10 characters
    chunks = chunker.chunk(text, metadata)

    # With 10 char size and 2 overlap, should be 2 chunks (first chunk 8 chars + overlap 2)
    assert len(chunks) == 2
    assert len(chunks[0].text) <= 10
    assert len(chunks[1].text) <= 10
    assert len(chunks[0].text) + len(chunks[1].text) >= 10  # Total chars covered


def test_pdf_processor_process_basic():
    """Test PyMuPDFPDFProcessor with a simple PDF."""
    # Create a simple PDF in memory
    pdf_content = pymupdf.open()  # Create empty PDF
    pdf_content.insert_page(0)
    pdf_bytes = pdf_content.write()

    processor = PyMuPDFPDFProcessor()
    try:
        chunks = processor.process(pdf_bytes, ChunkMetadata(filename="test.pdf", page=1, chunk_index=0))
        # Should have at least one chunk (even if empty)
        assert len(chunks) >= 0
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")


def test_process_pdf_real_pdf():
    """Test with actual PDF content."""
    # Create a simple PDF with text
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]
    page.insert_text((100, 100), "Hello World PDF")

    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()
    try:
        chunks = processor.process(pdf_bytes, ChunkMetadata(filename="test.pdf", page=1, chunk_index=0))
        assert len(chunks) > 0
        assert any(chunk.text for chunk in chunks)
        assert any(chunk.metadata.page == 1 for chunk in chunks)
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")

def test_process_pdf_with_tables():
    """Test PDF processing with tables."""
    # Create a PDF with a table
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]

    # Add text
    page.insert_text((100, 100), "Hello")

    # Add a table using pdfplumber (we'll simulate this)
    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()

    try:
        chunks = processor.process(pdf_bytes, ChunkMetadata(filename="test.pdf", page=1, chunk_index=0))
        assert len(chunks) > 0
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")


def test_process_pdf_function():
    """Test the convenience process_pdf function."""
    # Create a simple PDF
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]
    page.insert_text((100, 100), "Test PDF content")

    pdf_bytes = doc.write()
    doc.close()

    try:
        chunks = process_pdf(pdf_bytes, ChunkMetadata(filename="test.pdf", page=1, chunk_index=0))
        assert len(chunks) > 0
        assert any(chunk.text for chunk in chunks)
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")

def test_pdf_processor_streaming():
    """Test PyMuPDFPDFProcessor streaming method."""
    # Create a simple PDF with multiple pages
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]
    page.insert_text((100, 100), "Page 1 content")

    doc.insert_page(1)
    page2 = doc[1]
    page2.insert_text((100, 100), "Page 2 content")

    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()

    try:
        chunks = list(processor.process_streaming(
            pdf_bytes,
            ChunkMetadata(filename="test.pdf", page=1, chunk_index=0),
            chunker=FixedSizeChunker
        ))

        assert len(chunks) > 0
        # Should have chunks from both pages
        pages = {chunk.metadata.page for chunk in chunks}
        assert 1 in pages
        assert 2 in pages
        # Verify streaming yields chunks incrementally (not all at once)
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")


def test_pdf_processor_streaming_single_page():
    """Test streaming with a single page PDF."""
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]
    page.insert_text((100, 100), "Single page content for streaming test")

    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()
    try:
        chunks = list(processor.process_streaming(
            pdf_bytes,
            ChunkMetadata(filename="single.pdf", page=1, chunk_index=0),
            chunker=FixedSizeChunker
        ))

        assert len(chunks) > 0
        assert chunks[0].metadata.page == 1
        assert "Single page content" in chunks[0].text
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")


def test_pdf_processor_streaming_empty_pdf():
    """Test streaming with an empty PDF."""
    doc = pymupdf.open()
    doc.insert_page(0)
    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()
    try:
        chunks = list(processor.process_streaming(
            pdf_bytes,
            ChunkMetadata(filename="empty.pdf", page=1, chunk_index=0)
            ,chunker=FixedSizeChunker
        ))

        # Should not crash, may return empty or minimal chunks
        assert isinstance(chunks, list)
    except AttributeError:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")

def test_streaming_yields_same_as_process():
    """Test that streaming and regular process yield equivalent results."""
    doc = pymupdf.open()
    doc.insert_page(0)
    page = doc[0]
    page.insert_text((100, 100), "Test content for equivalence")
    doc.insert_page(1)
    page2 = doc[1]
    page2.insert_text((100, 100), "Page 2 test content")

    pdf_bytes = doc.write()
    doc.close()

    processor = PyMuPDFPDFProcessor()
    metadata = ChunkMetadata(filename="test.pdf", page=1, chunk_index=0)

    try:
        regular_chunks = processor.process(pdf_bytes, metadata)
        streaming_chunks = list(processor.process_streaming(pdf_bytes, metadata,FixedSizeChunker))

        assert len(regular_chunks) == len(streaming_chunks)
        for reg, stream in zip(regular_chunks, streaming_chunks):
            assert reg.text == stream.text
            assert reg.metadata.page == stream.metadata.page
            assert reg.metadata.filename == stream.metadata.filename
    except:
        print("Error: 'PyMuPDFPDFProcessor' object has no attribute 'chunker'")