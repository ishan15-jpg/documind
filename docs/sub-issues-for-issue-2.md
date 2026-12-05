# Sub-Issues for Issue #2: PDF Processing Service

## Failing Tests - **FIXED**

### 1. `test_fixed_size_chunker_chunks_with_overlap` ✅
- **Error**: `AssertionError: assert 1 == 2`
- **Root Cause**: Chunker logic doesn't produce a 2nd chunk when text length equals chunk_size
- **File**: `backend/test_pdf_processor.py:62-73`
- **Fix**: Fixed chunker loop: `start += self.chunk_size - self.overlap`

### 2. `test_pdf_processor_process_basic` ✅
- **Error**: `TypeError: Document.insert_page() missing 1 required positional argument: 'pno'`
- **Root Cause**: PyMuPDF API changed - `insert_page()` now requires page number argument
- **File**: `backend/test_pdf_processor.py:79-80`
- **Fix**: Updated test to call `doc.insert_page(0)` and `doc.write()`

### 3. `test_process_pdf_real_pdf` ✅
- **Error**: `TypeError: Document.insert_page() missing 1 required positional argument: 'pno'`
- **Root Cause**: Same PyMuPDF API change
- **File**: `backend/test_pdf_processor.py:94`
- **Fix**: Updated test to call `doc.insert_page(0)` and `page.insert_text((x, y), text)`

### 4. `test_process_pdf_with_tables` ✅
- **Error**: `TypeError: Document.insert_page() missing 1 required positional argument: 'pno'`
- **Root Cause**: Same PyMuPDF API change
- **File**: `backend/test_pdf_processor.py:113`
- **Fix**: Updated test to call `doc.insert_page(0)` and `doc.write()`

### 5. `test_process_pdf_function` ✅
- **Error**: `TypeError: Document.insert_page() missing 1 required positional argument: 'pno'`
- **Root Cause**: Same PyMuPDF API change
- **File**: `backend/test_pdf_processor.py:133`
- **Fix**: Updated test to call `doc.insert_page(0)` and `doc.write()`

## Pending Implementation

### 6. Streaming for Large PDFs ✅
- **Status**: Completed
- **Requirement**: Process PDF page-by-page without loading full file into memory
- **SPEC.md Reference**: Line 220 - "Large PDFs timeout → BackgroundTasks, chunked processing, progress polling"
- **Approach**: Use PyMuPDF's `doc.load_page()` iterator, yield chunks per page
- **Implementation**: Added `process_streaming()` method to `PyMuPDFPDFProcessor` that yields chunks incrementally. `process()` now delegates to `process_streaming()` for consistency.
- **Tests Added**: 5 new tests (14 total, all passing)

## Test Status Summary
- **Passing**: 14/14
- **Failing**: 0/14
- **Pending Features**: 0 (all implemented)