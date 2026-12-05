import pytest
from fastapi.testclient import TestClient
from main import app
import os

client = TestClient(app)

def test_upload_pdf():
    # Create a dummy PDF
    import pymupdf
    doc = pymupdf.open()
    doc.insert_page(0)
    pdf_bytes = doc.write()
    doc.close()

    # Upload
    response = client.post(
        "/api/upload",
        files={"file": ("test.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "session_id" in data
    assert data["filename"] == "test.pdf"
    assert data["status"] == "ready"

    # Verify status
    status_response = client.get(f"/api/session/{data['session_id']}/status")
    assert status_response.status_code == 200

    # Cleanup
    client.delete(f"/api/session/{data['session_id']}")
