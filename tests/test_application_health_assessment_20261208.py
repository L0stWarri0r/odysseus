"""POST /api/embeddings/models/{model}/download must not return exception text.

A failed download is HTTP 500 {"error": "Download failed"}.
The exception is logged and is not returned. An HTTPException from the
model constructor is still passed through. Unknown models, a missing
fastembed install, an already-downloaded model, an in-progress download,
and a successful download stay as they were. Setting an embedding
endpoint still leaks. Personal file delete, directory add/remove,
session auto-sort, memory import, gallery replace, and the research
routes still leak. Clients were not changed.
"""
import logging
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261208.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import routes.embedding_routes as embedding_routes
from routes.embedding_routes import setup_embedding_routes

_DOWNLOAD_SECRET = "DOWNLOAD_SECRET embedding model token=do-not-return"
_FIXED_ERROR = "Download failed"
_LOG = "Error downloading embedding model"
_REFUSED = "Download refused"
_ADMIN_ONLY = "Admin only"
_MODEL = "acme/embed"
_MISSING = "missing/embed"
_URL = f"/api/embeddings/models/{_MODEL}/download"

_router = setup_embedding_routes()
_SENTINEL = object()


class _Catalog:
    def __init__(self):
        self.models = [{"model": _MODEL, "sources": {"hf": ""}}]
        self.calls = []
        self.error = None

    def install(self):
        mod = types.ModuleType("fastembed")
        catalog = self

        class TextEmbedding:
            def __init__(self, model_name=None, cache_dir=None):
                catalog.calls.append((model_name, cache_dir))
                if catalog.error is not None:
                    raise catalog.error

            @staticmethod
            def list_supported_models():
                return list(catalog.models)

        mod.TextEmbedding = TextEmbedding
        sys.modules["fastembed"] = mod


_catalog = _Catalog()


@pytest.fixture(autouse=True)
def _reset_download_state():
    previous = sys.modules.get("fastembed", _SENTINEL)
    embedding_routes._downloading.clear()
    _catalog.models = [{"model": _MODEL, "sources": {"hf": ""}}]
    _catalog.calls = []
    _catalog.error = None
    _catalog.install()
    yield
    embedding_routes._downloading.clear()
    if previous is _SENTINEL:
        sys.modules.pop("fastembed", None)
    else:
        sys.modules["fastembed"] = previous


def _client(username, *, is_admin=True):
    app = FastAPI()
    auth = MagicMock()
    auth.is_configured = True
    auth.is_admin.return_value = is_admin
    app.state.auth_manager = auth

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _post(username="alice", *, model=_MODEL, is_admin=True):
    return _client(username, is_admin=is_admin).post(
        f"/api/embeddings/models/{model}/download"
    )


def _assert_no_secret(resp):
    assert _DOWNLOAD_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Download failed:" not in resp.text
    assert "Failed to download" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def test_download_runtime_error_is_500_and_hides_the_secret(caplog):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    _catalog.error = RuntimeError(_DOWNLOAD_SECRET)

    resp = _post()

    _assert_fixed(resp)
    assert _catalog.calls == [(_MODEL, _catalog.calls[0][1])]
    assert len(_catalog.calls) == 1
    assert _MODEL not in embedding_routes._downloading
    assert _LOG in caplog.text
    assert _DOWNLOAD_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert "Download failed:" not in caplog.text
    assert "Failed to download" not in caplog.text


def test_download_http_exception_is_reraised(caplog):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    _catalog.error = HTTPException(status_code=409, detail=_REFUSED)

    resp = _post()

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    assert len(_catalog.calls) == 1
    assert _catalog.calls[0][0] == _MODEL
    assert _MODEL not in embedding_routes._downloading
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _DOWNLOAD_SECRET not in caplog.text
    assert _DOWNLOAD_SECRET not in resp.text


def test_unknown_model_stays_404():
    resp = _post(model=_MISSING)

    assert resp.status_code == 404
    assert resp.json()["detail"].startswith("Unknown model:")
    assert _MISSING in resp.json()["detail"]
    assert "error" not in resp.json()
    assert _catalog.calls == []
    assert embedding_routes._downloading == {}
    assert _DOWNLOAD_SECRET not in resp.text


def test_fastembed_missing_stays_503():
    sys.modules["fastembed"] = None
    try:
        resp = _post()
    finally:
        _catalog.install()

    assert resp.status_code == 503
    assert resp.json()["detail"] == "fastembed is not installed"
    assert "error" not in resp.json()
    assert _catalog.calls == []
    assert embedding_routes._downloading == {}
    assert _DOWNLOAD_SECRET not in resp.text


def test_already_downloaded_stays_200(monkeypatch):
    _catalog.models = [{"model": _MODEL, "sources": {"hf": "acme/embed-onnx"}}]
    monkeypatch.setattr(embedding_routes, "_is_downloaded", lambda hf_source: True)

    resp = _post()

    assert resp.status_code == 200
    assert resp.json() == {"status": "already_downloaded", "model": _MODEL}
    assert "error" not in resp.json()
    assert _catalog.calls == []
    assert _MODEL not in embedding_routes._downloading
    assert _DOWNLOAD_SECRET not in resp.text


def test_already_downloading_stays_200():
    embedding_routes._downloading[_MODEL] = True
    try:
        resp = _post()
        assert resp.status_code == 200
        assert resp.json() == {"status": "already_downloading", "model": _MODEL}
        assert "error" not in resp.json()
        assert _catalog.calls == []
        assert embedding_routes._downloading.get(_MODEL) is True
        assert _DOWNLOAD_SECRET not in resp.text
    finally:
        embedding_routes._downloading.pop(_MODEL, None)


def test_successful_download_stays_200(caplog):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")

    resp = _post()

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "downloaded"
    assert body["model"] == _MODEL
    assert "error" not in body
    assert len(_catalog.calls) == 1
    assert _catalog.calls[0][0] == _MODEL
    assert _MODEL not in embedding_routes._downloading
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_anonymous_caller_is_403(caplog):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")

    resp = _post(username=None)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert _catalog.calls == []
    assert embedding_routes._downloading == {}
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_non_admin_caller_is_403(caplog):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")

    resp = _post(is_admin=False)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert _catalog.calls == []
    assert embedding_routes._downloading == {}
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_download_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def embedding_error(") == 1
    assert source.count('embedding_error("Download failed")') == 1
    assert source.count('embedding_error("Endpoint unreachable"') == 0
    assert "def personal_error(" not in source
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source
    assert source.index("def _save_custom_endpoint(") < source.index("def embedding_error(")
    assert source.index("def embedding_error(") < source.index("def setup_embedding_routes(")
    before = source.split("def embedding_error(", 1)[0]
    assert before.rstrip().endswith(
        'Path(_ENDPOINT_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")'
    )
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_embedding_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' not in source
    assert 'logger.error(f"Failed to download {model_name}: {e}")' not in source
    assert source.count('logger.exception("Error downloading embedding model")') == 1
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in source

    download_start = source.index("    async def download_model(")
    download_end = source.index('    @router.get("/models/{model_name:path}/status")')
    download = source[download_start:download_end]
    assert 'raise HTTPException(503, "fastembed is not installed")' in download
    assert 'raise HTTPException(404, f"Unknown model: {model_name}")' in download
    assert '{"status": "already_downloaded", "model": model_name}' in download
    assert '{"status": "already_downloading", "model": model_name}' in download
    assert "        except HTTPException:\n            raise\n        except Exception:\n" in download
    assert download.count("except HTTPException:") == 1
    assert "except Exception as e:" not in download
    assert 'logger.exception("Error downloading embedding model")' in download
    assert 'return embedding_error("Download failed")' in download
    assert "_downloading.pop(model_name, None)" in download
    assert "str(e)" not in download
    assert "Download failed:" not in download
    refused_at = download.index("        except HTTPException:\n            raise\n")
    generic_at = download.index("        except Exception:\n")
    log_at = download.index('logger.exception("Error downloading embedding model")')
    err_at = download.index('return embedding_error("Download failed")')
    pop_at = download.index("_downloading.pop(model_name, None)")
    fastembed_at = download.index('raise HTTPException(503, "fastembed is not installed")')
    unknown_at = download.index('raise HTTPException(404, f"Unknown model: {model_name}")')
    assert fastembed_at < unknown_at < refused_at < generic_at < log_at < err_at < pop_at

    endpoint_start = source.index("    def set_endpoint(")
    endpoint_end = source.index('    @router.delete("/endpoint")')
    endpoint = source[endpoint_start:endpoint_end]
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in endpoint
    assert "except Exception as e:" in endpoint
    assert "embedding_error" not in endpoint
    assert "except HTTPException:" not in endpoint
    assert 'logger.exception("Error reaching embedding endpoint")' not in endpoint

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def embedding_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "personal_error" not in add
    assert "embedding_error" not in add

    remove_start = personal.index("    async def remove_directory_from_rag(")
    upload_start = personal.index("    async def upload_files_to_rag(")
    remove = personal[remove_start:upload_start]
    assert 'raise HTTPException(400, "Directory path is required")' in remove
    assert 'logger.warning(f"RAG removal failed for directory {directory}: {e}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert "except Exception as e:" in remove
    assert remove.count("except Exception as e:") == 2
    assert remove.count("except HTTPException:") == 1
    assert "personal_error" not in remove
    assert "embedding_error" not in remove
    assert 'logger.exception("Error removing directory from RAG")' not in remove

    delete_start = personal.index("    async def delete_file_from_rag(")
    delete_end = personal.index("\n    return router", delete_start)
    delete = personal[delete_start:delete_end]
    assert 'logger.warning(f"RAG removal failed for {filepath}: {e}")' in delete
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' in delete
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert "except Exception as e:" in delete
    assert "except HTTPException:" not in delete
    assert "personal_error" not in delete
    assert "embedding_error" not in delete
    assert 'logger.exception("Error deleting file from RAG")' not in delete

    upload = personal[upload_start:delete_start]
    assert 'logger.error(f"Failed to upload/index {upload.filename}: {e}")' in upload
    assert "personal_error" not in upload
    assert "embedding_error" not in upload

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def personal_error(" not in sessions
    assert "def embedding_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "session_error" not in sort
    assert "embedding_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def personal_error(" not in memory
    assert "def embedding_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("):memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "memory_error" not in importer
    assert "embedding_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def embedding_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("):gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "embedding_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def embedding_error(" not in research
    report = research[research.index("    async def research_report("):research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("):research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("):research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("):research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "research_error" not in report
    assert "embedding_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "research_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "research_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "research_error" not in peek
    assert "embedding_error" not in peek
    assert "except HTTPException:" not in peek

    admin = (_REPO / "static" / "js" / "admin.js").read_text(encoding="utf-8")
    assert "No settings UI: the embedding model" in admin
    assert "/api/embeddings" not in admin
    file_at = admin.index("/api/personal/file?filepath=")
    snippet = admin[file_at:file_at + 400]
    assert "e.detail || 'Failed'" in snippet
    assert "e.error" not in snippet

    cookbook = (_REPO / "static" / "js" / "cookbookDownload.js").read_text(encoding="utf-8")
    assert "await fetch('/api/model/download'" in cookbook
    assert "data.error" in cookbook
    assert "/api/embeddings" not in cookbook
    assert "embedding_error" not in cookbook
