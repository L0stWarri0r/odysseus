"""POST /api/embeddings/endpoint must not return exception text.

A failed probe is HTTP 400 {"error": "Endpoint unreachable"}.
The exception is logged and is not returned. An HTTPException from the
probe is still passed through. A blank URL, a missing URL, a rejected
URL, and a successful save stay as they were. Downloading an embedding
model still leaks. Personal file delete, directory add/remove, session
auto-sort, memory import, gallery replace, and the research routes
still leak. Clients were not changed.
"""
import logging
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261209.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import httpx

import routes.embedding_routes as embedding_routes
from routes.embedding_routes import setup_embedding_routes

_ENDPOINT_SECRET = "ENDPOINT_SECRET embedding url token=do-not-return"
_FIXED_ERROR = "Endpoint unreachable"
_LOG = "Error reaching embedding endpoint"
_REFUSED = "Endpoint refused"
_ADMIN_ONLY = "Admin only"
_URL = "http://127.0.0.1:9/v1/embeddings"
_MODEL = "acme-embed"
_PATH = "/api/embeddings/endpoint"

_router = setup_embedding_routes()


@pytest.fixture
def saved_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        embedding_routes,
        "_save_custom_endpoint",
        lambda data: calls.append(data),
    )
    return calls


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


def _post(username="alice", *, is_admin=True, data=None):
    if data is None:
        data = {"url": _URL}
    return _client(username, is_admin=is_admin).post(_PATH, data=data)


def _assert_no_secret(resp):
    assert _ENDPOINT_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Endpoint unreachable:" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 400
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def _restore_embed_env(before_url, before_model):
    if before_url is None:
        os.environ.pop("EMBEDDING_URL", None)
    else:
        os.environ["EMBEDDING_URL"] = before_url
    if before_model is None:
        os.environ.pop("EMBEDDING_MODEL", None)
    else:
        os.environ["EMBEDDING_MODEL"] = before_model


def test_endpoint_runtime_error_is_400_and_hides_the_secret(caplog, monkeypatch, saved_calls):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    seen = []

    def _boom(url, json=None, timeout=None):
        seen.append(url)
        raise RuntimeError(_ENDPOINT_SECRET)

    monkeypatch.setattr(httpx, "post", _boom)
    before_url = os.environ.get("EMBEDDING_URL")
    before_model = os.environ.get("EMBEDDING_MODEL")
    try:
        resp = _post()

        _assert_fixed(resp)
        assert seen == [_URL]
        assert saved_calls == []
        assert os.environ.get("EMBEDDING_URL") == before_url
        assert os.environ.get("EMBEDDING_MODEL") == before_model
        assert _LOG in caplog.text
        assert _ENDPOINT_SECRET in caplog.text
        assert _FIXED_ERROR not in caplog.text
        assert "Endpoint unreachable:" not in caplog.text
    finally:
        _restore_embed_env(before_url, before_model)


def test_endpoint_http_exception_is_reraised(caplog, monkeypatch, saved_calls):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    seen = []

    def _refused(url, json=None, timeout=None):
        seen.append(url)
        raise HTTPException(status_code=409, detail=_REFUSED)

    monkeypatch.setattr(httpx, "post", _refused)
    before_url = os.environ.get("EMBEDDING_URL")
    before_model = os.environ.get("EMBEDDING_MODEL")
    try:
        resp = _post()

        assert resp.status_code == 409
        assert resp.json()["detail"] == _REFUSED
        assert "error" not in resp.json()
        assert _FIXED_ERROR not in resp.text
        assert seen == [_URL]
        assert saved_calls == []
        assert os.environ.get("EMBEDDING_URL") == before_url
        assert _LOG not in caplog.text
        assert _FIXED_ERROR not in caplog.text
        assert _ENDPOINT_SECRET not in caplog.text
        assert _ENDPOINT_SECRET not in resp.text
    finally:
        _restore_embed_env(before_url, before_model)


def test_blank_url_stays_400(monkeypatch, saved_calls):
    seen = []

    def _post_probe(url, json=None, timeout=None):
        seen.append(url)
        raise AssertionError("probe must not run")

    monkeypatch.setattr(httpx, "post", _post_probe)
    resp = _post(data={"url": "   "})

    assert resp.status_code == 400
    assert resp.json()["detail"] == "URL is required"
    assert "error" not in resp.json()
    assert seen == []
    assert saved_calls == []
    assert _ENDPOINT_SECRET not in resp.text


def test_omitted_url_stays_422(monkeypatch, saved_calls):
    seen = []

    def _post_probe(url, json=None, timeout=None):
        seen.append(url)
        raise AssertionError("probe must not run")

    monkeypatch.setattr(httpx, "post", _post_probe)
    resp = _post(data={"model": _MODEL})

    assert resp.status_code == 422
    assert "error" not in resp.json()
    assert seen == []
    assert saved_calls == []
    assert _ENDPOINT_SECRET not in resp.text


def test_rejected_url_stays_400(monkeypatch, saved_calls):
    seen = []

    def _post_probe(url, json=None, timeout=None):
        seen.append(url)
        raise AssertionError("probe must not run")

    monkeypatch.setattr(httpx, "post", _post_probe)
    resp = _post(data={"url": "file:///tmp/embed"})

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith("Rejected endpoint URL:")
    assert "error" not in resp.json()
    assert seen == []
    assert saved_calls == []
    assert _ENDPOINT_SECRET not in resp.text


def test_successful_endpoint_stays_200(caplog, monkeypatch, saved_calls):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    seen = []

    def _ok(url, json=None, timeout=None):
        seen.append((url, json, timeout))
        return MagicMock()

    monkeypatch.setattr(httpx, "post", _ok)
    before_url = os.environ.get("EMBEDDING_URL")
    before_model = os.environ.get("EMBEDDING_MODEL")
    import src.rag_singleton as rag_singleton
    before_instance = rag_singleton.rag_instance
    before_attempt = rag_singleton._last_attempt
    try:
        resp = _post(data={"url": _URL, "model": _MODEL})

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["url"] == _URL
        assert body["model"] == _MODEL
        assert "error" not in body
        assert seen == [(_URL, {"input": ["test"], "model": _MODEL}, 10)]
        assert saved_calls == [{"url": _URL, "model": _MODEL}]
        assert os.environ.get("EMBEDDING_URL") == _URL
        assert os.environ.get("EMBEDDING_MODEL") == _MODEL
        assert rag_singleton.rag_instance is None
        assert rag_singleton._last_attempt == 0
        assert _LOG not in caplog.text
        assert _FIXED_ERROR not in resp.text
        _assert_no_secret(resp)
    finally:
        _restore_embed_env(before_url, before_model)
        rag_singleton.rag_instance = before_instance
        rag_singleton._last_attempt = before_attempt


def test_anonymous_caller_is_403(caplog, monkeypatch, saved_calls):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    seen = []

    def _post_probe(url, json=None, timeout=None):
        seen.append(url)
        raise AssertionError("probe must not run")

    monkeypatch.setattr(httpx, "post", _post_probe)
    resp = _post(username=None)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert seen == []
    assert saved_calls == []
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_non_admin_caller_is_403(caplog, monkeypatch, saved_calls):
    caplog.set_level(logging.ERROR, logger="routes.embedding_routes")
    seen = []

    def _post_probe(url, json=None, timeout=None):
        seen.append(url)
        raise AssertionError("probe must not run")

    monkeypatch.setattr(httpx, "post", _post_probe)
    resp = _post(is_admin=False)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert seen == []
    assert saved_calls == []
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_endpoint_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def embedding_error(") == 1
    assert source.count('embedding_error("Endpoint unreachable", status_code=400)') == 1
    assert source.count('embedding_error("Download failed")') == 0
    assert "def personal_error(" not in source
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source
    assert "def wipe_error(" not in source
    assert source.index("def _save_custom_endpoint(") < source.index("def embedding_error(")
    assert source.index("def embedding_error(") < source.index("def setup_embedding_routes(")
    before = source.split("def embedding_error(", 1)[0]
    assert before.rstrip().endswith(
        'Path(_ENDPOINT_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")'
    )
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_embedding_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' not in source
    assert source.count('logger.exception("Error reaching embedding endpoint")') == 1
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in source
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in source

    endpoint_start = source.index("    def set_endpoint(")
    endpoint_end = source.index('    @router.delete("/endpoint")')
    endpoint = source[endpoint_start:endpoint_end]
    assert 'raise HTTPException(400, "URL is required")' in endpoint
    assert 'raise HTTPException(400, f"Rejected endpoint URL: {reason}")' in endpoint
    assert "        except HTTPException:\n            raise\n        except Exception:\n" in endpoint
    assert endpoint.count("except HTTPException:") == 1
    assert "except Exception as e:" not in endpoint
    assert 'logger.exception("Error reaching embedding endpoint")' in endpoint
    assert 'return embedding_error("Endpoint unreachable", status_code=400)' in endpoint
    assert "str(e)" not in endpoint
    assert "Endpoint unreachable:" not in endpoint
    refused_at = endpoint.index("        except HTTPException:\n            raise\n")
    generic_at = endpoint.index("        except Exception:\n")
    log_at = endpoint.index('logger.exception("Error reaching embedding endpoint")')
    err_at = endpoint.index('return embedding_error("Endpoint unreachable", status_code=400)')
    required_at = endpoint.index('raise HTTPException(400, "URL is required")')
    rejected_at = endpoint.index('raise HTTPException(400, f"Rejected endpoint URL: {reason}")')
    assert required_at < rejected_at < refused_at < generic_at < log_at < err_at

    download_start = source.index("    async def download_model(")
    download_end = source.index('    @router.get("/models/{model_name:path}/status")')
    download = source[download_start:download_end]
    assert 'raise HTTPException(503, "fastembed is not installed")' in download
    assert 'raise HTTPException(404, f"Unknown model: {model_name}")' in download
    assert '{"status": "already_downloaded", "model": model_name}' in download
    assert '{"status": "already_downloading", "model": model_name}' in download
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "embedding_error" not in download
    assert "personal_error" not in download
    assert "except HTTPException:" not in download
    assert 'logger.exception("Error downloading embedding model")' not in download
    assert "_downloading.pop(model_name, None)" in download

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

    wipe = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert 'logger.exception(f"Wipe {kind} failed")' in wipe
    assert "def wipe_error(" not in wipe
    assert "embedding_error" not in wipe
    assert "personal_error" not in wipe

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
