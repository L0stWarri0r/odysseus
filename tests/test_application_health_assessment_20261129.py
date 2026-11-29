"""POST /api/personal/add_directory must not return indexer exception text.

A failed index is HTTP 500 {"error": "Failed to add directory"}.
The exception is logged and is not returned. An HTTPException from the
indexer is still passed through. A failed index result, a missing RAG
manager, a path outside the personal root, a missing path, and a file
stay as they were. Removing a directory still leaks. Session auto-sort,
memory import, gallery replace, and the research routes still leak.
Clients were not changed.
"""
import logging
import os
import uuid
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261129.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import routes.personal_routes as personal_routes
from core.constants import PERSONAL_DIR
from routes.personal_routes import setup_personal_routes

_ADD_SECRET = "ADD_SECRET personal directory token=do-not-return"
_FIXED_ERROR = "Failed to add directory"
_LOG = "Error adding directory to RAG"
_REFUSED = "Add refused"
_INDEX_REFUSED = "Index refused"
_OUTSIDE = "Directory must be inside personal documents"
_NOT_A_DIR = "Path is not a directory:"
_NOT_FOUND = "Directory not found: "
_RAG_DOWN = "RAG system is not available"
_UNAUTH = "Not authenticated"

_ALLOWED = Path(os.path.realpath(PERSONAL_DIR))
_ALLOWED.mkdir(parents=True, exist_ok=True)
_DIR = _ALLOWED / "health-20261129"
_DIR.mkdir(exist_ok=True)
_RESOLVED = os.path.realpath(str(_DIR))
_FILE = _ALLOWED / "health-20261129-not-a-dir.txt"
_FILE.write_text("not a directory", encoding="utf-8")
_MISSING = str(_ALLOWED / f"missing-health-20261129-{uuid.uuid4().hex}")

_manager = MagicMock()
_router = setup_personal_routes(_manager, MagicMock(), True)


def _client(username):
    app = FastAPI()
    auth = MagicMock()
    auth.is_configured = True
    auth.is_admin.return_value = True
    app.state.auth_manager = auth

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _post(monkeypatch, *, directory, username="alice", rag="sentinel", index_side_effect=None, index_return=None):
    if rag == "sentinel":
        rag = MagicMock()
    getter = MagicMock(return_value=rag)
    monkeypatch.setattr(personal_routes, "get_rag_manager", getter)
    if rag is not None and index_side_effect is not None:
        rag.index_personal_documents.side_effect = index_side_effect
    if rag is not None and index_return is not None:
        rag.index_personal_documents.return_value = index_return
    _manager.add_directory.reset_mock()
    resp = _client(username).post("/api/personal/add_directory", json={"directory": directory})
    return resp, getter, rag


def _assert_no_secret(resp):
    assert _ADD_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Failed to add directory:" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def test_index_runtime_error_is_500_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag = _post(
        monkeypatch,
        directory=_RESOLVED,
        index_side_effect=RuntimeError(_ADD_SECRET),
    )

    _assert_fixed(resp)
    getter.assert_called_once()
    rag.index_personal_documents.assert_called_once_with(_RESOLVED, owner="alice")
    _manager.add_directory.assert_not_called()
    assert _LOG in caplog.text
    assert _ADD_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert "Failed to add directory:" not in caplog.text


def test_index_http_exception_is_reraised(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag = _post(
        monkeypatch,
        directory=_RESOLVED,
        index_side_effect=HTTPException(status_code=409, detail=_REFUSED),
    )

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    getter.assert_called_once()
    rag.index_personal_documents.assert_called_once_with(_RESOLVED, owner="alice")
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _ADD_SECRET not in caplog.text
    assert _ADD_SECRET not in resp.text


def test_failed_index_result_stays_the_existing_detail(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag = _post(
        monkeypatch,
        directory=_RESOLVED,
        index_return={"success": False, "message": _INDEX_REFUSED},
    )

    assert resp.status_code == 500
    assert resp.json()["detail"] == _INDEX_REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    getter.assert_called_once()
    rag.index_personal_documents.assert_called_once_with(_RESOLVED, owner="alice")
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _ADD_SECRET not in resp.text


def test_missing_rag_manager_is_503(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag = _post(monkeypatch, directory=_RESOLVED, rag=None)

    assert resp.status_code == 503
    assert resp.json()["detail"] == _RAG_DOWN
    assert "error" not in resp.json()
    getter.assert_called_once()
    assert rag is None
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_path_outside_personal_dir_is_403(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, _rag = _post(monkeypatch, directory="/etc")

    assert resp.status_code == 403
    assert resp.json()["detail"] == _OUTSIDE
    assert "error" not in resp.json()
    getter.assert_not_called()
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_missing_directory_is_404(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")
    assert not os.path.exists(_MISSING)

    resp, getter, _rag = _post(monkeypatch, directory=_MISSING)

    resolved = os.path.realpath(_MISSING)
    assert resp.status_code == 404
    assert resp.json()["detail"] == f"{_NOT_FOUND}{resolved}"
    assert "error" not in resp.json()
    getter.assert_not_called()
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_file_path_is_400(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, _rag = _post(monkeypatch, directory=str(_FILE))

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith(_NOT_A_DIR)
    assert "error" not in resp.json()
    getter.assert_not_called()
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_successful_index_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag = _post(
        monkeypatch,
        directory=_RESOLVED,
        index_return={"success": True, "indexed_count": 3, "failed_count": 0},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["indexed_count"] == 3
    assert body["failed_count"] == 0
    assert body["directory"] == _RESOLVED
    assert "error" not in body
    getter.assert_called_once()
    rag.index_personal_documents.assert_called_once_with(_RESOLVED, owner="alice")
    _manager.add_directory.assert_called_once_with(_RESOLVED, index=False)
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_anonymous_caller_is_401(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, _rag = _post(monkeypatch, directory=_RESOLVED, username=None)

    assert resp.status_code == 401
    assert resp.json()["detail"] == _UNAUTH
    assert "error" not in resp.json()
    getter.assert_not_called()
    _manager.add_directory.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_empty_directory_stays_422(monkeypatch):
    resp, getter, _rag = _post(monkeypatch, directory="")

    assert resp.status_code == 422
    getter.assert_not_called()
    _manager.add_directory.assert_not_called()
    assert _ADD_SECRET not in resp.text


def test_add_directory_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def personal_error(") == 1
    assert source.count('personal_error("Failed to add directory")') == 1
    assert source.index("def _unique_personal_upload_path(") < source.index("def personal_error(")
    assert source.index("def personal_error(") < source.index("def setup_personal_routes(")
    before = source.split("def personal_error(", 1)[0]
    assert before.rstrip().endswith("return file_path, filename, safe_name")
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_personal_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' not in source
    assert 'logger.error(f"Error adding directory to RAG: {e}")' not in source
    assert source.count('logger.exception("Error adding directory to RAG")') == 1
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source

    handler_start = source.index("    async def add_directory_to_rag(")
    handler_end = source.index("    async def remove_directory_from_rag(")
    handler = source[handler_start:handler_end]
    assert 'raise HTTPException(404, f"Directory not found: {directory}")' in handler
    assert 'raise HTTPException(400, f"Path is not a directory: {directory}")' in handler
    assert 'raise HTTPException(500, result.get("message", "Failed to index directory"))' in handler
    assert 'raise HTTPException(503, "RAG system is not available")' in handler
    assert "index_personal_documents(directory, owner=owner)" in handler
    assert handler.count("except HTTPException:") == 1
    assert "        except HTTPException:\n            raise\n" in handler
    assert "except Exception as e:" not in handler
    assert handler.count("        except Exception:\n") == 1
    assert 'logger.exception("Error adding directory to RAG")' in handler
    assert 'return personal_error("Failed to add directory")' in handler
    assert "str(e)" not in handler
    refused_at = handler.index("        except HTTPException:\n            raise\n")
    generic_at = handler.index("        except Exception:\n")
    log_at = handler.index('logger.exception("Error adding directory to RAG")')
    err_at = handler.index('return personal_error("Failed to add directory")')
    assert refused_at < generic_at < log_at < err_at

    remove_start = source.index("    async def remove_directory_from_rag(")
    upload_start = source.index("    async def upload_files_to_rag(")
    remove = source[remove_start:upload_start]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert "except Exception as e:" in remove
    assert "personal_error" not in remove

    delete_start = source.index("    async def delete_file_from_rag(")
    delete = source[delete_start:]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert "except Exception as e:" in delete
    assert "personal_error" not in delete

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def personal_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "session_error" not in sort
    assert "personal_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def personal_error(" not in memory
    assert "def session_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("):memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "memory_error" not in importer
    assert "session_error" not in importer
    assert "personal_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def personal_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("):gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "personal_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def personal_error(" not in research
    report = research[research.index("    async def research_report("):research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("):research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("):research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("):research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "research_error" not in report
    assert "personal_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "research_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "research_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "research_error" not in peek
    assert "personal_error" not in peek
    assert "except HTTPException:" not in peek

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in embedding
    assert "def personal_error(" not in embedding
    assert "def session_error(" not in embedding

    admin = (_REPO / "static" / "js" / "admin.js").read_text(encoding="utf-8")
    add_at = admin.index("/api/personal/add_directory")
    snippet = admin[add_at:add_at + 500]
    assert "data.detail || data.message || 'Failed'" in snippet
    assert "data.error" not in snippet
    assert "personal_error" not in admin

    slash = (_REPO / "static" / "js" / "slashCommands.js").read_text(encoding="utf-8")
    rag_add = slash[slash.index("async function _cmdRagAdd"):slash.index("async function _cmdRagRemove")]
    assert "JSON.stringify({ directory: dir })" in rag_add
    assert "slashReply('Failed to add directory')" in rag_add
    assert "data.error" not in rag_add
    assert "personal_error" not in rag_add
