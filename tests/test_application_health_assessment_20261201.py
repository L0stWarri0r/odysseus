"""DELETE /api/personal/file must not return deletion exception text.

A failed deletion is HTTP 500 {"error": "Failed to delete file"}.
The exception is logged and is not returned. An HTTPException from the
manager is still passed through. A best-effort RAG deletion failure, a
missing RAG manager, and a successful deletion stay as they were.
Adding a directory and removing a directory still leak. Session
auto-sort, memory import, gallery replace, and the research routes
still leak. Clients were not changed.
"""
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261201.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import routes.personal_routes as personal_routes
from routes.personal_routes import setup_personal_routes

_DELETE_SECRET = "DELETE_SECRET personal file token=do-not-return"
_FIXED_ERROR = "Failed to delete file"
_LOG = "Error deleting file from RAG"
_RAG_WARN = "RAG removal failed for"
_REFUSED = "Delete refused"
_UNAUTH = "Not authenticated"
_FILEPATH = "/tmp/notes-file.txt"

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


def _delete(
    monkeypatch,
    *,
    filepath=_FILEPATH,
    username="alice",
    rag="sentinel",
    manager_side_effect=None,
    rag_side_effect=None,
    chunks=2,
    omit_filepath=False,
):
    if rag == "sentinel":
        rag = MagicMock()
    getter = MagicMock(return_value=rag)
    monkeypatch.setattr(personal_routes, "get_rag_manager", getter)
    remover = MagicMock()
    monkeypatch.setattr(personal_routes.os, "remove", remover)
    if rag is not None:
        rag.delete_by_source.return_value = chunks
        if rag_side_effect is not None:
            rag.delete_by_source.side_effect = rag_side_effect
    _manager.exclude_file.reset_mock(side_effect=True)
    _manager.exclude_file.side_effect = manager_side_effect
    params = None if omit_filepath else {"filepath": filepath}
    resp = _client(username).delete("/api/personal/file", params=params)
    return resp, getter, rag, remover


def _assert_no_secret(resp):
    assert _DELETE_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Failed to delete file:" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def test_delete_runtime_error_is_500_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(
        monkeypatch,
        manager_side_effect=RuntimeError(_DELETE_SECRET),
    )

    _assert_fixed(resp)
    _manager.exclude_file.assert_called_once_with(_FILEPATH)
    getter.assert_called_once()
    rag.delete_by_source.assert_called_once_with(_FILEPATH)
    remover.assert_not_called()
    assert _LOG in caplog.text
    assert _DELETE_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert "Failed to delete file:" not in caplog.text


def test_delete_http_exception_is_reraised(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(
        monkeypatch,
        manager_side_effect=HTTPException(status_code=409, detail=_REFUSED),
    )

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    _manager.exclude_file.assert_called_once_with(_FILEPATH)
    getter.assert_called_once()
    rag.delete_by_source.assert_called_once_with(_FILEPATH)
    remover.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _DELETE_SECRET not in caplog.text
    assert _DELETE_SECRET not in resp.text


def test_rag_delete_failure_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.WARNING, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(
        monkeypatch,
        rag_side_effect=RuntimeError(_DELETE_SECRET),
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["removed_chunks"] == 0
    assert body["deleted_from_disk"] is False
    assert "error" not in body
    assert _DELETE_SECRET not in resp.text
    _manager.exclude_file.assert_called_once_with(_FILEPATH)
    getter.assert_called_once()
    rag.delete_by_source.assert_called_once_with(_FILEPATH)
    remover.assert_not_called()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        _RAG_WARN in message and _DELETE_SECRET in message and "directory" not in message
        for message in warnings
    )
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _FIXED_ERROR not in resp.text


def test_missing_rag_manager_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(monkeypatch, rag=None)

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["removed_chunks"] == 0
    assert body["deleted_from_disk"] is False
    assert "error" not in body
    assert rag is None
    _manager.exclude_file.assert_called_once_with(_FILEPATH)
    getter.assert_called_once()
    remover.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_successful_delete_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(monkeypatch)

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["removed_chunks"] == 2
    assert body["deleted_from_disk"] is False
    assert "error" not in body
    _manager.exclude_file.assert_called_once_with(_FILEPATH)
    getter.assert_called_once()
    rag.delete_by_source.assert_called_once_with(_FILEPATH)
    remover.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_missing_filepath_query_stays_422(monkeypatch):
    resp, getter, rag, remover = _delete(monkeypatch, omit_filepath=True)

    assert resp.status_code == 422
    _manager.exclude_file.assert_not_called()
    getter.assert_not_called()
    rag.delete_by_source.assert_not_called()
    remover.assert_not_called()
    assert _DELETE_SECRET not in resp.text


def test_anonymous_caller_is_401(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.personal_routes")

    resp, getter, rag, remover = _delete(monkeypatch, username=None)

    assert resp.status_code == 401
    assert resp.json()["detail"] == _UNAUTH
    assert "error" not in resp.json()
    _manager.exclude_file.assert_not_called()
    getter.assert_not_called()
    rag.delete_by_source.assert_not_called()
    remover.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_delete_file_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def personal_error(") == 1
    assert source.count('personal_error("Failed to delete file")') == 1
    assert source.count('personal_error("Failed to remove directory")') == 0
    assert source.count('personal_error("Failed to add directory")') == 0
    assert source.index("def _unique_personal_upload_path(") < source.index("def personal_error(")
    assert source.index("def personal_error(") < source.index("def setup_personal_routes(")
    before = source.split("def personal_error(", 1)[0]
    assert before.rstrip().endswith("return file_path, filename, safe_name")
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_personal_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' not in source
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' not in source
    assert source.count('logger.exception("Error deleting file from RAG")') == 1
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in source
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in source
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in source
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in source
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source
    assert "def embedding_error(" not in source

    add_start = source.index("    async def add_directory_to_rag(")
    add_end = source.index("    async def remove_directory_from_rag(")
    add = source[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "personal_error" not in add
    assert "session_error" not in add

    remove_start = source.index("    async def remove_directory_from_rag(")
    upload_start = source.index("    async def upload_files_to_rag(")
    remove = source[remove_start:upload_start]
    assert 'raise HTTPException(400, "Directory path is required")' in remove
    assert 'logger.warning(f"RAG removal failed for directory {directory}: {e}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert "except Exception as e:" in remove
    assert remove.count("except Exception as e:") == 2
    assert remove.count("except HTTPException:") == 1
    assert "personal_error" not in remove
    assert 'logger.exception("Error removing directory from RAG")' not in remove

    delete_start = source.index("    async def delete_file_from_rag(")
    delete_end = source.index("\n    return router", delete_start)
    delete = source[delete_start:delete_end]
    assert 'logger.warning(f"RAG removal failed for {filepath}: {e}")' in delete
    warning = [line for line in delete.splitlines() if "RAG removal failed for" in line]
    assert len(warning) == 1
    assert "directory" not in warning[0]
    assert "        except HTTPException:\n            raise\n" in delete
    assert delete.count("except HTTPException:") == 1
    assert delete.count("except Exception as e:") == 1
    assert delete.count("        except Exception:\n") == 1
    assert 'logger.exception("Error deleting file from RAG")' in delete
    assert 'return personal_error("Failed to delete file")' in delete
    assert "str(e)" not in delete
    assert "Failed to delete file:" not in delete
    inner_at = delete.index("                except Exception as e:")
    refused_at = delete.index("        except HTTPException:\n            raise\n")
    generic_at = delete.index("        except Exception:\n")
    log_at = delete.index('logger.exception("Error deleting file from RAG")')
    err_at = delete.index('return personal_error("Failed to delete file")')
    assert inner_at < refused_at < generic_at < log_at < err_at

    upload = source[upload_start:delete_start]
    assert 'logger.error(f"Failed to upload/index {upload.filename}: {e}")' in upload
    assert "personal_error" not in upload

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
    assert "def embedding_error(" not in embedding
    assert "def session_error(" not in embedding

    admin = (_REPO / "static" / "js" / "admin.js").read_text(encoding="utf-8")
    file_at = admin.index("/api/personal/file?filepath=")
    snippet = admin[file_at:file_at + 400]
    assert "e.detail || 'Failed'" in snippet
    assert "e.error" not in snippet
    assert "personal_error" not in admin

    rag_js = (_REPO / "static" / "js" / "rag.js").read_text(encoding="utf-8")
    delete_fn = rag_js[rag_js.index("async function _deleteFile"):rag_js.index("export async function uploadRagFiles")]
    assert "if (!res.ok) throw new Error(await res.text());" in delete_fn
    assert "alert('Failed to delete file: ' + e.message);" in delete_fn
    assert "e.error ||" not in delete_fn
    assert "data.error" not in delete_fn
    assert "personal_error" not in rag_js
