"""DELETE /api/admin/wipe/{kind} must not return exception text.

A failed notes wipe is HTTP 500 {"error": "Wipe failed"}.
The exception is logged and is not returned. An HTTPException from the
query is still passed through. An unknown kind and a successful notes
wipe stay as they were. Embedding endpoint and download, personal file
delete, directory add/remove, session auto-sort, memory import, gallery
replace, and the research routes still leak. Clients were not changed.
"""
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261210.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import routes.admin_wipe_routes as admin_wipe_routes
from routes.admin_wipe_routes import setup_admin_wipe_routes

_WIPE_SECRET = "WIPE_SECRET admin kind token=do-not-return"
_FIXED_ERROR = "Wipe failed"
_LOG = "Wipe notes failed"
_REFUSED = "Wipe refused"
_ADMIN_ONLY = "Admin only"
_KIND = "notes"
_UNKNOWN = "nope"
_PATH = "/api/admin/wipe/notes"
_UNKNOWN_PATH = "/api/admin/wipe/nope"

_session_manager = MagicMock()
_router = setup_admin_wipe_routes(_session_manager)


class _FakeQuery:
    def __init__(self, count_value):
        self._count = count_value

    def count(self):
        return self._count

    def delete(self):
        return self._count


class _FakeDB:
    def __init__(self, mode):
        self.mode = mode
        self.query_calls = 0
        self.commit_calls = 0
        self.rollback_calls = 0
        self.close_calls = 0

    def query(self, model):
        self.query_calls += 1
        if self.mode == "boom":
            raise RuntimeError(_WIPE_SECRET)
        if self.mode == "refuse":
            raise HTTPException(status_code=409, detail=_REFUSED)
        return _FakeQuery(4)

    def commit(self):
        self.commit_calls += 1

    def rollback(self):
        self.rollback_calls += 1

    def close(self):
        self.close_calls += 1


def _patch_db(monkeypatch, mode):
    db = _FakeDB(mode)
    calls = {"n": 0}

    def _factory():
        calls["n"] += 1
        return db

    monkeypatch.setattr(admin_wipe_routes, "SessionLocal", _factory)
    return db, calls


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


def _delete(path=_PATH, username="alice", *, is_admin=True):
    return _client(username, is_admin=is_admin).delete(path)


def _assert_no_secret(resp):
    assert _WIPE_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Wipe failed:" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def test_wipe_runtime_error_is_500_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "boom")

    resp = _delete()

    _assert_fixed(resp)
    assert calls["n"] == 1
    assert db.query_calls == 1
    assert db.rollback_calls == 1
    assert db.close_calls == 1
    assert db.commit_calls == 0
    assert _LOG in caplog.text
    assert _WIPE_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert "Wipe failed:" not in caplog.text
    assert _session_manager.mock_calls == []


def test_wipe_http_exception_is_reraised(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "refuse")

    resp = _delete()

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    assert calls["n"] == 1
    assert db.query_calls == 1
    assert db.rollback_calls == 0
    assert db.close_calls == 1
    assert db.commit_calls == 0
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _WIPE_SECRET not in caplog.text
    assert _WIPE_SECRET not in resp.text
    assert _session_manager.mock_calls == []


def test_unknown_kind_stays_400(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "success")

    resp = _delete(_UNKNOWN_PATH)

    assert resp.status_code == 400
    assert resp.json()["detail"] == f"Unknown wipe kind: {_UNKNOWN!r}"
    assert "error" not in resp.json()
    assert calls["n"] == 1
    assert db.query_calls == 0
    assert db.rollback_calls == 0
    assert db.close_calls == 1
    assert db.commit_calls == 0
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    assert _WIPE_SECRET not in resp.text
    assert _session_manager.mock_calls == []


def test_successful_notes_wipe_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "success")

    resp = _delete()

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "deleted"
    assert body["kind"] == _KIND
    assert body["count"] == 4
    assert "error" not in body
    assert calls["n"] == 1
    assert db.commit_calls == 1
    assert db.rollback_calls == 0
    assert db.close_calls == 1
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)
    assert _session_manager.mock_calls == []


def test_anonymous_caller_is_403(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "boom")

    resp = _delete(username=None)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert calls["n"] == 0
    assert db.query_calls == 0
    assert db.rollback_calls == 0
    assert db.close_calls == 0
    assert db.commit_calls == 0
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_non_admin_caller_is_403(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.admin_wipe_routes")
    db, calls = _patch_db(monkeypatch, "boom")

    resp = _delete(is_admin=False)

    assert resp.status_code == 403
    assert resp.json()["detail"] == _ADMIN_ONLY
    assert "error" not in resp.json()
    assert calls["n"] == 0
    assert db.query_calls == 0
    assert db.rollback_calls == 0
    assert db.close_calls == 0
    assert db.commit_calls == 0
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_wipe_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def wipe_error(") == 1
    assert source.count('wipe_error("Wipe failed")') == 1
    assert source.count("def embedding_error(") == 0
    assert source.count("def personal_error(") == 0
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source
    assert "def skill_error(" not in source
    assert source.index("def _rmtree_quiet(") < source.index("def wipe_error(")
    assert source.index("def wipe_error(") < source.index("def setup_admin_wipe_routes(")
    before = source.split("def wipe_error(", 1)[0]
    assert before.rstrip().endswith(
        'logger.warning(f"Could not remove {path}: {e}")'
    )
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_admin_wipe_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' not in source
    assert "Wipe {kind} failed:" not in source
    assert source.count('logger.exception(f"Wipe {kind} failed")') == 1
    assert source.count("except HTTPException:") == 1
    assert 'wipe_error("Wipe failed", status_code=' not in source

    wipe_start = source.index("    def wipe(")
    wipe = source[wipe_start:]
    assert 'raise HTTPException(400, f"Unknown wipe kind: {kind!r}")' in wipe
    assert "        except HTTPException:\n            raise\n        except Exception:\n" in wipe
    assert wipe.count("except HTTPException:") == 1
    tail = wipe[wipe.index('raise HTTPException(400, f"Unknown wipe kind: {kind!r}")'):]
    assert "except Exception as e:" not in tail
    assert "str(e)" not in tail
    unknown_at = tail.index('raise HTTPException(400, f"Unknown wipe kind: {kind!r}")')
    refused_at = tail.index("        except HTTPException:\n            raise\n")
    generic_at = tail.index("        except Exception:\n")
    rollback_at = tail.index("db.rollback()")
    log_at = tail.index('logger.exception(f"Wipe {kind} failed")')
    err_at = tail.index('return wipe_error("Wipe failed")')
    close_at = tail.index("db.close()")
    assert unknown_at < refused_at < generic_at < rollback_at < log_at < err_at < close_at
    assert "finally:" in tail[err_at:close_at]

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert "def wipe_error(" not in embedding
    assert "def personal_error(" not in embedding
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in embedding
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in embedding
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in embedding

    endpoint_start = embedding.index("    def set_endpoint(")
    endpoint_end = embedding.index('    @router.delete("/endpoint")')
    endpoint = embedding[endpoint_start:endpoint_end]
    assert 'raise HTTPException(400, "URL is required")' in endpoint
    assert 'raise HTTPException(400, f"Rejected endpoint URL: {reason}")' in endpoint
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in endpoint
    assert "except Exception as e:" in endpoint
    assert "except HTTPException:" not in endpoint
    assert "embedding_error" not in endpoint
    assert "wipe_error" not in endpoint
    assert 'logger.exception("Error reaching embedding endpoint")' not in endpoint

    download_start = embedding.index("    async def download_model(")
    download_end = embedding.index('    @router.get("/models/{model_name:path}/status")')
    download = embedding[download_start:download_end]
    assert 'raise HTTPException(503, "fastembed is not installed")' in download
    assert 'raise HTTPException(404, f"Unknown model: {model_name}")' in download
    assert '{"status": "already_downloaded", "model": model_name}' in download
    assert '{"status": "already_downloading", "model": model_name}' in download
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "embedding_error" not in download
    assert "wipe_error" not in download
    assert "except HTTPException:" not in download
    assert 'logger.exception("Error downloading embedding model")' not in download
    assert "_downloading.pop(model_name, None)" in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def embedding_error(" not in personal
    assert "def wipe_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "personal_error" not in add
    assert "wipe_error" not in add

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
    assert "wipe_error" not in remove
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
    assert "wipe_error" not in delete
    assert 'logger.exception("Error deleting file from RAG")' not in delete

    upload = personal[upload_start:delete_start]
    assert 'logger.error(f"Failed to upload/index {upload.filename}: {e}")' in upload
    assert "personal_error" not in upload
    assert "wipe_error" not in upload

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def personal_error(" not in sessions
    assert "def wipe_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "session_error" not in sort
    assert "wipe_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def personal_error(" not in memory
    assert "def wipe_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("):memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "memory_error" not in importer
    assert "wipe_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def wipe_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("):gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "wipe_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def wipe_error(" not in research
    report = research[research.index("    async def research_report("):research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("):research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("):research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("):research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "research_error" not in report
    assert "wipe_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "research_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "research_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "research_error" not in peek
    assert "wipe_error" not in peek
    assert "except HTTPException:" not in peek

    skills = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in skills
    assert "def wipe_error(" not in skills
    saver = skills[skills.index("    async def save_skill_markdown("):skills.index("    async def update_skill(")]
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' in saver
    assert "except Exception as e:" in saver
    assert "except HTTPException:" not in saver
    assert "skill_error" not in saver
    assert "wipe_error" not in saver

    admin = (_REPO / "static" / "js" / "admin.js").read_text(encoding="utf-8")
    assert "No settings UI: the embedding model" in admin
    assert "/api/embeddings" not in admin
    assert "POSTs to /api/admin/wipe/{kind}" in admin
    wipe_at = admin.index("/api/admin/wipe/${kind}")
    snippet = admin[wipe_at:wipe_at + 500]
    assert "method: 'DELETE'" in snippet
    assert "data.detail || 'Failed'" in snippet
    assert "data.error" not in snippet

    cookbook = (_REPO / "static" / "js" / "cookbookDownload.js").read_text(encoding="utf-8")
    assert "await fetch('/api/model/download'" in cookbook
    assert "data.error" in cookbook
    assert "/api/embeddings" not in cookbook
    assert "wipe_error" not in cookbook
