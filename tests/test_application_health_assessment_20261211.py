"""POST /api/skills/{skill_id}/markdown must not return parser exception text.

A failed SKILL.md parse is HTTP 400 {"error": "Could not parse SKILL.md"}.
The exception is logged and is not returned. An HTTPException from the
parser is still passed through. Blank markdown, a missing skill, an owner
mismatch, and a successful save stay as they were. Admin wipe, embedding
endpoint and download, personal file delete, directory add/remove, session
auto-sort, memory import, gallery replace, and the research routes still
leak. The skills client was not changed.
"""
import logging
import os
import types
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261211.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from routes.skills_routes import setup_skills_routes

_SKILL_SECRET = "SKILL_SECRET markdown parse token=do-not-return"
_FIXED_ERROR = "Could not parse SKILL.md"
_LOG = "Error parsing SKILL.md"
_REFUSED = "Parse refused"
_SKILL_ID = "acme-skill"
_PATH = "/api/skills/acme-skill/markdown"
_MARKDOWN = "---\nname: renamed-skill\n---\nWhen to use this.\n"

_skills_manager = MagicMock()
_router = setup_skills_routes(_skills_manager)


def _owned_skill(owner="alice"):
    return {
        "name": _SKILL_ID,
        "id": _SKILL_ID,
        "owner": owner,
        "audit_verdict": "pass",
    }


def _parsed_skill():
    return types.SimpleNamespace(
        name="renamed-skill",
        description="d",
        version="1.0.0",
        category="general",
        tags=["t"],
        platforms=["p"],
        requires_toolsets=["r"],
        fallback_for_toolsets=["f"],
        status="draft",
        confidence=0.8,
        source="user",
        teacher_model="teacher",
        owner="alice",
        when_to_use="when",
        procedure=["step"],
        pitfalls=["pit"],
        verification=["check"],
        body_extra="extra",
    )


def _prepare(load_return, update_ok=True):
    _skills_manager.reset_mock()
    _skills_manager.load.side_effect = None
    _skills_manager.load.return_value = load_return
    _skills_manager.update_skill.side_effect = None
    _skills_manager.update_skill.return_value = update_ok


def _patch_parse(monkeypatch, mode):
    calls = {"n": 0, "content": None}

    def _from_markdown(content, *, path=None):
        calls["n"] += 1
        calls["content"] = content
        if mode == "boom":
            raise RuntimeError(_SKILL_SECRET)
        if mode == "refuse":
            raise HTTPException(status_code=409, detail=_REFUSED)
        return _parsed_skill()

    monkeypatch.setattr(
        "services.memory.skill_format.Skill.from_markdown",
        _from_markdown,
    )
    return calls


def _client(username="alice"):
    app = FastAPI()

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _post(body, username="alice"):
    return _client(username).post(_PATH, json=body)


def _assert_no_secret(resp):
    assert _SKILL_SECRET not in resp.text
    assert _LOG not in resp.text
    assert "Could not parse SKILL.md:" not in resp.text
    assert _REFUSED not in resp.text or resp.status_code == 409


def _assert_fixed(resp):
    assert resp.status_code == 400
    assert resp.json() == {"error": _FIXED_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    _assert_no_secret(resp)


def test_parse_runtime_error_is_400_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({"markdown": _MARKDOWN})

    _assert_fixed(resp)
    assert calls["n"] == 1
    assert calls["content"] == _MARKDOWN
    _skills_manager.load.assert_called_once_with(owner="alice")
    _skills_manager.update_skill.assert_not_called()
    assert _LOG in caplog.text
    assert _SKILL_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert "Could not parse SKILL.md:" not in caplog.text


def test_parse_http_exception_is_reraised(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "refuse")

    resp = _post({"markdown": _MARKDOWN})

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _FIXED_ERROR not in resp.text
    assert calls["n"] == 1
    _skills_manager.load.assert_called_once_with(owner="alice")
    _skills_manager.update_skill.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in caplog.text
    assert _SKILL_SECRET not in caplog.text
    assert _SKILL_SECRET not in resp.text


def test_blank_markdown_stays_400(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({"markdown": "   "})

    assert resp.status_code == 400
    assert resp.json()["detail"] == "markdown is required"
    assert "error" not in resp.json()
    assert calls["n"] == 0
    _skills_manager.load.assert_not_called()
    _skills_manager.update_skill.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    assert _SKILL_SECRET not in resp.text


def test_omitted_markdown_stays_400(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({})

    assert resp.status_code == 400
    assert resp.json()["detail"] == "markdown is required"
    assert "error" not in resp.json()
    assert calls["n"] == 0
    _skills_manager.load.assert_not_called()
    _skills_manager.update_skill.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    assert _SKILL_SECRET not in resp.text


def test_unknown_skill_stays_404(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({"markdown": _MARKDOWN})

    assert resp.status_code == 404
    assert resp.json()["detail"] == "Skill not found"
    assert "error" not in resp.json()
    assert calls["n"] == 0
    _skills_manager.load.assert_called_once_with(owner="alice")
    _skills_manager.update_skill.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    assert _SKILL_SECRET not in resp.text


def test_owner_mismatch_stays_404(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill(owner="bob")])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({"markdown": _MARKDOWN})

    assert resp.status_code == 404
    assert resp.json()["detail"] == "Skill not found"
    assert "error" not in resp.json()
    assert calls["n"] == 0
    _skills_manager.load.assert_called_once_with(owner="alice")
    _skills_manager.update_skill.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    assert _SKILL_SECRET not in resp.text


def test_successful_markdown_save_stays_200(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "ok")
    fired = MagicMock()
    monkeypatch.setattr("src.event_bus.fire_event", fired)

    resp = _post({"markdown": _MARKDOWN})

    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["name"] == _SKILL_ID
    assert "error" not in body
    assert "renamed-skill" not in resp.text
    assert calls["n"] == 1
    assert calls["content"] == _MARKDOWN
    _skills_manager.load.assert_called_once_with(owner="alice")
    _skills_manager.update_skill.assert_called_once_with(
        _SKILL_ID,
        {
            "name": _SKILL_ID,
            "description": "d",
            "version": "1.0.0",
            "category": "general",
            "tags": ["t"],
            "platforms": ["p"],
            "requires_toolsets": ["r"],
            "fallback_for_toolsets": ["f"],
            "status": "draft",
            "confidence": 0.8,
            "source": "user",
            "teacher_model": "teacher",
            "owner": "alice",
            "when_to_use": "when",
            "procedure": ["step"],
            "pitfalls": ["pit"],
            "verification": ["check"],
            "body_extra": "extra",
        },
        owner="alice",
    )
    fired.assert_not_called()
    assert _LOG not in caplog.text
    assert _FIXED_ERROR not in resp.text
    _assert_no_secret(resp)


def test_anonymous_parse_error_is_not_forbidden(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.skills_routes")
    _prepare([_owned_skill()])
    calls = _patch_parse(monkeypatch, "boom")

    resp = _post({"markdown": _MARKDOWN}, username=None)

    _assert_fixed(resp)
    assert resp.status_code != 403
    assert "Admin only" not in resp.text
    assert calls["n"] == 1
    _skills_manager.load.assert_called_once_with(owner=None)
    _skills_manager.update_skill.assert_not_called()
    assert _LOG in caplog.text
    assert _SKILL_SECRET in caplog.text
    assert _FIXED_ERROR not in caplog.text


def test_skill_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(message: str, status_code: int = 500, **extra):" in source
    assert source.count("def skill_error(") == 1
    assert source.count('skill_error("Could not parse SKILL.md", status_code=400)') == 1
    assert source.count("def wipe_error(") == 0
    assert source.count("def embedding_error(") == 0
    assert source.count("def personal_error(") == 0
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "def research_error(" not in source
    assert source.index("def skill_error(") < source.index("def setup_skills_routes(")
    before = source.split("def skill_error(", 1)[0]
    assert before.rstrip().endswith(
        'return {"status": "done", "total": len(names), "results": job.get("results", [])}'
    )
    after = source.split("return JSONResponse(status_code=status_code, content=payload)", 1)[1]
    assert after.lstrip().startswith("def setup_skills_routes(")
    assert "from fastapi.responses import JSONResponse" in source
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' not in source
    assert "Could not parse SKILL.md:" not in source
    assert source.count('logger.exception("Error parsing SKILL.md")') == 1
    assert source.count("except HTTPException:") == 1
    assert "\ndef skill_error(" in source
    assert "    def skill_error(" not in source

    saver_start = source.index("    async def save_skill_markdown(")
    saver_end = source.index("    async def update_skill(")
    saver = source[saver_start:saver_end]
    assert 'raise HTTPException(400, "markdown is required")' in saver
    assert 'raise HTTPException(404, "Skill not found")' in saver
    assert 'raise HTTPException(500, "Update failed")' in saver
    assert "        except HTTPException:\n            raise\n        except Exception:\n" in saver
    assert saver.count("except HTTPException:") == 1
    assert "except Exception as e:" not in saver
    assert "str(e)" not in saver
    assert "skill_error" in saver
    assert "wipe_error" not in saver
    required_at = saver.index('raise HTTPException(400, "markdown is required")')
    missing_at = saver.index('raise HTTPException(404, "Skill not found")')
    parse_at = saver.index("sk = Skill.from_markdown(new_content)")
    refused_at = saver.index("        except HTTPException:\n            raise\n")
    generic_at = saver.index("        except Exception:\n")
    log_at = saver.index('logger.exception("Error parsing SKILL.md")')
    err_at = saver.index('return skill_error("Could not parse SKILL.md", status_code=400)')
    update_at = saver.index("skills_manager.update_skill(")
    failed_at = saver.index('raise HTTPException(500, "Update failed")')
    assert required_at < missing_at < parse_at < refused_at < generic_at < log_at < err_at
    assert err_at < update_at < failed_at

    assert "def skill_error(" not in (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    wipe_source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(" not in wipe_source
    assert "def embedding_error(" not in wipe_source
    wipe = wipe_source[wipe_source.index("    def wipe("):]
    assert "        except HTTPException:\n            raise\n" in wipe
    assert "except Exception as e:" in wipe
    assert "db.rollback()" in wipe
    assert 'logger.exception(f"Wipe {kind} failed")' in wipe
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert "finally:" in wipe
    assert "db.close()" in wipe
    assert "skill_error" not in wipe

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert "def wipe_error(" not in embedding
    assert "def skill_error(" not in embedding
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
    assert "skill_error" not in endpoint

    download_start = embedding.index("    async def download_model(")
    download_end = embedding.index('    @router.get("/models/{model_name:path}/status")')
    download = embedding[download_start:download_end]
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "embedding_error" not in download
    assert "wipe_error" not in download
    assert "skill_error" not in download
    assert "except HTTPException:" not in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def skill_error(" not in personal
    assert "def wipe_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "personal_error" not in add
    assert "skill_error" not in add

    remove_start = personal.index("    async def remove_directory_from_rag(")
    upload_start = personal.index("    async def upload_files_to_rag(")
    remove = personal[remove_start:upload_start]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert "except Exception as e:" in remove
    assert "personal_error" not in remove
    assert "skill_error" not in remove

    delete_start = personal.index("    async def delete_file_from_rag(")
    delete_end = personal.index("\n    return router", delete_start)
    delete = personal[delete_start:delete_end]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' in delete
    assert "except Exception as e:" in delete
    assert "except HTTPException:" not in delete
    assert "personal_error" not in delete
    assert "skill_error" not in delete

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def skill_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "session_error" not in sort
    assert "skill_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def skill_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("):memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "memory_error" not in importer
    assert "skill_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def skill_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("):gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "skill_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def skill_error(" not in research
    report = research[research.index("    async def research_report("):research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("):research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("):research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("):research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "research_error" not in report
    assert "skill_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "research_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "research_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "research_error" not in peek
    assert "skill_error" not in peek
    assert "except HTTPException:" not in peek

    chat = (_REPO / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in chat
    assert 'raise HTTPException(400, f"Invalid JSON: {e}")' in chat
    assert 'raise HTTPException(400, f"Request parsing error: {e}")' in chat
    stream = chat[chat.index("    async def chat_stream("):chat.index("    async def chat_stream_status(")]
    assert "        except HTTPException:\n            raise\n" in stream
    assert "except Exception as e:" in stream
    assert "skill_error" not in stream

    skills_js = (_REPO / "static" / "js" / "skills.js").read_text(encoding="utf-8")
    save_js = skills_js[skills_js.index("async function _saveSkillEdit("):skills_js.index("async function _deleteSkill(")]
    assert "/markdown" in save_js
    assert "HTTP ${res.status}" in save_js
    assert "data.detail" not in save_js
    assert "data.error" not in save_js

    admin = (_REPO / "static" / "js" / "admin.js").read_text(encoding="utf-8")
    assert "data.detail || 'Failed'" in admin
    assert "skill_error" not in admin
