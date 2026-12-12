"""POST /api/chat_stream must not return JSON-parse exception text.

A failed JSON decode is HTTP 400 {"error": "Invalid JSON"}. Any other
exception in that parse is HTTP 400 {"error": "Request parsing error"}.
The exception is logged and is not returned. An HTTPException from
request.json is still passed through. Skill markdown, admin wipe, embedding
endpoint and download, personal file delete, directory add/remove, session
auto-sort, memory import, gallery replace, and the research routes still
leak. The rewrite route still rejects invalid JSON without exception text.
The chat client was not changed.
"""
import json
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
(_REPO / "data").mkdir(exist_ok=True)
os.environ["DATABASE_URL"] = "sqlite:////tmp/odysseus-health-20261212.db"
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from routes.chat_routes import setup_chat_routes

_CHAT_SECRET = "CHAT_SECRET stream parse token=do-not-return"
_DECODE_ERROR = "Invalid JSON"
_PARSE_ERROR = "Request parsing error"
_DECODE_LOG = "Error decoding chat JSON"
_PARSE_LOG = "Error parsing chat request"
_REFUSED = "Parse refused"
_PATH = "/api/chat_stream"

_router = setup_chat_routes(
    MagicMock(),
    MagicMock(),
    MagicMock(),
    MagicMock(),
    MagicMock(),
    MagicMock(),
)


def _patch_json(monkeypatch, mode):
    calls = {"n": 0}

    async def _json(self):
        calls["n"] += 1
        if mode == "decode":
            raise json.JSONDecodeError(_CHAT_SECRET, _CHAT_SECRET, 0)
        if mode == "boom":
            raise RuntimeError(_CHAT_SECRET)
        if mode == "refuse":
            raise HTTPException(status_code=409, detail=_REFUSED)
        return {}

    monkeypatch.setattr("starlette.requests.Request.json", _json)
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


def _post(username="alice", content_type="application/json"):
    return _client(username).post(
        _PATH,
        content=b"{}",
        headers={"content-type": content_type},
    )


def _assert_fixed(resp, message):
    assert resp.status_code == 400
    assert resp.json() == {"error": message}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    assert _CHAT_SECRET not in resp.text
    assert f"{message}:" not in resp.text
    assert _REFUSED not in resp.text


def test_decode_error_is_400_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.chat_routes")
    calls = _patch_json(monkeypatch, "decode")

    resp = _post()

    _assert_fixed(resp, _DECODE_ERROR)
    assert calls["n"] == 1
    assert _DECODE_LOG in caplog.text
    assert _CHAT_SECRET in caplog.text
    assert _DECODE_ERROR not in caplog.text
    assert _PARSE_LOG not in caplog.text
    assert _PARSE_ERROR not in caplog.text
    assert "Invalid JSON:" not in resp.text


def test_parse_runtime_error_is_400_and_hides_the_secret(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.chat_routes")
    calls = _patch_json(monkeypatch, "boom")

    resp = _post()

    _assert_fixed(resp, _PARSE_ERROR)
    assert calls["n"] == 1
    assert _PARSE_LOG in caplog.text
    assert _CHAT_SECRET in caplog.text
    assert _PARSE_ERROR not in caplog.text
    assert _DECODE_LOG not in caplog.text
    assert _DECODE_ERROR not in caplog.text
    assert "Request parsing error:" not in resp.text


def test_parse_http_exception_is_reraised(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.chat_routes")
    calls = _patch_json(monkeypatch, "refuse")

    resp = _post()

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _DECODE_ERROR not in resp.text
    assert _PARSE_ERROR not in resp.text
    assert calls["n"] == 1
    assert _DECODE_LOG not in caplog.text
    assert _PARSE_LOG not in caplog.text
    assert _CHAT_SECRET not in caplog.text
    assert _CHAT_SECRET not in resp.text


def test_anonymous_decode_error_is_not_forbidden(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.chat_routes")
    calls = _patch_json(monkeypatch, "decode")

    resp = _post(username=None)

    _assert_fixed(resp, _DECODE_ERROR)
    assert resp.status_code != 403
    assert "Admin only" not in resp.text
    assert calls["n"] == 1
    assert _DECODE_LOG in caplog.text
    assert _CHAT_SECRET in caplog.text
    assert _DECODE_ERROR not in caplog.text


def test_non_json_does_not_decode(caplog, monkeypatch):
    caplog.set_level(logging.ERROR, logger="routes.chat_routes")
    calls = _patch_json(monkeypatch, "boom")

    async def _form(self):
        raise HTTPException(status_code=409, detail="Form reached")

    monkeypatch.setattr("starlette.requests.Request.form", _form)

    resp = _post(content_type="text/plain")

    assert resp.status_code == 409
    assert resp.json()["detail"] == "Form reached"
    assert "error" not in resp.json()
    assert calls["n"] == 0
    assert _CHAT_SECRET not in resp.text
    assert _DECODE_LOG not in caplog.text
    assert _PARSE_LOG not in caplog.text


def test_chat_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    assert source.count("def chat_error(") == 1
    assert source.count('chat_error("Invalid JSON", status_code=400)') == 1
    assert source.count('chat_error("Request parsing error", status_code=400)') == 1
    assert "def skill_error(" not in source
    assert "def wipe_error(" not in source
    assert "def embedding_error(" not in source
    assert "def personal_error(" not in source
    assert "def session_error(" not in source
    assert "def memory_error(" not in source
    assert "def gallery_error(" not in source
    assert "from fastapi.responses import JSONResponse, StreamingResponse" in source
    assert "\ndef chat_error(" in source
    assert "    def chat_error(" not in source
    assert source[:source.index("def chat_error(")].rstrip().endswith("db.close()")
    assert source.index("def chat_error(") < source.index("def setup_chat_routes(")

    parse = """        body = None
        try:
            if request.headers.get("content-type", "").startswith("application/json"):
                try:
                    body = await request.json()
                except json.JSONDecodeError:
                    logger.exception("Error decoding chat JSON")
                    return chat_error("Invalid JSON", status_code=400)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Error parsing chat request")
            return chat_error("Request parsing error", status_code=400)
"""
    assert source.count(parse) == 1
    assert 'raise HTTPException(400, f"Invalid JSON: {e}")' not in source
    assert 'raise HTTPException(400, f"Request parsing error: {e}")' not in source

    stream_start = source.index("    async def chat_stream(")
    stream_end = source.index("    async def chat_stream_status(")
    stream = source[stream_start:stream_end]
    assert stream.count("except HTTPException:") == 1
    assert 'return chat_error("Invalid JSON", status_code=400)' in stream
    assert 'return chat_error("Request parsing error", status_code=400)' in stream
    form_at = stream.index("        form_data = await request.form()")
    parse_region = stream[:form_at]
    assert "except json.JSONDecodeError as e:" not in parse_region
    assert "except Exception as e:" not in parse_region
    assert "except SessionNotFoundError as e:" in stream
    assert "raise HTTPException(404, str(e))" in stream

    rewrite_start = source.index("    async def rewrite_message(")
    rewrite_end = source.index("        return StreamingResponse(stream_rewrite()")
    rewrite = source[rewrite_start:rewrite_end]
    assert 'raise HTTPException(400, "Invalid JSON")' in rewrite
    assert "except Exception:" in rewrite
    assert "chat_error" not in rewrite
    assert "Invalid JSON: {e}" not in rewrite

    skills = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in skills
    assert "def chat_error(" not in skills
    saver_start = skills.index("    async def save_skill_markdown(")
    saver_end = skills.index("    async def update_skill(")
    saver = skills[saver_start:saver_end]
    assert "except Exception as e:" in saver
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' in saver
    assert "def skill_error(" not in saver
    assert "chat_error" not in saver
    assert "except HTTPException:" not in saver
    assert 'logger.exception("Error parsing SKILL.md")' not in saver

    wipe_source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(" not in wipe_source
    assert "def skill_error(" not in wipe_source
    assert "def chat_error(" not in wipe_source
    assert "def embedding_error(" not in wipe_source
    wipe = wipe_source[wipe_source.index("    def wipe("):]
    assert "        except HTTPException:\n            raise\n" in wipe
    assert "except Exception as e:" in wipe
    assert "db.rollback()" in wipe
    assert 'logger.exception(f"Wipe {kind} failed")' in wipe
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert "finally:" in wipe
    assert "db.close()" in wipe
    assert "chat_error" not in wipe

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert "def wipe_error(" not in embedding
    assert "def skill_error(" not in embedding
    assert "def chat_error(" not in embedding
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
    assert "chat_error" not in endpoint

    download_start = embedding.index("    async def download_model(")
    download_end = embedding.index('    @router.get("/models/{model_name:path}/status")')
    download = embedding[download_start:download_end]
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "embedding_error" not in download
    assert "wipe_error" not in download
    assert "skill_error" not in download
    assert "chat_error" not in download
    assert "except HTTPException:" not in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def skill_error(" not in personal
    assert "def chat_error(" not in personal
    assert "def wipe_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "personal_error" not in add
    assert "skill_error" not in add
    assert "chat_error" not in add

    remove_start = personal.index("    async def remove_directory_from_rag(")
    upload_start = personal.index("    async def upload_files_to_rag(")
    remove = personal[remove_start:upload_start]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert "except Exception as e:" in remove
    assert "personal_error" not in remove
    assert "skill_error" not in remove
    assert "chat_error" not in remove

    delete_start = personal.index("    async def delete_file_from_rag(")
    delete_end = personal.index("\n    return router", delete_start)
    delete = personal[delete_start:delete_end]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' in delete
    assert "except Exception as e:" in delete
    assert "except HTTPException:" not in delete
    assert "personal_error" not in delete
    assert "skill_error" not in delete
    assert "chat_error" not in delete

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def skill_error(" not in sessions
    assert "def chat_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "session_error" not in sort
    assert "skill_error" not in sort
    assert "chat_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def skill_error(" not in memory
    assert "def chat_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("):memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "memory_error" not in importer
    assert "skill_error" not in importer
    assert "chat_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def skill_error(" not in gallery
    assert "def chat_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("):gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "skill_error" not in replace
    assert "chat_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def skill_error(" not in research
    assert "def chat_error(" not in research
    report = research[research.index("    async def research_report("):research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("):research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("):research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("):research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "research_error" not in report
    assert "skill_error" not in report
    assert "chat_error" not in report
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
    assert "chat_error" not in peek
    assert "except HTTPException:" not in peek

    chat_js = (_REPO / "static" / "js" / "chat.js").read_text(encoding="utf-8")
    fetch_at = chat_js.index("/api/chat_stream")
    window = chat_js[fetch_at:fetch_at + 900]
    assert "body: fd" in window
    assert "application/json" not in window
    assert "errBody.length < 200" in window
    assert "data.detail" not in window
    assert "data.error" not in window
    assert "chat_error" not in chat_js
