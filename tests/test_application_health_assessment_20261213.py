"""GET /api/stt/stats must not return exception text.

A failed stats read is HTTP 500 {"error": "Failed to get STT stats"}.
The exception is logged and is not returned. An HTTPException from
get_stats is still passed through. Transcription, chat JSON parse, skill
markdown, admin wipe, embedding endpoint and download, personal file
delete, directory add/remove, session auto-sort, memory import, gallery
replace, and the research routes still leak. The voice recorder client
was not changed.
"""
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

_REPO = Path(__file__).resolve().parent.parent
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from routes.stt_routes import setup_stt_routes

_STT_SECRET = "STT_SECRET stats token=do-not-return"
_STATS_ERROR = "Failed to get STT stats"
_STATS_LOG = "Error reading STT stats"
_REFUSED = "Parse refused"
_PATH = "/api/stt/stats"

_service = MagicMock()
_router = setup_stt_routes(_service)


def _client(username="alice"):
    app = FastAPI()

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _get(username="alice"):
    return _client(username).get(_PATH)


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _STATS_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    assert _STT_SECRET not in resp.text
    assert f"{_STATS_ERROR}:" not in resp.text
    assert _REFUSED not in resp.text


def test_stats_failure_is_500_and_hides_the_secret(caplog):
    caplog.set_level(logging.ERROR, logger="routes.stt_routes")
    calls = {"n": 0}

    def _boom():
        calls["n"] += 1
        raise RuntimeError(_STT_SECRET)

    _service.get_stats.side_effect = _boom

    resp = _get()

    _assert_fixed(resp)
    assert calls["n"] == 1
    assert _STATS_LOG in caplog.text
    assert _STT_SECRET in caplog.text
    assert _STATS_ERROR not in caplog.text
    assert f"{_STATS_ERROR}:" not in resp.text
    assert "Admin only" not in resp.text


def test_stats_http_exception_is_reraised(caplog):
    caplog.set_level(logging.ERROR, logger="routes.stt_routes")
    calls = {"n": 0}

    def _refuse():
        calls["n"] += 1
        raise HTTPException(status_code=409, detail=_REFUSED)

    _service.get_stats.side_effect = _refuse

    resp = _get()

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _STATS_ERROR not in resp.text
    assert calls["n"] == 1
    assert _STATS_LOG not in caplog.text
    assert _STT_SECRET not in caplog.text
    assert _STT_SECRET not in resp.text


def test_stats_success_stays_200(caplog):
    caplog.set_level(logging.ERROR, logger="routes.stt_routes")
    calls = {"n": 0}

    def _ok():
        calls["n"] += 1
        return {"provider": "browser"}

    _service.get_stats.side_effect = _ok

    resp = _get()

    assert resp.status_code == 200
    assert resp.json() == {"provider": "browser"}
    assert resp.json()["provider"] == "browser"
    assert "error" not in resp.json()
    assert calls["n"] == 1
    assert _STATS_LOG not in caplog.text
    assert _STT_SECRET not in resp.text
    assert _STT_SECRET not in caplog.text


def test_anonymous_stats_failure_is_not_forbidden(caplog):
    caplog.set_level(logging.ERROR, logger="routes.stt_routes")
    calls = {"n": 0}

    def _boom():
        calls["n"] += 1
        raise RuntimeError(_STT_SECRET)

    _service.get_stats.side_effect = _boom

    resp = _get(username=None)

    _assert_fixed(resp)
    assert resp.status_code != 403
    assert "Admin only" not in resp.text
    assert calls["n"] == 1
    assert _STATS_LOG in caplog.text
    assert _STT_SECRET in caplog.text
    assert _STATS_ERROR not in caplog.text


def test_stt_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "stt_routes.py").read_text(encoding="utf-8")
    assert source.count("def stt_error(") == 1
    assert source.count('stt_error("Failed to get STT stats", status_code=500)') == 1
    assert "def chat_error(" not in source
    assert "def skill_error(" not in source
    assert "def wipe_error(" not in source
    assert "def embedding_error(" not in source
    assert "from fastapi.responses import JSONResponse" in source
    assert "\ndef stt_error(" in source
    assert "    def stt_error(" not in source
    assert source[: source.index("def stt_error(")].rstrip().endswith(
        "logger = logging.getLogger(__name__)"
    )
    assert source.index("def stt_error(") < source.index("def setup_stt_routes(")
    assert "status_code: int = 500" in source
    assert 'logger.error(f"Failed to get STT stats: {e}")' not in source
    assert "detail=str(e)" not in source
    assert f"{_STATS_ERROR}: {{e}}" not in source

    stats_start = source.index("    async def get_stt_stats(")
    stats_end = source.index("    async def transcribe_audio(")
    stats = source[stats_start:stats_end]
    assert stats.count("except HTTPException:") == 1
    assert "except Exception as e:" not in stats
    assert "except Exception:" in stats
    assert 'logger.exception("Error reading STT stats")' in stats
    assert 'return stt_error("Failed to get STT stats", status_code=500)' in stats
    assert "return stt_service.get_stats()" in stats

    transcribe = source[source.index("    async def transcribe_audio("): source.index("    return router")]
    assert "except HTTPException:" in transcribe
    assert "raise" in transcribe
    assert "except Exception as e:" in transcribe
    assert 'logger.error(f"Transcription error: {e}", exc_info=True)' in transcribe
    assert 'detail={"message": f"Transcription failed: {str(e)}"}' in transcribe
    assert "stt_error" not in transcribe

    chat = (_REPO / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    assert "def chat_error(" not in chat
    assert "def stt_error(" not in chat
    stream_start = chat.index("    async def chat_stream(")
    form_at = chat.index("        form_data = await request.form()", stream_start)
    parse_region = chat[stream_start:form_at]
    assert "except json.JSONDecodeError as e:" in parse_region
    assert 'raise HTTPException(400, f"Invalid JSON: {e}")' in parse_region
    assert "except Exception as e:" in parse_region
    assert 'raise HTTPException(400, f"Request parsing error: {e}")' in parse_region
    assert "except HTTPException:" in parse_region
    assert "\n            raise\n" in parse_region
    assert "def chat_error(" not in parse_region
    assert "stt_error" not in parse_region
    assert 'logger.exception("Error decoding chat JSON")' not in parse_region
    assert 'logger.exception("Error parsing chat request")' not in parse_region

    rewrite_start = chat.index("    async def rewrite_message(")
    rewrite_end = chat.index("        return StreamingResponse(stream_rewrite()")
    rewrite = chat[rewrite_start:rewrite_end]
    assert 'raise HTTPException(400, "Invalid JSON")' in rewrite
    assert "except Exception:" in rewrite
    assert "chat_error" not in rewrite
    assert "stt_error" not in rewrite
    assert "Invalid JSON: {e}" not in rewrite

    skills = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in skills
    assert "def chat_error(" not in skills
    assert "def stt_error(" not in skills
    saver_start = skills.index("    async def save_skill_markdown(")
    saver_end = skills.index("    async def update_skill(")
    saver = skills[saver_start:saver_end]
    assert "except Exception as e:" in saver
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' in saver
    assert "def skill_error(" not in saver
    assert "chat_error" not in saver
    assert "stt_error" not in saver
    assert "except HTTPException:" not in saver
    assert 'logger.exception("Error parsing SKILL.md")' not in saver

    wipe_source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(" not in wipe_source
    assert "def skill_error(" not in wipe_source
    assert "def chat_error(" not in wipe_source
    assert "def stt_error(" not in wipe_source
    assert "def embedding_error(" not in wipe_source
    wipe = wipe_source[wipe_source.index("    def wipe("):]
    assert "        except HTTPException:\n            raise\n" in wipe
    assert "except Exception as e:" in wipe
    assert "db.rollback()" in wipe
    assert 'logger.exception(f"Wipe {kind} failed")' in wipe
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert "finally:" in wipe
    assert "db.close()" in wipe
    assert "stt_error" not in wipe

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert "def wipe_error(" not in embedding
    assert "def skill_error(" not in embedding
    assert "def chat_error(" not in embedding
    assert "def stt_error(" not in embedding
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
    assert "stt_error" not in endpoint

    download_start = embedding.index("    async def download_model(")
    download_end = embedding.index('    @router.get("/models/{model_name:path}/status")')
    download = embedding[download_start:download_end]
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "stt_error" not in download
    assert "except HTTPException:" not in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def skill_error(" not in personal
    assert "def chat_error(" not in personal
    assert "def stt_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "stt_error" not in add

    remove_start = personal.index("    async def remove_directory_from_rag(")
    upload_start = personal.index("    async def upload_files_to_rag(")
    remove = personal[remove_start:upload_start]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert "except Exception as e:" in remove
    assert "stt_error" not in remove

    delete_start = personal.index("    async def delete_file_from_rag(")
    delete_end = personal.index("\n    return router", delete_start)
    delete = personal[delete_start:delete_end]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' in delete
    assert "except Exception as e:" in delete
    assert "except HTTPException:" not in delete
    assert "stt_error" not in delete

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def stt_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "stt_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def stt_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("): memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "stt_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def stt_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("): gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "stt_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def stt_error(" not in research
    report = research[research.index("    async def research_report("): research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("): research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("): research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("): research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "stt_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "stt_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "stt_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "stt_error" not in peek
    assert "except HTTPException:" not in peek

    voice = (_REPO / "static" / "js" / "voiceRecorder.js").read_text(encoding="utf-8")
    fetch_at = voice.index("/api/stt/stats")
    window = voice[max(0, fetch_at - 200): fetch_at + 500]
    assert "res.ok" in window
    assert "stats.provider" in window
    assert "data.detail" not in voice
    assert "data.error" not in voice
    assert "stt_error" not in voice
