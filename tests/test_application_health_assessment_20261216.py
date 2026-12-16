"""POST /api/tts/synthesize must not return exception text.

A failed synthesis is HTTP 500 {"error": "Synthesis failed"}.
The exception is logged and is not returned. An HTTPException from
synthesize is still passed through. Empty audio, empty base64, and an
unavailable service keep their existing detail.message responses. TTS
stats and cache clear still leak. STT stats, STT transcription, chat
JSON parse, skill markdown, admin wipe, embedding endpoint and download,
personal file delete, directory add/remove, session auto-sort, memory
import, gallery replace, and the research routes still leak. The TTS
client was not changed.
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

from routes.tts_routes import setup_tts_routes

_TTS_SECRET = "TTS_SECRET synthesize token=do-not-return"
_SYNTH_ERROR = "Synthesis failed"
_SYNTH_LOG = "Error synthesizing speech"
_REFUSED = "Parse refused"
_PATH = "/api/tts/synthesize"
_BODY = {"text": "hello", "format": "audio"}

_service = MagicMock()
_router = setup_tts_routes(_service)


def _client(username="alice"):
    app = FastAPI()

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _post(username="alice", body=None):
    return _client(username).post(_PATH, json=_BODY if body is None else body)


def _assert_fixed(resp):
    assert resp.status_code == 500
    assert resp.json() == {"error": _SYNTH_ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    assert _TTS_SECRET not in resp.text
    assert f"{_SYNTH_ERROR}:" not in resp.text
    assert _REFUSED not in resp.text


def test_synthesize_failure_is_500_and_hides_the_secret(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0, "b64": 0}

    def _boom(text):
        calls["synth"] += 1
        raise RuntimeError(_TTS_SECRET)

    def _b64(text):
        calls["b64"] += 1
        return "should-not-run"

    _service.available = True
    _service.synthesize.side_effect = _boom
    _service.synthesize_to_base64.side_effect = _b64

    resp = _post()

    _assert_fixed(resp)
    assert calls["synth"] == 1
    assert calls["b64"] == 0
    assert _SYNTH_LOG in caplog.text
    assert _TTS_SECRET in caplog.text
    assert _SYNTH_ERROR not in caplog.text
    assert f"{_SYNTH_ERROR}:" not in resp.text
    assert "Admin only" not in resp.text


def test_synthesize_http_exception_is_reraised(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0, "b64": 0}

    def _refuse(text):
        calls["synth"] += 1
        raise HTTPException(status_code=409, detail=_REFUSED)

    def _b64(text):
        calls["b64"] += 1
        return "should-not-run"

    _service.available = True
    _service.synthesize.side_effect = _refuse
    _service.synthesize_to_base64.side_effect = _b64

    resp = _post()

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _SYNTH_ERROR not in resp.text
    assert calls["synth"] == 1
    assert calls["b64"] == 0
    assert _SYNTH_LOG not in caplog.text
    assert _TTS_SECRET not in caplog.text
    assert _TTS_SECRET not in resp.text


def test_synthesize_success_stays_200_wav(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0, "b64": 0}

    def _ok(text):
        calls["synth"] += 1
        assert text == "hello"
        return b"RIFFfake"

    def _b64(text):
        calls["b64"] += 1
        return "should-not-run"

    _service.available = True
    _service.synthesize.side_effect = _ok
    _service.synthesize_to_base64.side_effect = _b64

    resp = _post()

    assert resp.status_code == 200
    assert resp.content == b"RIFFfake"
    assert "audio/wav" in resp.headers["content-type"]
    assert calls["synth"] == 1
    assert calls["b64"] == 0
    assert _SYNTH_LOG not in caplog.text
    assert _TTS_SECRET not in resp.text
    assert _TTS_SECRET not in caplog.text


def test_empty_audio_stays_500_detail(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0}

    def _empty(text):
        calls["synth"] += 1
        return b""

    _service.available = True
    _service.synthesize.side_effect = _empty

    resp = _post()

    assert resp.status_code == 500
    assert resp.json()["detail"]["message"] == "Synthesis failed"
    assert "error" not in resp.json()
    assert _TTS_SECRET not in resp.text
    assert calls["synth"] == 1
    assert _SYNTH_LOG not in caplog.text


def test_unavailable_stays_503(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0, "b64": 0}

    def _synth(text):
        calls["synth"] += 1
        return b"RIFFfake"

    def _b64(text):
        calls["b64"] += 1
        return "abc"

    _service.available = False
    _service.synthesize.side_effect = _synth
    _service.synthesize_to_base64.side_effect = _b64

    resp = _post()

    assert resp.status_code == 503
    assert resp.json()["detail"]["message"] == "TTS service not available"
    assert "error" not in resp.json()
    assert calls["synth"] == 0
    assert calls["b64"] == 0
    assert _SYNTH_LOG not in caplog.text
    assert _TTS_SECRET not in resp.text


def test_empty_base64_stays_500_detail(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0, "b64": 0}

    def _synth(text):
        calls["synth"] += 1
        return b"RIFFfake"

    def _b64(text):
        calls["b64"] += 1
        return None

    _service.available = True
    _service.synthesize.side_effect = _synth
    _service.synthesize_to_base64.side_effect = _b64

    resp = _post(body={"text": "hello", "format": "base64"})

    assert resp.status_code == 500
    assert resp.json()["detail"]["message"] == "Synthesis failed"
    assert "error" not in resp.json()
    assert calls["synth"] == 0
    assert calls["b64"] == 1
    assert _SYNTH_LOG not in caplog.text
    assert _TTS_SECRET not in resp.text


def test_anonymous_synthesize_failure_is_not_forbidden(caplog):
    caplog.set_level(logging.ERROR, logger="routes.tts_routes")
    calls = {"synth": 0}

    def _boom(text):
        calls["synth"] += 1
        raise RuntimeError(_TTS_SECRET)

    _service.available = True
    _service.synthesize.side_effect = _boom

    resp = _post(username=None)

    _assert_fixed(resp)
    assert resp.status_code != 403
    assert "Admin only" not in resp.text
    assert calls["synth"] == 1
    assert _SYNTH_LOG in caplog.text
    assert _TTS_SECRET in caplog.text
    assert _SYNTH_ERROR not in caplog.text


def test_tts_keeps_the_fixed_sentence_and_leaves_neighbors():
    source = (_REPO / "routes" / "tts_routes.py").read_text(encoding="utf-8")
    assert source.count("def tts_error(") == 1
    assert source.count('tts_error("Synthesis failed", status_code=500)') == 1
    assert source.count('tts_error("Failed to get TTS stats"') == 0
    assert source.count('tts_error("Failed to clear TTS cache"') == 0
    assert source.count("from fastapi.responses import") == 1
    assert "from fastapi.responses import JSONResponse, Response" in source
    assert "def stt_error(" not in source
    assert "def chat_error(" not in source
    assert "def skill_error(" not in source
    assert "def wipe_error(" not in source
    assert "def embedding_error(" not in source
    assert "\ndef tts_error(" in source
    assert "    def tts_error(" not in source
    assert source[: source.index("def tts_error(")].rstrip().endswith(
        'format: str = "audio"  # "audio" or "base64"'
    )
    assert source.index("def tts_error(") < source.index("def setup_tts_routes(")
    assert "status_code: int = 500" in source
    assert 'logger.error(f"Synthesis error: {e}", exc_info=True)' not in source
    assert 'detail={"message": f"Synthesis failed: {str(e)}"}' not in source
    assert 'logger.exception("Error synthesizing speech")' in source
    assert 'logger.error(f"Failed to get TTS stats: {e}")' in source

    stats_start = source.index("    async def get_tts_stats(")
    stats_end = source.index("    async def synthesize_speech(")
    stats = source[stats_start:stats_end]
    assert "except Exception as e:" in stats
    assert 'logger.error(f"Failed to get TTS stats: {e}")' in stats
    assert "raise HTTPException(status_code=500, detail=str(e))" in stats
    assert "except HTTPException:" not in stats
    assert "tts_error" not in stats
    assert 'logger.exception("Error reading TTS stats")' not in stats
    assert "return tts_service.get_stats()" in stats

    synthesize = source[
        source.index("    async def synthesize_speech("): source.index("    async def clear_tts_cache(")
    ]
    assert synthesize.count("except HTTPException:") == 1
    assert "except Exception as e:" not in synthesize
    assert "except Exception:" in synthesize
    assert 'logger.exception("Error synthesizing speech")' in synthesize
    assert 'return tts_error("Synthesis failed", status_code=500)' in synthesize
    assert 'logger.error(f"Synthesis error: {e}", exc_info=True)' not in synthesize
    assert 'detail={"message": f"Synthesis failed: {str(e)}"}' not in synthesize
    assert 'detail={"message": "TTS service not available"}' in synthesize
    assert 'detail={"message": "Synthesis failed"}' in synthesize
    assert "tts_error" in synthesize

    clear = source[source.index("    async def clear_tts_cache("): source.index("    return router")]
    assert "except Exception as e:" in clear
    assert 'logger.error(f"Failed to clear cache: {e}")' in clear
    assert "raise HTTPException(status_code=500, detail=str(e))" in clear
    assert "except HTTPException:" not in clear
    assert "tts_error" not in clear

    stt = (_REPO / "routes" / "stt_routes.py").read_text(encoding="utf-8")
    assert "def stt_error(" not in stt
    assert "def tts_error(" not in stt
    assert "def chat_error(" not in stt
    assert 'logger.exception("Error transcribing audio")' not in stt
    assert 'logger.exception("Error reading STT stats")' not in stt
    stt_stats = stt[stt.index("    async def get_stt_stats("): stt.index("    async def transcribe_audio(")]
    assert "except Exception as e:" in stt_stats
    assert 'logger.error(f"Failed to get STT stats: {e}")' in stt_stats
    assert "raise HTTPException(status_code=500, detail=str(e))" in stt_stats
    assert "except HTTPException:" not in stt_stats
    assert "stt_error" not in stt_stats
    transcribe = stt[stt.index("    async def transcribe_audio("): stt.index("    return router")]
    assert "except HTTPException:" in transcribe
    assert "except Exception as e:" in transcribe
    assert 'logger.error(f"Transcription error: {e}", exc_info=True)' in transcribe
    assert 'detail={"message": f"Transcription failed: {str(e)}"}' in transcribe
    assert "stt_error" not in transcribe
    assert "tts_error" not in transcribe
    assert 'logger.exception("Error transcribing audio")' not in transcribe

    chat = (_REPO / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    assert "def chat_error(" not in chat
    assert "def stt_error(" not in chat
    assert "def tts_error(" not in chat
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
    assert "tts_error" not in parse_region
    assert 'logger.exception("Error decoding chat JSON")' not in parse_region
    assert 'logger.exception("Error parsing chat request")' not in parse_region

    rewrite_start = chat.index("    async def rewrite_message(")
    rewrite_end = chat.index("        return StreamingResponse(stream_rewrite()")
    rewrite = chat[rewrite_start:rewrite_end]
    assert 'raise HTTPException(400, "Invalid JSON")' in rewrite
    assert "except Exception:" in rewrite
    assert "chat_error" not in rewrite
    assert "stt_error" not in rewrite
    assert "tts_error" not in rewrite
    assert "Invalid JSON: {e}" not in rewrite

    skills = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in skills
    assert "def chat_error(" not in skills
    assert "def stt_error(" not in skills
    assert "def tts_error(" not in skills
    saver_start = skills.index("    async def save_skill_markdown(")
    saver_end = skills.index("    async def update_skill(")
    saver = skills[saver_start:saver_end]
    assert "except Exception as e:" in saver
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' in saver
    assert "def skill_error(" not in saver
    assert "chat_error" not in saver
    assert "stt_error" not in saver
    assert "tts_error" not in saver
    assert "except HTTPException:" not in saver
    assert 'logger.exception("Error parsing SKILL.md")' not in saver

    wipe_source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(" not in wipe_source
    assert "def skill_error(" not in wipe_source
    assert "def chat_error(" not in wipe_source
    assert "def stt_error(" not in wipe_source
    assert "def tts_error(" not in wipe_source
    assert "def embedding_error(" not in wipe_source
    wipe = wipe_source[wipe_source.index("    def wipe("):]
    assert "        except HTTPException:\n            raise\n" in wipe
    assert "except Exception as e:" in wipe
    assert "db.rollback()" in wipe
    assert 'logger.exception(f"Wipe {kind} failed")' in wipe
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert "finally:" in wipe
    assert "db.close()" in wipe
    assert "tts_error" not in wipe

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert "def wipe_error(" not in embedding
    assert "def skill_error(" not in embedding
    assert "def chat_error(" not in embedding
    assert "def stt_error(" not in embedding
    assert "def tts_error(" not in embedding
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
    assert "tts_error" not in endpoint

    download_start = embedding.index("    async def download_model(")
    download_end = embedding.index('    @router.get("/models/{model_name:path}/status")')
    download = embedding[download_start:download_end]
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert 'logger.error(f"Failed to download {model_name}: {e}")' in download
    assert "except Exception as e:" in download
    assert "tts_error" not in download
    assert "except HTTPException:" not in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    assert "def skill_error(" not in personal
    assert "def chat_error(" not in personal
    assert "def stt_error(" not in personal
    assert "def tts_error(" not in personal
    add_start = personal.index("    async def add_directory_to_rag(")
    add_end = personal.index("    async def remove_directory_from_rag(")
    add = personal[add_start:add_end]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert 'logger.error(f"Error adding directory to RAG: {e}")' in add
    assert "except Exception as e:" in add
    assert "tts_error" not in add

    remove_start = personal.index("    async def remove_directory_from_rag(")
    upload_start = personal.index("    async def upload_files_to_rag(")
    remove = personal[remove_start:upload_start]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert 'logger.error(f"Error removing directory from RAG: {e}")' in remove
    assert "except Exception as e:" in remove
    assert "tts_error" not in remove

    delete_start = personal.index("    async def delete_file_from_rag(")
    delete_end = personal.index("\n    return router", delete_start)
    delete = personal[delete_start:delete_end]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete
    assert 'logger.error(f"Failed to delete file {filepath}: {e}")' in delete
    assert "except Exception as e:" in delete
    assert "except HTTPException:" not in delete
    assert "tts_error" not in delete

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    assert "def tts_error(" not in sessions
    sort_start = sessions.index("    def auto_sort_sessions(")
    sort_end = sessions.index("    async def get_context_info(")
    sort = sessions[sort_start:sort_end]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert 'logger.error(f"Auto-sort LLM call failed: {e}")' in sort
    assert "except Exception as e:" in sort
    assert "tts_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    assert "def tts_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("): memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except Exception as e:" in importer
    assert "tts_error" not in importer
    assert "except HTTPException:" not in importer

    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert "def gallery_error(" not in gallery
    assert "def tts_error(" not in gallery
    replace = gallery[gallery.index("    async def gallery_replace("): gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "tts_error" not in replace
    assert "except HTTPException:" not in replace

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    assert "def tts_error(" not in research
    report = research[research.index("    async def research_report("): research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("): research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("): research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("): research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "tts_error" not in report
    assert "except HTTPException:" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "tts_error" not in detail
    assert "except HTTPException:" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "tts_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "tts_error" not in peek
    assert "except HTTPException:" not in peek

    client = (_REPO / "static" / "js" / "tts-ai.js").read_text(encoding="utf-8")
    fetch_at = client.index("/api/tts/stats")
    window = client[max(0, fetch_at - 200): fetch_at + 500]
    assert "res.ok" not in window
    assert "stats.available" in window
    assert "stats.ready" in window
    assert "stats.speed" in window
    assert "stats.provider" in window
    assert "stats.voice" in window
    assert "stats.detail" not in client
    assert "stats.error" not in client
    assert "tts_error" not in client
    synth_at = client.index("/api/tts/synthesize")
    synth_window = client[synth_at: synth_at + 600]
    assert "error.detail?.message" in synth_window
    assert "data.error" not in synth_window

    settings = (_REPO / "static" / "js" / "settings.js").read_text(encoding="utf-8")
    assert "fetch('/api/tts/clear-cache', { method: 'POST', credentials: 'same-origin' }).catch(function(){});" in settings

    slash = (_REPO / "static" / "js" / "slashCommands.js").read_text(encoding="utf-8")
    slash_at = slash.index("/api/tts/synthesize")
    slash_window = slash[slash_at: slash_at + 800]
    assert "res.ok" in slash_window
    assert "data.error" not in slash_window
    assert "TTS failed (is Kokoro running?)" in slash_window
