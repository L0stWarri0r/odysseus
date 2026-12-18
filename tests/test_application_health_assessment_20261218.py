"""POST /api/image/inpaint diffusion failures must not return exception text.

A failed self-hosted inpaint is HTTP 502 {"error": "Inpaint failed"}.
The exception is logged and is not returned. An HTTPException from the
diffusion client is still passed through. The OpenAI prepare path, the
diffusion timeout, and the upstream non-200 line still leak. TTS, STT,
chat JSON parse, skill markdown, admin wipe, embeddings, personal files,
session auto-sort, memory import, gallery replace, and the research
routes still leak. The inpaint client was not changed.
"""
import logging
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

_REPO = Path(__file__).resolve().parent.parent
_DB_DIR = tempfile.mkdtemp(prefix="odysseus-inpaint-")
os.environ["DATABASE_URL"] = "sqlite:///" + str(Path(_DB_DIR) / "app.db")
os.environ["AUTH_ENABLED"] = "true"
os.environ["LOCALHOST_BYPASS"] = "false"

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from routes.gallery_routes import gallery_error, setup_gallery_routes

_SECRET = "INPAINT_SECRET token=do-not-return"
_ERROR = "Inpaint failed"
_LOG = "Error inpainting image"
_REFUSED = "Parse refused"
_PATH = "/api/image/inpaint"
_BODY = {"_endpoint": "https://diffusion.example", "prompt": "x"}
_DIFFUSION_URL = "https://diffusion.example/v1/images/inpaint"

_router = setup_gallery_routes()


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = {} if payload is None else payload
        self.text = text

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, post_impl, calls):
        self._post_impl = post_impl
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, json=None, **kwargs):
        self._calls.append(url)
        outcome = self._post_impl()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _client(username="alice"):
    app = FastAPI()

    @app.middleware("http")
    async def _stamp_user(request, call_next):
        if username is not None:
            request.state.current_user = username
        return await call_next(request)

    app.include_router(_router)
    return TestClient(app)


def _post(post_impl, username="alice"):
    calls = []

    def _factory(*args, **kwargs):
        return _FakeClient(post_impl, calls)

    with patch("httpx.AsyncClient", _factory), patch(
        "src.url_safety.check_outbound_url", return_value=(True, "")
    ) as guard, patch(
        "routes.gallery_routes.gallery_error", wraps=gallery_error
    ) as spy:
        resp = _client(username).post(_PATH, json=_BODY)
    return resp, calls, guard, spy


def test_inpaint_diffusion_failure_is_502_and_hides_the_secret(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _boom():
        return RuntimeError(_SECRET)

    resp, calls, guard, spy = _post(_boom)

    assert resp.status_code == 502
    assert resp.json() == {"error": _ERROR}
    assert "detail" not in resp.json()
    assert "application/json" in resp.headers["content-type"]
    assert _SECRET not in resp.text
    assert "Inpaint error" not in resp.text
    assert calls == [_DIFFUSION_URL]
    assert guard.called
    assert spy.call_count == 1
    spy.assert_called_once_with(_ERROR, status_code=502)
    assert _LOG in caplog.text
    assert _SECRET in caplog.text
    assert _ERROR not in caplog.text
    assert "Inpaint error" not in caplog.text


def test_inpaint_http_exception_is_reraised(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _refuse():
        return HTTPException(status_code=409, detail=_REFUSED)

    resp, calls, _guard, spy = _post(_refuse)

    assert resp.status_code == 409
    assert resp.json()["detail"] == _REFUSED
    assert "error" not in resp.json()
    assert _ERROR not in resp.text
    assert calls == [_DIFFUSION_URL]
    spy.assert_not_called()
    assert _LOG not in caplog.text
    assert _SECRET not in caplog.text
    assert _SECRET not in resp.text


def test_inpaint_success_stays_200(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _ok():
        return _FakeResponse(status_code=200, payload={"image": "ok"})

    resp, calls, _guard, spy = _post(_ok)

    assert resp.status_code == 200
    assert resp.json() == {"image": "ok"}
    assert "error" not in resp.json()
    assert calls == [_DIFFUSION_URL]
    spy.assert_not_called()
    assert _LOG not in caplog.text
    assert _SECRET not in resp.text
    assert _SECRET not in caplog.text


def test_inpaint_timeout_stays_504(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _slow():
        return httpx.TimeoutException("slow")

    resp, calls, _guard, spy = _post(_slow)

    assert resp.status_code == 504
    assert resp.json()["detail"] == "Inpaint request timed out (120s)"
    assert "error" not in resp.json()
    assert calls == [_DIFFUSION_URL]
    spy.assert_not_called()
    assert _LOG not in caplog.text
    assert _SECRET not in resp.text


def test_inpaint_upstream_non_200_stays_raised(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _upstream():
        return _FakeResponse(status_code=418, text="upstream-secret")

    resp, calls, _guard, spy = _post(_upstream)

    assert resp.status_code == 418
    assert "Inpaint failed:" in resp.json()["detail"]
    assert "upstream-secret" in resp.json()["detail"]
    assert "error" not in resp.json()
    assert calls == [_DIFFUSION_URL]
    spy.assert_not_called()
    assert _LOG not in caplog.text
    assert _SECRET not in resp.text


def test_anonymous_inpaint_is_401_before_diffusion(caplog):
    caplog.set_level(logging.ERROR, logger="routes.gallery_routes")

    def _boom():
        return RuntimeError(_SECRET)

    resp, calls, guard, spy = _post(_boom, username=None)

    assert resp.status_code == 401
    assert resp.json()["detail"] == "Not authenticated"
    assert resp.status_code != 502
    assert calls == []
    guard.assert_not_called()
    spy.assert_not_called()
    assert _LOG not in caplog.text
    assert _SECRET not in caplog.text
    assert _SECRET not in resp.text


def test_inpaint_keeps_the_fixed_sentence_and_leaves_neighbors():
    gallery = (_REPO / "routes" / "gallery_routes.py").read_text(encoding="utf-8")
    assert gallery.count("def gallery_error(") == 1
    assert gallery.count('gallery_error("Inpaint failed", status_code=502)') == 1
    assert gallery.count('gallery_error("Failed to prepare OpenAI request"') == 0
    assert gallery.count("def tts_error(") == 0
    assert gallery.count("def stt_error(") == 0
    assert gallery.count("def chat_error(") == 0
    assert gallery.count("def skill_error(") == 0
    assert gallery.count("from fastapi.responses import") == 1
    assert "from fastapi.responses import JSONResponse" in gallery
    assert "\ndef gallery_error(" in gallery
    assert "    def gallery_error(" not in gallery
    assert gallery[: gallery.index("def gallery_error(")].rstrip().endswith("return safe_name")
    assert gallery.index("def gallery_error(") < gallery.index("def setup_gallery_routes(")
    helper = gallery[gallery.index("def gallery_error("): gallery.index("def setup_gallery_routes(")]
    assert "status_code: int = 500" in helper
    assert "return JSONResponse(status_code=status_code, content=payload)" in helper
    assert "HTTPException" not in helper

    inpaint = gallery[gallery.index("    async def inpaint_proxy("): gallery.index("    async def harmonize_image(")]
    openai = inpaint[: inpaint.index("# Self-hosted diffusion server path")]
    diffusion = inpaint[inpaint.index("# Self-hosted diffusion server path"):]
    assert 'raise HTTPException(400, f"Failed to prepare OpenAI request: {e}")' in openai
    assert "except HTTPException:" in openai
    assert "except Exception as e:" in openai
    assert "gallery_error" not in openai
    assert 'raise HTTPException(504, "OpenAI inpaint timed out (120s)")' in openai
    assert diffusion.count("except HTTPException:") == 1
    assert "except Exception as e:" not in diffusion
    assert "except Exception:" in diffusion
    assert 'logger.exception("Error inpainting image")' in diffusion
    assert 'return gallery_error("Inpaint failed", status_code=502)' in diffusion
    assert 'raise HTTPException(502, f"Inpaint error: {str(e)}")' not in diffusion
    assert 'raise HTTPException(504, "Inpaint request timed out (120s)")' in diffusion
    assert 'raise HTTPException(r.status_code, f"Inpaint failed: {r.text[:200]}")' in diffusion
    assert "Inpaint error" not in inpaint

    replace = gallery[gallery.index("    async def gallery_replace("): gallery.index("    async def gallery_rename(")]
    assert 'raise HTTPException(500, f"DB commit failed: {e}")' in replace
    assert "except Exception as e:" in replace
    assert "gallery_error" not in replace
    assert "except HTTPException:" not in replace

    delete = gallery[gallery.index("    async def delete_gallery_image("): gallery.index("    async def inpaint_proxy(")]
    assert "raise HTTPException(500, str(e))" in delete
    assert "except Exception as e:" in delete
    assert "gallery_error" not in delete

    tts = (_REPO / "routes" / "tts_routes.py").read_text(encoding="utf-8")
    assert "def tts_error(" not in tts
    assert 'logger.exception("Error clearing TTS cache")' not in tts
    assert 'logger.exception("Error synthesizing speech")' not in tts
    assert 'logger.exception("Error reading TTS stats")' not in tts
    assert 'logger.error(f"Failed to get TTS stats: {e}")' in tts
    assert 'logger.error(f"Synthesis error: {e}", exc_info=True)' in tts
    assert 'detail={"message": f"Synthesis failed: {str(e)}"}' in tts
    assert 'logger.error(f"Failed to clear cache: {e}")' in tts
    assert tts.count("raise HTTPException(status_code=500, detail=str(e))") == 2

    stats = tts[tts.index("    async def get_tts_stats("): tts.index("    async def synthesize_speech(")]
    assert "except Exception as e:" in stats
    assert 'logger.error(f"Failed to get TTS stats: {e}")' in stats
    assert "raise HTTPException(status_code=500, detail=str(e))" in stats
    assert "except HTTPException:" not in stats
    assert "tts_error" not in stats

    synthesize = tts[tts.index("    async def synthesize_speech("): tts.index("    async def clear_tts_cache(")]
    assert synthesize.count("except HTTPException:") == 1
    assert "except Exception as e:" in synthesize
    assert 'logger.error(f"Synthesis error: {e}", exc_info=True)' in synthesize
    assert 'detail={"message": f"Synthesis failed: {str(e)}"}' in synthesize
    assert "tts_error" not in synthesize
    assert 'logger.exception("Error synthesizing speech")' not in synthesize

    clear = tts[tts.index("    async def clear_tts_cache("): tts.index("    return router")]
    assert "except HTTPException:" not in clear
    assert "except Exception as e:" in clear
    assert 'logger.error(f"Failed to clear cache: {e}")' in clear
    assert "raise HTTPException(status_code=500, detail=str(e))" in clear
    assert "tts_error" not in clear
    assert 'logger.exception("Error clearing TTS cache")' not in clear
    assert '{"success": True, "message": "Cache cleared"}' in clear

    stt = (_REPO / "routes" / "stt_routes.py").read_text(encoding="utf-8")
    assert "def stt_error(" not in stt
    assert "def gallery_error(" not in stt
    stt_stats = stt[stt.index("    async def get_stt_stats("): stt.index("    async def transcribe_audio(")]
    assert "except Exception as e:" in stt_stats
    assert 'logger.error(f"Failed to get STT stats: {e}")' in stt_stats
    assert "raise HTTPException(status_code=500, detail=str(e))" in stt_stats
    assert "except HTTPException:" not in stt_stats
    transcribe = stt[stt.index("    async def transcribe_audio("): stt.index("    return router")]
    assert "except HTTPException:" in transcribe
    assert "except Exception as e:" in transcribe
    assert 'logger.error(f"Transcription error: {e}", exc_info=True)' in transcribe
    assert 'detail={"message": f"Transcription failed: {str(e)}"}' in transcribe
    assert "gallery_error" not in transcribe

    chat = (_REPO / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    assert "def chat_error(" not in chat
    assert "def gallery_error(" not in chat
    stream_start = chat.index("    async def chat_stream(")
    form_at = chat.index("        form_data = await request.form()", stream_start)
    parse_region = chat[stream_start:form_at]
    assert "except json.JSONDecodeError as e:" in parse_region
    assert 'raise HTTPException(400, f"Invalid JSON: {e}")' in parse_region
    assert "except Exception as e:" in parse_region
    assert 'raise HTTPException(400, f"Request parsing error: {e}")' in parse_region
    assert "except HTTPException:" in parse_region
    assert 'logger.exception("Error decoding chat JSON")' not in parse_region

    rewrite = chat[chat.index("    async def rewrite_message("): chat.index("        return StreamingResponse(stream_rewrite()")]
    assert 'raise HTTPException(400, "Invalid JSON")' in rewrite
    assert "except Exception:" in rewrite
    assert "Invalid JSON: {e}" not in rewrite
    assert "gallery_error" not in rewrite

    skills = (_REPO / "routes" / "skills_routes.py").read_text(encoding="utf-8")
    assert "def skill_error(" not in skills
    saver = skills[skills.index("    async def save_skill_markdown("): skills.index("    async def update_skill(")]
    assert "except Exception as e:" in saver
    assert 'raise HTTPException(400, f"Could not parse SKILL.md: {e}")' in saver
    assert "except HTTPException:" not in saver
    assert 'logger.exception("Error parsing SKILL.md")' not in saver
    assert "gallery_error" not in saver

    wipe_source = (_REPO / "routes" / "admin_wipe_routes.py").read_text(encoding="utf-8")
    assert "def wipe_error(" not in wipe_source
    wipe = wipe_source[wipe_source.index("    def wipe("):]
    assert "        except HTTPException:\n            raise\n" in wipe
    assert "except Exception as e:" in wipe
    assert 'raise HTTPException(500, f"Wipe {kind} failed: {e}")' in wipe
    assert "gallery_error" not in wipe

    embedding = (_REPO / "routes" / "embedding_routes.py").read_text(encoding="utf-8")
    assert "def embedding_error(" not in embedding
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in embedding
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in embedding
    endpoint = embedding[embedding.index("    def set_endpoint("): embedding.index('    @router.delete("/endpoint")')]
    assert 'raise HTTPException(400, f"Endpoint unreachable: {e}")' in endpoint
    assert "except Exception as e:" in endpoint
    assert "except HTTPException:" not in endpoint
    assert "gallery_error" not in endpoint
    download = embedding[embedding.index("    async def download_model("): embedding.index('    @router.get("/models/{model_name:path}/status")')]
    assert 'raise HTTPException(500, f"Download failed: {str(e)}")' in download
    assert "except Exception as e:" in download
    assert "except HTTPException:" not in download
    assert "gallery_error" not in download

    personal = (_REPO / "routes" / "personal_routes.py").read_text(encoding="utf-8")
    assert "def personal_error(" not in personal
    add = personal[personal.index("    async def add_directory_to_rag("): personal.index("    async def remove_directory_from_rag(")]
    assert 'raise HTTPException(500, f"Failed to add directory: {str(e)}")' in add
    assert "gallery_error" not in add
    remove = personal[personal.index("    async def remove_directory_from_rag("): personal.index("    async def upload_files_to_rag(")]
    assert 'raise HTTPException(500, f"Failed to remove directory: {str(e)}")' in remove
    assert "gallery_error" not in remove
    delete_file = personal[personal.index("    async def delete_file_from_rag("): personal.index("\n    return router", personal.index("    async def delete_file_from_rag("))]
    assert 'raise HTTPException(500, f"Failed to delete file: {str(e)}")' in delete_file
    assert "except HTTPException:" not in delete_file
    assert "gallery_error" not in delete_file

    sessions = (_REPO / "routes" / "session_routes.py").read_text(encoding="utf-8")
    assert "def session_error(" not in sessions
    sort = sessions[sessions.index("    def auto_sort_sessions("): sessions.index("    async def get_context_info(")]
    assert 'raise HTTPException(502, f"Auto-sort failed: {str(e)}")' in sort
    assert "gallery_error" not in sort

    memory = (_REPO / "routes" / "memory_routes.py").read_text(encoding="utf-8")
    assert "def memory_error(" not in memory
    importer = memory[memory.index("    async def import_memories_from_file("): memory.index("    def pin_memory(")]
    assert 'raise HTTPException(502, f"LLM extraction failed: {str(e)}")' in importer
    assert "except HTTPException:" not in importer
    assert "gallery_error" not in importer

    research = (_REPO / "routes" / "research_routes.py").read_text(encoding="utf-8")
    assert "def research_error(" not in research
    report = research[research.index("    async def research_report("): research.index("    class HideImageRequest")]
    detail = research[research.index("    async def research_detail("): research.index("    async def research_archive(")]
    archive = research[research.index("    async def research_archive("): research.index("    async def research_delete(")]
    peek = research[research.index("    async def research_result_peek("): research.index("    async def research_spinoff(")]
    assert 'raise HTTPException(500, f"Report generation failed: {e}")' in report
    assert "except HTTPException:" not in report
    assert "gallery_error" not in report
    assert 'raise HTTPException(500, f"Failed to read research: {e}")' in detail
    assert "gallery_error" not in detail
    assert 'raise HTTPException(500, f"Failed to update research: {e}")' in archive
    assert "gallery_error" not in archive
    assert "if p.exists():" in peek
    assert 'd = json.loads(p.read_text(encoding="utf-8"))' in peek
    assert "gallery_error" not in peek

    client = (_REPO / "static" / "js" / "editor" / "ai-inpaint.js").read_text(encoding="utf-8")
    assert "errBody.detail || errBody.error" in client
    assert "gallery_error" not in client

    tts_client = (_REPO / "static" / "js" / "tts-ai.js").read_text(encoding="utf-8")
    assert "error.detail?.message" in tts_client
    settings = (_REPO / "static" / "js" / "settings.js").read_text(encoding="utf-8")
    assert "fetch('/api/tts/clear-cache', { method: 'POST', credentials: 'same-origin' }).catch(function(){});" in settings
    slash = (_REPO / "static" / "js" / "slashCommands.js").read_text(encoding="utf-8")
    assert "TTS failed (is Kokoro running?)" in slash
