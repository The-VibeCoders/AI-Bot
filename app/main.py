import os
import json
import uuid
import tempfile
import shutil
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.core.agent import LocalDoremonMaster
from app.core.config import ALLOWED_ORIGINS, BASE_DIR, HOST, IMAGES_DIR, LOCAL_USER, PDFS_DIR, PORT
from app.core.logging_config import get_logger, setup_logging
from app.core.modules import get_enabled_modules, is_module_enabled, require_module
from app.core.providers import key_store
from app.core.providers.base import sanitize_error
from app.core.security import get_current_user_id, is_valid_session_id, resolve_within, safe_filename
from app.core.tenancy import RateLimiter, TenancyStore, origin_allowed
from app.services.image_editing import image_editor
from app.services import pdf_preview
import httpx
import re
import threading

setup_logging()
logger = get_logger("main")

app = FastAPI(title="Doremon Local AI Modular", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def widget_cors_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/v1/widget/"):
        origin = request.headers.get("Origin")
        if request.method == "OPTIONS" and request.headers.get("Access-Control-Request-Method"):
            headers = {
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, X-API-Key, Authorization",
                "Vary": "Origin",
            }
            if origin:
                headers["Access-Control-Allow-Origin"] = origin
            return Response(status_code=204, headers=headers)
        response = await call_next(request)
        allowed_origin = getattr(request.state, "widget_cors_origin", None)
        if allowed_origin:
            response.headers["Access-Control-Allow-Origin"] = allowed_origin
            response.headers["Vary"] = "Origin"
        return response
    return await call_next(request)

bot = LocalDoremonMaster()
tenancy = TenancyStore()
rate_limiter = RateLimiter()

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

@app.get("/")
def index():
    return FileResponse(
        os.path.join(BASE_DIR, "static", "index.html"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
def health():
    enabled = sorted(get_enabled_modules())
    ollama_ok = False
    try:
        r = httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.0)
        ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False

    cuda_available = False
    vram_gb = 0.0
    if bot._img_service is not None:
        cuda_available = bot._img_service.device == "cuda"
        vram_gb = round(bot._img_service.vram_gb, 2)

    chromadb_records = 0
    if is_module_enabled("rag"):
        try:
            chromadb_records = bot.db.collection.count()
        except Exception:
            chromadb_records = 0

    return {
        "status": "ok",
        "enabled_modules": enabled,
        "chromadb_records": chromadb_records,
        "ollama_reachable": ollama_ok,
        "cuda_available": cuda_available,
        "vram_gb": vram_gb,
        "configured_providers": [p["name"] for p in bot.provider_manager.list_providers()],
    }

class ModelAddRequest(BaseModel):
    model_id: str
    provider: str = "ollama"
    api_key: str | None = None


class RemoveModelRequest(BaseModel):
    model_id: str


class ProviderAddRequest(BaseModel):
    name: str
    type: str = "openai_compatible"
    api_key: str
    base_url: str | None = None


@app.get("/chat")
def chat(message: str = Query(...), session_id: str = Query(None), attachments: str = Query(None)):
    if session_id in ("null", "undefined", ""):
        session_id = None
    def event_stream():
        try:
            # Pass attachments to chat_stream
            for event in bot.chat_stream(user_id=LOCAL_USER, user_msg=message, session_id=session_id, attachments=attachments):
                yield f"data: {event}\n\n"
        finally:
            yield "data: [DONE]\n\n"
    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/cancel")
def cancel_stream(session_id: str = Query(...)):
    if session_id in ("null", "undefined", ""):
        return {"message": "Invalid session ID"}
    bot.cancel_stream(session_id)
    return {"message": "Stream cancelled"}

@app.get("/models")
def list_models():
    raw = bot.get_available_models()
    cloud = []
    local = []
    for m in raw:
        prefix, raw_id = m.split(":", 1) if ":" in m else (None, m)
        if prefix and key_store.get_provider_for_model(raw_id):
            cloud.append(m)
        else:
            local.append(m)
    statuses = bot.get_model_statuses()
    status_map = {s["model_id"]: s for s in statuses}
    return {
        "models": raw,
        "active": bot.get_current_model(LOCAL_USER),
        "cloud": cloud,
        "local": local,
        "router_status": status_map,
    }


class ModelBudgetRequest(BaseModel):
    model_id: str
    tpm_limit: int | None = None
    daily_limit: int | None = None


@app.get("/models/status")
def models_status(force_refresh: bool = Query(False)):
    statuses = bot.get_model_statuses(force_refresh=force_refresh)
    available = [s["model_id"] for s in statuses]
    recommended = bot.model_router.select_best(
        candidates=available,
        needed_tokens=512,
        provider_manager=bot.provider_manager,
    ) if available else None
    return {
        "active": bot.get_current_model(LOCAL_USER),
        "recommended": recommended["model_id"] if recommended else None,
        "models": statuses,
    }


@app.post("/models/reset-cooldown")
def reset_model_cooldown(model_id: str = Query(None)):
    bot.model_router.reset_cooldown(model_id or None)
    return {"message": f"Cooldown reset for {model_id or 'all models'}."}


@app.post("/models/budget")
def set_model_budget(req: ModelBudgetRequest):
    if not req.model_id.strip():
        raise HTTPException(status_code=400, detail="model_id is required")
    bot.model_router.set_model_budget(req.model_id.strip(), req.tpm_limit, req.daily_limit)
    return {"status": bot.model_router.get_model_status(req.model_id.strip())}

@app.post("/models/switch")
def switch_model(model: str = Query(...), session_id: str = Query(None)):
    if session_id in ("null", "undefined", ""):
        session_id = None
    msg = bot.switch_model(user_id=LOCAL_USER, model_name=model, session_id=session_id)
    return {"message": msg, "active": bot.get_current_model(LOCAL_USER)}

@app.post("/models/add")
def add_model(req: ModelAddRequest):
    if req.provider == "ollama":
        try:
            import ollama
            ollama.pull(req.model_id)
            return {"message": f"Successfully pulled model {req.model_id}"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to pull model: {e}")
        finally:
            bot.invalidate_model_cache()
    else:
        pinfo = bot.provider_manager.list_providers()
        known = {p["name"] for p in pinfo}
        if req.provider not in known:
            raise HTTPException(status_code=400, detail=f"Provider '{req.provider}' not found. Add it first via POST /providers/add")
        bot.provider_manager.save_key(req.provider, req.model_id, req.api_key)
        bot.invalidate_model_cache()
        return {"message": f"Added {req.provider}:{req.model_id}"}

@app.post("/models/remove")
def remove_model(req: RemoveModelRequest):
    ok = bot.provider_manager.remove_model(req.model_id)
    if ok:
        bot.invalidate_model_cache()
        return {"message": f"Removed {req.model_id}"}
    raise HTTPException(status_code=404, detail="Model not found")

@app.get("/providers")
def list_providers():
    return {"providers": bot.provider_manager.list_providers()}

@app.post("/providers/add")
def add_provider(req: ProviderAddRequest):
    name = req.name.strip().lower()
    if not name:
        raise HTTPException(status_code=400, detail="Provider name required")
    if name == "ollama":
        raise HTTPException(status_code=400, detail="Cannot override built-in local provider 'ollama'")
    supported = ("openai", "anthropic", "openai_compatible", "gemini", "mistral", "cohere")
    if req.type not in supported:
        raise HTTPException(status_code=400, detail=f"Unsupported provider type '{req.type}'. Supported: {', '.join(supported)}")
    if req.type == "openai_compatible" and not (req.base_url and req.base_url.strip()):
        raise HTTPException(status_code=400, detail="Base URL is required for openai_compatible providers")
    bot.provider_manager.save_provider(name, req.type, req.api_key, req.base_url.strip() if req.base_url else None)
    detected = []
    warning = None
    try:
        detected = bot.provider_manager.detect_models(req.type, req.api_key, req.base_url.strip() if req.base_url else None)
        for m in detected:
            key_store.save_key(name, m, req.api_key)
    except Exception as e:
        warning = sanitize_error(str(e))
    bot.invalidate_model_cache()
    resp = {"message": f"Provider '{name}' added", "name": name, "type": req.type, "detected_models": detected}
    if warning:
        resp["warning"] = warning
    return resp

@app.post("/providers/remove")
def remove_provider(name: str = Query(...)):
    name = name.strip().lower()
    if name == "ollama":
        raise HTTPException(status_code=400, detail="Cannot remove built-in local provider 'ollama'")
    ok = bot.provider_manager.remove_provider(name)
    if ok:
        bot.invalidate_model_cache()
        return {"message": f"Provider '{name}' removed"}
    raise HTTPException(status_code=404, detail=f"Provider '{name}' not found")


@app.post("/models/pull")
def pull_ollama_model(model_id: str = Query(...)):
    """Pull an Ollama model (local or cloud) in the background."""
    def pull_model():
        try:
            import ollama
            ollama.pull(model_id)
            bot.invalidate_model_cache()
        except Exception as e:
            # Log error but don't crash the background thread
            logger.error("Error pulling model %s: %s", model_id, e)
    
    # Run pull in background thread to avoid blocking the API response
    thread = threading.Thread(target=pull_model, daemon=True)
    thread.start()
    
    return {"message": f"Pull started for {model_id}. This may take a while."}

SUPPORTED_UPLOAD_EXTS = {'.pdf', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.txt', '.py', '.js', '.ts', '.html', '.css', '.json', '.md', '.csv', '.xml', '.yaml', '.yml', '.sh', '.bat', '.ps1'}
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")


def _validate_image_filepath(filepath: str) -> str:
    """Allow image operations only on image files inside temp, uploads, or images library."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in image_editor.SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail="Unsupported image format")
    for allowed_dir in (tempfile.gettempdir(), UPLOADS_DIR, IMAGES_DIR):
        try:
            return resolve_within(allowed_dir, filepath)
        except ValueError:
            continue
    raise HTTPException(status_code=400, detail="File path is outside allowed directories")


@app.post("/upload")
async def upload_file(file: UploadFile = File(...), session_id: str = Query(None)):
    if session_id in ("null", "undefined", ""):
        session_id = None

    try:
        original_name = safe_filename(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    ext = os.path.splitext(original_name)[1].lower()
    if ext not in SUPPORTED_UPLOAD_EXTS:
        return {"success": False, "message": f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_UPLOAD_EXTS))}", "attachment": None}

    os.makedirs(UPLOADS_DIR, exist_ok=True)
    filename = f"{uuid.uuid4().hex[:8]}_{original_name}"
    try:
        upload_path = resolve_within(UPLOADS_DIR, os.path.join(UPLOADS_DIR, filename))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid upload path")

    with open(upload_path, "wb") as fh:
        shutil.copyfileobj(file.file, fh)

    sid = session_id or bot.get_active_session(LOCAL_USER)
    msg = ""
    attachment = bot.add_attachment(LOCAL_USER, filename, session_id=sid, display_name=original_name)

    if ext == ".pdf":
        ingest_info = bot.read_legal_pdf_detailed(upload_path, user_id=LOCAL_USER, session_id=sid)
        msg = ingest_info["message"]
        pdf_info = pdf_preview.get_pdf_info(upload_path)
        pdf_info["pdf_status"] = ingest_info["status"]
        pdf_info["char_count"] = ingest_info["char_count"]
        pdf_info["vectorized_chunks"] = ingest_info["vectorized_chunks"]
        thumb_url = pdf_preview.generate_thumbnail(upload_path)
        attachment["pdf_info"] = pdf_info
        attachment["thumbnail_url"] = thumb_url
        attachment["type"] = "pdf"
    elif ext in {'.txt', '.py', '.js', '.ts', '.html', '.css', '.json', '.md', '.csv', '.xml', '.yaml', '.yml', '.sh', '.bat', '.ps1'}:
        try:
            with open(upload_path, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            stored = bot.db.remember("system_document", f"File: {original_name}\n\n{content[:5000]}", user_id=LOCAL_USER, session_id=sid)
            suffix = " (vectorized)" if stored else " (cached for direct reading)"
            msg = f"📄 Read '{original_name}' ({len(content)} bytes){suffix}"
        except Exception as e:
            msg = f"[ERROR] Failed to read file: {e}"
        attachment["type"] = "text"
    elif ext in {'.png', '.jpg', '.jpeg', '.gif', '.webp'}:
        msg = f"🖼️ Image '{original_name}' uploaded ({os.path.getsize(upload_path) / 1024:.1f} KB)"
        attachment["type"] = "image"
        attachment["thumbnail_url"] = f"/uploads/{filename}"
    else:
        msg = f"📎 File '{original_name}' uploaded ({os.path.getsize(upload_path) / 1024:.1f} KB)"

    return {"success": not msg.startswith("[ERROR]"), "message": msg, "attachment": attachment}

@app.get("/uploads/{filename}")
def get_upload(filename: str):
    try:
        clean = safe_filename(filename)
        if clean != filename:
            raise ValueError("Invalid filename")
        filepath = resolve_within(UPLOADS_DIR, os.path.join(UPLOADS_DIR, clean))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if os.path.isfile(filepath):
        return FileResponse(filepath)
    raise HTTPException(status_code=404, detail="File not found")

class ImageEditRequest(BaseModel):
    action: str
    filepath: str | None = None
    x: int | None = None
    y: int | None = None
    width: int | None = None
    height: int | None = None
    degrees: float | None = None
    radius: int | None = None
    factor: float | None = None
    text: str | None = None
    font_size: int | None = None
    color: str | None = None
    border_width: int | None = None
    border_color: str | None = None

class AIEditRequest(BaseModel):
    filepath: str
    prompt: str
    strength: float = 0.6
    seed: int | None = None
    high_quality: bool = True

@app.post("/image/upload", dependencies=[Depends(require_module("images"))])
async def upload_image(file: UploadFile = File(...), user_id: str = Depends(get_current_user_id)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in image_editor.SUPPORTED_FORMATS:
        return {"success": False, "message": f"Unsupported format. Supported: {', '.join(image_editor.SUPPORTED_FORMATS)}"}

    tmp_path = os.path.join(tempfile.gettempdir(), f"upload_{uuid.uuid4().hex[:8]}{ext}")
    with open(tmp_path, "wb") as fh:
        shutil.copyfileobj(file.file, fh)

    return {"success": True, "filepath": tmp_path, "filename": file.filename}

@app.post("/image/edit", dependencies=[Depends(require_module("images"))])
def edit_image(req: ImageEditRequest, user_id: str = Depends(get_current_user_id)):
    if not req.filepath:
        return {"success": False, "message": "filepath required"}
    safe_path = _validate_image_filepath(req.filepath)

    color_tuple = None
    if req.color:
        try:
            parts = req.color.split(',')
            color_tuple = tuple(int(p.strip()) for p in parts)
        except Exception:
            color_tuple = (255, 255, 255)

    border_color_tuple = None
    if req.border_color:
        try:
            parts = req.border_color.split(',')
            border_color_tuple = tuple(int(p.strip()) for p in parts)
        except Exception:
            border_color_tuple = (0, 0, 0)

    actions = {
        "resize": lambda: image_editor.resize(safe_path, req.width or 800, req.height or 600),
        "crop": lambda: image_editor.crop(safe_path, req.x or 0, req.y or 0, req.width or 100, req.height or 100),
        "rotate": lambda: image_editor.rotate(safe_path, req.degrees or 90),
        "flip_horizontal": lambda: image_editor.flip_horizontal(safe_path),
        "flip_vertical": lambda: image_editor.flip_vertical(safe_path),
        "blur": lambda: image_editor.blur(safe_path, req.radius or 2),
        "sharpen": lambda: image_editor.sharpen(safe_path, req.factor or 1.5),
        "brightness": lambda: image_editor.adjust_brightness(safe_path, req.factor or 1.2),
        "contrast": lambda: image_editor.adjust_contrast(safe_path, req.factor or 1.2),
        "grayscale": lambda: image_editor.grayscale(safe_path),
        "text": lambda: image_editor.add_text(safe_path, req.text or "", req.x or 10, req.y or 10,
                                              req.font_size or 24, color_tuple or (255, 255, 255)),
        "border": lambda: image_editor.add_border(safe_path, req.border_width or 5, border_color_tuple or (0, 0, 0)),
    }

    if req.action not in actions:
        return {"success": False, "message": f"Unknown action: {req.action}"}

    result = actions[req.action]()
    if result:
        return {"success": True, "filepath": result}
    return {"success": False, "message": "Edit failed"}

@app.post("/image/ai-edit", dependencies=[Depends(require_module("images"))])
def ai_edit_image(req: AIEditRequest, user_id: str = Depends(get_current_user_id)):
    safe_path = _validate_image_filepath(req.filepath)
    msg, filename = bot.img_service.edit_image(safe_path, req.prompt, req.strength, req.seed, req.high_quality)
    return {"success": bool(filename), "message": msg, "filename": filename}

class DrawRequest(BaseModel):
    prompt: str
    seed: int | None = None

@app.post("/draw", dependencies=[Depends(require_module("images"))])
def draw_image(req: DrawRequest, user_id: str = Depends(get_current_user_id)):
    msg, filename = bot.draw(req.prompt, req.seed)
    return {"success": bool(filename), "message": msg, "filename": filename}

@app.get("/images", dependencies=[Depends(require_module("images"))])
def list_images():
    items = []
    if os.path.isdir(IMAGES_DIR):
        for fname in os.listdir(IMAGES_DIR):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in image_editor.SUPPORTED_FORMATS:
                continue
            fp = os.path.join(IMAGES_DIR, fname)
            if os.path.isfile(fp):
                st = os.stat(fp)
                items.append({
                    "filename": fname,
                    "url": f"/images/{fname}",
                    "size_bytes": st.st_size,
                    "timestamp": st.st_mtime,
                })
    items.sort(key=lambda x: x["timestamp"], reverse=True)
    return {"images": items}


@app.get("/images/{filename}")
def get_image(filename: str):
    try:
        clean = safe_filename(filename)
        if clean != filename:
            raise ValueError("Invalid filename")
        if os.path.splitext(clean)[1].lower() not in image_editor.SUPPORTED_FORMATS:
            raise ValueError("Unsupported image format")
        filepath = resolve_within(IMAGES_DIR, os.path.join(IMAGES_DIR, clean))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image filename")
    if os.path.isfile(filepath):
        return FileResponse(filepath)
    raise HTTPException(status_code=404, detail="Image not found")


class PdfGenerateRequest(BaseModel):
    title: str
    content: str
    filename: str | None = None


@app.post("/pdf/generate", dependencies=[Depends(require_module("pdf_gen"))])
def generate_pdf_route(req: PdfGenerateRequest, user_id: str = Depends(get_current_user_id)):
    msg, filename = bot.create_pdf(req.title, req.content, req.filename)
    return {
        "success": bool(filename),
        "message": msg,
        "filename": filename,
        "url": f"/pdfs/{filename}" if filename else None,
    }


@app.get("/pdfs", dependencies=[Depends(require_module("pdf_gen"))])
def list_generated_pdfs():
    items = []
    if os.path.isdir(PDFS_DIR):
        for fname in os.listdir(PDFS_DIR):
            if not fname.lower().endswith(".pdf"):
                continue
            fp = os.path.join(PDFS_DIR, fname)
            if os.path.isfile(fp):
                st = os.stat(fp)
                items.append({
                    "filename": fname,
                    "url": f"/pdfs/{fname}",
                    "size_bytes": st.st_size,
                    "timestamp": st.st_mtime,
                })
    items.sort(key=lambda x: x["timestamp"], reverse=True)
    return {"pdfs": items}


@app.get("/pdfs/{filename}", dependencies=[Depends(require_module("pdf_gen"))])
def get_generated_pdf(filename: str):
    try:
        clean = safe_filename(filename)
        if clean != filename or not clean.lower().endswith(".pdf"):
            raise ValueError("Invalid PDF filename")
        filepath = resolve_within(PDFS_DIR, os.path.join(PDFS_DIR, clean))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid PDF filename")
    if os.path.isfile(filepath):
        return FileResponse(filepath, media_type="application/pdf", filename=clean)
    raise HTTPException(status_code=404, detail="PDF not found")

@app.get("/memory/stats", dependencies=[Depends(require_module("rag"))])
def memory_stats(user_id: str = Depends(get_current_user_id)):
    records = bot.db.collection.get(where={"user_id": user_id})
    count = len(records.get("ids", [])) if records else 0
    return {"total_records": count}

@app.delete("/memory/wipe", dependencies=[Depends(require_module("rag"))])
def wipe_memory(user_id: str = Depends(get_current_user_id)):
    bot.db.clear(user_id=user_id)
    return {"message": "Memory wiped for your account."}

@app.delete("/memory/context")
def clear_context(session_id: str = Query(None), user_id: str = Depends(get_current_user_id)):
    if session_id in ("null", "undefined", ""):
        session_id = None
    sid = session_id or bot.get_active_session(user_id)
    bot._get_stm(user_id, sid).clear()
    state = bot._get_user_state(user_id)
    if sid in state["sessions"]:
        state["sessions"][sid]["summary"] = ""
    bot.save_session(user_id, sid, force=True)
    return {"message": "Context cleared."}

@app.get("/memory/recent", dependencies=[Depends(require_module("rag"))])
def get_recent_memories(limit: int = 10, user_id: str = Depends(get_current_user_id)):
    memories = bot.db.get_recent(user_id=user_id, limit=limit)
    return {"memories": memories}


class FactCreateRequest(BaseModel):
    content: str
    scope: str = "global"


@app.get("/memory/facts")
def list_facts(scope: str | None = Query(None), user_id: str = Depends(get_current_user_id)):
    return {"facts": bot.get_facts(user_id, scope=scope)}


@app.post("/memory/facts")
def create_fact(req: FactCreateRequest, user_id: str = Depends(get_current_user_id)):
    fact = bot.add_fact(user_id, req.content, scope=req.scope)
    if not fact:
        raise HTTPException(status_code=400, detail="Fact content is required")
    return {"fact": fact}


@app.delete("/memory/facts/{fact_id}")
def delete_fact(fact_id: str, user_id: str = Depends(get_current_user_id)):
    ok = bot.delete_fact(user_id, fact_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Fact not found")
    return {"message": "Fact deleted"}

@app.get("/sessions")
def get_sessions(user_id: str = Depends(get_current_user_id)):
    sessions = bot.list_sessions(user_id)
    return {"sessions": sessions, "active_id": bot.get_active_session(user_id)}

@app.post("/sessions/new")
def new_session(user_id: str = Depends(get_current_user_id)):
    bot.new_session(user_id=user_id)
    return {"message": "Started new chat thread.", "id": bot.get_active_session(user_id)}

@app.post("/sessions/{session_id}")
def load_session(session_id: str, user_id: str = Depends(get_current_user_id)):
    if session_id in ("null", "undefined", ""):
        # Clean up orphaned files with invalid session IDs
        user_dir = os.path.join(BASE_DIR, "sessions", user_id)
        if os.path.exists(user_dir):
            for f in os.listdir(user_dir):
                if f in ("null.json", "undefined.json"):
                    os.remove(os.path.join(user_dir, f))
        return {"message": "Invalid session ID", "messages": []}
    if not is_valid_session_id(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    success = bot.load_session(user_id, session_id)
    if not success:
        return {"message": "Session not found."}
    
    state = bot._get_user_state(user_id)
    session_data = state["sessions"].get(session_id, {"messages": [], "attachments": []})
    messages = session_data["messages"]
    attachments = session_data["attachments"]
    
    return {"message": "Session loaded.", "messages": messages, "attachments": attachments}

class SessionRenameRequest(BaseModel):
    title: str


@app.patch("/sessions/{session_id}")
def rename_session(session_id: str, req: SessionRenameRequest, user_id: str = Depends(get_current_user_id)):
    if not is_valid_session_id(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    title = (req.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title is required")
    if not bot.rename_session(user_id, session_id, title):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": "Session renamed", "id": session_id, "title": title[:120]}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str, user_id: str = Depends(get_current_user_id)):
    if not is_valid_session_id(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID")
    if bot.delete_session(user_id, session_id):
        return {"message": "Session deleted"}
    return {"message": "Session not found"}

# ── Personality & Work Directory & Git Endpoints ────────────────────

class ApproveRequest(BaseModel):
    approved: bool

class SetWorkDirRequest(BaseModel):
    path: str

class SwitchProjectRequest(BaseModel):
    project_id: str

@app.get("/personalities")
def list_personalities():
    from app.personalities.registry import PersonalityRegistry
    personalities = PersonalityRegistry.list()
    return {"personalities": [
        {"id": p.id, "name": p.name, "description": p.description, "icon": p.icon}
        for p in personalities
    ]}

@app.post("/personalities/switch")
def switch_personality(personality_id: str = Query(...)):
    msg = bot.set_personality(LOCAL_USER, personality_id)
    return {"message": msg}

@app.get("/work-dir", dependencies=[Depends(require_module("coding_agent"))])
def get_work_dir():
    return {"work_dir": bot.get_work_dir(LOCAL_USER)}

@app.post("/work-dir/set", dependencies=[Depends(require_module("coding_agent"))])
def set_work_dir(req: SetWorkDirRequest):
    msg = bot.set_work_dir(LOCAL_USER, req.path)
    return {"message": msg}

@app.post("/git/undo", dependencies=[Depends(require_module("coding_agent"))])
def git_undo():
    msg = bot.git_undo(LOCAL_USER)
    return {"message": msg}

@app.post("/git/redo", dependencies=[Depends(require_module("coding_agent"))])
def git_redo():
    msg = bot.git_redo(LOCAL_USER)
    return {"message": msg}

@app.get("/projects", dependencies=[Depends(require_module("coding_agent"))])
def get_projects():
    projects = bot.get_recent_projects(LOCAL_USER)
    return {"projects": projects}

@app.post("/projects/switch", dependencies=[Depends(require_module("coding_agent"))])
def switch_project(req: SwitchProjectRequest):
    projects = bot.get_recent_projects(LOCAL_USER)
    target = next((p for p in projects if p.get("id") == req.project_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Project not found")
    msg = bot.set_work_dir(LOCAL_USER, target["path"])
    return {"message": msg, "path": target["path"]}

@app.delete("/projects/{project_id}", dependencies=[Depends(require_module("coding_agent"))])
def delete_project(project_id: str):
    bot.remove_recent_project(LOCAL_USER, project_id)
    return {"message": "Project removed from recent list"}

@app.post("/approve/{req_id}", dependencies=[Depends(require_module("coding_agent"))])
def approve_tool(req_id: str, req: ApproveRequest):
    if not bot.approve_tool(req_id, req.approved):
        raise HTTPException(status_code=404, detail="Approval request not found or expired")
    return {"message": "Approval recorded"}


# ── Production Multi-Tenancy, API Keys, Metering & Widget Routes ─────

def _extract_api_key(request: Request) -> str | None:
    header_key = request.headers.get("X-API-Key")
    if header_key:
        return header_key.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def _resolve_admin_context(request: Request) -> dict | None:
    """Validate admin API key when provided or when DOREMON_AUTH_REQUIRED=true."""
    from app.core.config import AUTH_REQUIRED
    raw_key = _extract_api_key(request)
    if not raw_key:
        if AUTH_REQUIRED:
            raise HTTPException(status_code=401, detail="API key required")
        return None
    resolved = tenancy.resolve_api_key(raw_key)
    if not resolved or resolved["key_type"] != "admin":
        raise HTTPException(status_code=401, detail="Invalid or revoked admin API key")
    return resolved


def _resolve_widget_context(request: Request) -> dict:
    raw_key = _extract_api_key(request)
    if not raw_key:
        raise HTTPException(status_code=401, detail="Widget API key required")
    resolved = tenancy.resolve_api_key(raw_key)
    if not resolved or resolved["key_type"] != "widget":
        raise HTTPException(status_code=401, detail="Invalid or revoked widget API key")
    tenant = resolved["tenant"]
    origin = request.headers.get("Origin")
    if not origin_allowed(origin, tenant["allowed_origins"]):
        raise HTTPException(status_code=403, detail="Origin not allowed for this widget key")
    if origin:
        request.state.widget_cors_origin = origin
    return resolved


class TenantCreateRequest(BaseModel):
    name: str
    plan: str = "starter"
    allowed_modules: list[str] | None = None
    monthly_token_limit: int = 100000
    monthly_image_limit: int = 50
    allowed_origins: list[str] = []
    rate_limit_rpm: int = 60


class ApiKeyCreateRequest(BaseModel):
    key_type: str = "admin"
    name: str = ""
    bot_id: str | None = None


class BotCreateRequest(BaseModel):
    tenant_id: str | None = None
    name: str
    system_prompt: str = ""
    model: str = "llama3.2"
    greeting: str = "Hi! How can I help you today?"
    primary_color: str = "#6b5bff"
    strict_rag: bool = False


class WidgetChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@app.post("/v1/tenants")
def create_tenant(req: TenantCreateRequest, request: Request):
    _resolve_admin_context(request)
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Tenant name required")
    tenant = tenancy.create_tenant(
        name=req.name,
        plan=req.plan,
        allowed_modules=req.allowed_modules,
        monthly_token_limit=req.monthly_token_limit,
        monthly_image_limit=req.monthly_image_limit,
        allowed_origins=req.allowed_origins,
        rate_limit_rpm=req.rate_limit_rpm,
    )
    return {"tenant": tenant}


@app.get("/v1/tenants")
def list_tenants(request: Request):
    ctx = _resolve_admin_context(request)
    if ctx:
        return {"tenants": [ctx["tenant"]]}
    return {"tenants": tenancy.list_tenants()}


@app.get("/v1/tenants/{tenant_id}")
def get_tenant(tenant_id: str, request: Request):
    ctx = _resolve_admin_context(request)
    if ctx and ctx["tenant_id"] != tenant_id:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied")
    tenant = tenancy.get_tenant(tenant_id)
    if not tenant:
        raise HTTPException(status_code=404, detail="Tenant not found")
    return {"tenant": tenant}


@app.post("/v1/tenants/{tenant_id}/keys")
def create_tenant_key(tenant_id: str, req: ApiKeyCreateRequest, request: Request):
    ctx = _resolve_admin_context(request)
    if ctx and ctx["tenant_id"] != tenant_id:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied")
    if not tenancy.get_tenant(tenant_id):
        raise HTTPException(status_code=404, detail="Tenant not found")
    try:
        key = tenancy.create_api_key(tenant_id, key_type=req.key_type, name=req.name, bot_id=req.bot_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"key": key}


@app.delete("/v1/keys/{key_id}")
def revoke_key(key_id: str, request: Request):
    ctx = _resolve_admin_context(request)
    ok = tenancy.revoke_api_key(key_id, tenant_id=ctx["tenant_id"] if ctx else None)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"message": "API key revoked"}


@app.post("/v1/bots")
def create_bot(req: BotCreateRequest, request: Request):
    ctx = _resolve_admin_context(request)
    target_tenant = ctx["tenant_id"] if ctx else req.tenant_id
    if not target_tenant:
        raise HTTPException(status_code=400, detail="tenant_id is required")
    if ctx and req.tenant_id and req.tenant_id != ctx["tenant_id"]:
        raise HTTPException(status_code=403, detail="Cross-tenant access denied")
    if not tenancy.get_tenant(target_tenant):
        raise HTTPException(status_code=404, detail="Tenant not found")
    created = tenancy.create_bot(
        tenant_id=target_tenant,
        name=req.name,
        system_prompt=req.system_prompt,
        model=req.model,
        greeting=req.greeting,
        primary_color=req.primary_color,
        strict_rag=req.strict_rag,
    )
    return {"bot": created}


@app.get("/v1/bots")
def list_bots(request: Request, tenant_id: str | None = Query(None)):
    ctx = _resolve_admin_context(request)
    if ctx:
        if tenant_id and tenant_id != ctx["tenant_id"]:
            raise HTTPException(status_code=403, detail="Cross-tenant access denied")
        target = ctx["tenant_id"]
    else:
        if not tenant_id:
            raise HTTPException(status_code=400, detail="tenant_id query parameter required")
        target = tenant_id
    return {"bots": tenancy.list_bots(target)}


@app.get("/v1/bots/{bot_id}/usage")
def get_bot_usage(bot_id: str, request: Request, tenant_id: str | None = Query(None)):
    ctx = _resolve_admin_context(request)
    target = ctx["tenant_id"] if ctx else tenant_id
    if not target:
        raise HTTPException(status_code=400, detail="tenant_id is required")
    if not tenancy.get_bot(target, bot_id):
        raise HTTPException(status_code=404, detail="Bot not found for this tenant")
    return tenancy.get_usage_summary(target, bot_id=bot_id)


@app.get("/v1/widget/config")
def widget_config(request: Request):
    ctx = _resolve_widget_context(request)
    tenant = ctx["tenant"]
    bot_info = tenancy.get_bot(tenant["id"], ctx["bot_id"])
    if not bot_info:
        raise HTTPException(status_code=404, detail="Widget bot not found")
    return {
        "name": bot_info["name"],
        "greeting": bot_info["greeting"],
        "primary_color": bot_info["primary_color"],
    }


@app.post("/v1/widget/chat")
def widget_chat(req: WidgetChatRequest, request: Request):
    ctx = _resolve_widget_context(request)
    tenant = ctx["tenant"]
    bot_info = tenancy.get_bot(tenant["id"], ctx["bot_id"])
    if not bot_info:
        raise HTTPException(status_code=404, detail="Widget bot not found")

    if "chat" not in tenant["allowed_modules"]:
        raise HTTPException(status_code=403, detail="Chat module not enabled for this tenant")

    allowed, retry_after = rate_limiter.allow(f"{tenant['id']}:{ctx['id']}", rpm=tenant["rate_limit_rpm"])
    if not allowed:
        raise HTTPException(status_code=429, detail=f"Rate limit exceeded. Retry in {retry_after}s.")

    # Enforce monthly token quota
    usage = tenancy.get_usage_summary(tenant["id"])
    used_tokens = usage["totals"].get("chat_tokens", 0)
    if tenant["monthly_token_limit"] > 0 and used_tokens >= tenant["monthly_token_limit"]:
        raise HTTPException(status_code=429, detail="Monthly token quota exceeded")

    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message is required")

    sid = req.session_id if is_valid_session_id(req.session_id) else f"w_{uuid.uuid4().hex[:16]}"
    scoped_user = f"{tenant['id']}__{bot_info['id']}"

    # Replay recent multi-turn history scoped strictly to this tenant + bot
    existing = bot.store.load_session(scoped_user, sid)
    history = list(existing.get("messages", [])) if existing else []

    rag_block = ""
    if bot_info.get("strict_rag") and "rag" in tenant["allowed_modules"] and is_module_enabled("rag"):
        try:
            from app.utils.compat import embed_or_none
            qvec = embed_or_none(message)
            if qvec:
                recalled = bot.db.recall(user_id=scoped_user, query_vector=qvec, limit=4)
                if recalled and recalled != "No past memory available yet.":
                    rag_block = (
                        "\n\n[Tenant Knowledge Base]\n"
                        "Answer ONLY using the context below when possible. "
                        "If the answer is not present, state clearly that you do not have that information.\n\n"
                        f"{recalled}"
                    )
        except Exception as e:
            logger.warning("Widget scoped RAG failed for %s: %s", scoped_user, e)

    try:
        from app.core.config import STM_WINDOW
        provider = bot.provider_manager.get_provider(bot_info["model"])
        sys_prompt = (bot_info["system_prompt"] or f"You are {bot_info['name']}, a helpful website assistant.") + rag_block
        msgs = [{"role": "system", "content": sys_prompt}] + history[-STM_WINDOW:] + [{"role": "user", "content": message}]
        chunks = list(provider.chat_stream(messages=msgs, stream=True))
        reply = "".join(chunks).strip()
    except Exception as e:
        raise HTTPException(status_code=502, detail=sanitize_error(str(e)))

    # Persist full widget transcript (never truncated)
    history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": reply}])
    title = next((m["content"][:30] + "..." for m in history if m["role"] == "user"), bot_info["name"])
    bot.store.save_session(user_id=scoped_user, session_id=sid, title=title, messages=history, attachments=[])

    est_tokens = max(1, (len(message) + len(reply)) // 4)
    tenancy.record_usage(tenant["id"], "chat_tokens", units=est_tokens, bot_id=bot_info["id"])
    return {"session_id": sid, "reply": reply, "tokens_estimated": est_tokens}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)