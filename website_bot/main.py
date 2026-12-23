import hashlib
import html
import hmac
import json
import os
import re
import uuid
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from website_bot import llm
from website_bot.auth import SlidingRateLimiter, hash_ip, origin_allowed
from website_bot.config import (
    ADMIN_API_KEY,
    AUTH_REQUIRED,
    BASE_DIR,
    COOKIE_SECURE,
    MAX_HISTORY_TURNS,
    MIN_KNOWLEDGE_SCORE,
    RATE_LIMIT_BOT_RPM,
    RATE_LIMIT_IP_RPM,
    RATE_LIMIT_SESSION_RPM,
)
from website_bot.knowledge import retrieve_knowledge
from website_bot.policy import (
    build_system_prompt,
    classify_and_check_input,
    extract_allowed_contacts,
    sanitize_page_title,
    sanitize_page_url,
    scrub_output,
)
from website_bot.store import WebsiteBotStore

STATIC_DIR = os.path.join(BASE_DIR, "static")
SESSION_COOKIE = "wb_admin_session"
_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def create_app(
    db_path: str | None = None,
    llm_fn: Callable[[list[dict], int], tuple[str, int]] | None = None,
) -> FastAPI:
    app = FastAPI(title="Website Inquiry Bot", version="1.0.0")
    store = WebsiteBotStore(db_path=db_path)
    limiter = SlidingRateLimiter()
    call_llm = llm_fn or llm.generate_reply

    app.state.store = store
    app.state.limiter = limiter

    try:
        store.prune_expired_conversations()
    except Exception:
        pass

    def _public_origin(request: Request) -> str:
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0].strip().lower()
        host = (request.headers.get("x-forwarded-host") or request.url.netloc).split(",")[0].strip().lower()
        if proto not in ("http", "https"):
            proto = request.url.scheme
        return f"{proto}://{host}"

    @app.middleware("http")
    async def security_and_cors_middleware(request: Request, call_next):
        path = request.url.path
        origin = request.headers.get("Origin")
        server_origin = _public_origin(request)

        if path.startswith("/v1/widget/") and request.method == "OPTIONS":
            allowed_pool = store.list_all_enabled_origins()
            if origin and origin_allowed(origin, allowed_pool, same_origin=server_origin):
                return Response(
                    status_code=204,
                    headers={
                        "Access-Control-Allow-Origin": origin,
                        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                        "Access-Control-Allow-Headers": "Content-Type, X-API-Key",
                        "Vary": "Origin",
                    },
                )
            return Response(status_code=403)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        if path.startswith("/chat/"):
            # Allow embedding only on configured bot origins when present
            slug = path.split("/chat/", 1)[1].split("/", 1)[0]
            bot = store.get_bot_by_slug(slug)
            ancestors = ["'self'"]
            if bot:
                for entry in bot.get("allowed_origins") or []:
                    if entry == "*":
                        ancestors = ["*"]
                        break
                    if entry.startswith(("http://", "https://")):
                        ancestors.append(entry)
                    else:
                        ancestors.append(f"https://{entry}")
            response.headers["Content-Security-Policy"] = (
                f"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                f"img-src 'self' data: https:; connect-src 'self'; frame-ancestors {' '.join(ancestors)}"
            )
        else:
            response.headers.setdefault("X-Frame-Options", "DENY")
            if path.startswith("/admin"):
                response.headers.setdefault(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
                )

        allowed_origin = getattr(request.state, "widget_cors_origin", None)
        if allowed_origin:
            response.headers["Access-Control-Allow-Origin"] = allowed_origin
            response.headers["Vary"] = "Origin"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ── Auth Helpers ─────────────────────────────────────────────────

    def _require_admin(request: Request, check_csrf: bool = True) -> dict:
        if ADMIN_API_KEY:
            header_key = (request.headers.get("X-API-Key") or "").strip()
            if header_key and hmac.compare_digest(header_key, ADMIN_API_KEY):
                return {"actor": "api_key"}

        cookie_token = request.cookies.get(SESSION_COOKIE)
        sess = store.resolve_admin_session(cookie_token)
        if sess:
            if check_csrf and request.method in ("POST", "PATCH", "PUT", "DELETE"):
                sent_csrf = (request.headers.get("X-CSRF-Token") or "").strip()
                if not sent_csrf or not hmac.compare_digest(sent_csrf, sess["csrf_token"]):
                    raise HTTPException(status_code=403, detail="Invalid CSRF token")
            return {"actor": sess["email"], "csrf_token": sess["csrf_token"], "admin_id": sess["admin_id"]}

        if not AUTH_REQUIRED:
            return {"actor": "local_dev"}
        raise HTTPException(status_code=401, detail="Admin authentication required")

    def _resolve_widget_bot(request: Request, slug: str | None = None) -> dict:
        server_origin = _public_origin(request)
        origin = request.headers.get("Origin")
        raw_key = (request.headers.get("X-API-Key") or "").strip()

        bot = None
        if raw_key:
            bot = store.get_bot_by_widget_key(raw_key)
        elif slug:
            bot = store.get_bot_by_slug(slug)

        if not bot:
            raise HTTPException(status_code=401, detail="Invalid or missing widget credentials")
        if not bot.get("enabled"):
            raise HTTPException(status_code=403, detail="This bot is currently disabled")

        # Cross-origin requests MUST pass the bot's fail-closed allowlist.
        if origin:
            if not origin_allowed(origin, bot.get("allowed_origins"), same_origin=server_origin):
                raise HTTPException(status_code=403, detail="Origin not allowed for this bot")
            request.state.widget_cors_origin = origin
        elif not slug:
            # Key-based browser/API calls without Origin are allowed only when caller is same-host or explicitly allowlisted.
            # Keep strict by rejecting empty Origin if allowlist doesn't include '*'.
            referer = request.headers.get("Referer") or ""
            ref_origin = ""
            if referer.startswith(("http://", "https://")):
                parts = referer.split("/", 3)
                ref_origin = "/".join(parts[:3]).lower()
            if ref_origin:
                if not origin_allowed(ref_origin, bot.get("allowed_origins"), same_origin=server_origin):
                    raise HTTPException(status_code=403, detail="Origin not allowed for this bot")
            elif "*" not in (bot.get("allowed_origins") or []):
                raise HTTPException(status_code=403, detail="Origin header required for this bot")
        return bot

    # ── Public Pages ─────────────────────────────────────────────────

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "website_bot"}

    @app.get("/chat/{slug}")
    def hosted_chat(slug: str):
        if not store.get_bot_by_slug(slug):
            raise HTTPException(status_code=404, detail="Bot not found")
        return FileResponse(os.path.join(STATIC_DIR, "chat.html"), headers={"Cache-Control": "no-store"})

    @app.get("/admin")
    def admin_page():
        return FileResponse(os.path.join(STATIC_DIR, "admin.html"), headers={"Cache-Control": "no-store"})

    # ── Public Widget Endpoints (Strict, Zero Tools) ─────────────────

    @app.get("/v1/widget/config")
    def widget_config(request: Request, bot_slug: str | None = None):
        bot = _resolve_widget_bot(request, slug=bot_slug)
        return {
            "name": bot["name"],
            "company_name": bot["company_name"],
            "greeting": bot["greeting"],
            "primary_color": bot["primary_color"],
            "public_contact_text": bot["public_contact_text"],
            "public_contact_url": bot["public_contact_url"] if bot["public_contact_url"].startswith(("http://", "https://")) else "",
            "allowed_topics": ["Services & Client Inquiries", "Careers & Job Openings", "General Inquiries"],
        }

    class WidgetChatRequest(BaseModel):
        message: str
        session_id: str | None = None
        bot_slug: str | None = None
        page_url: str | None = None
        page_title: str | None = None

    @app.post("/v1/widget/chat")
    def widget_chat(req: WidgetChatRequest, request: Request):
        bot = _resolve_widget_bot(request, slug=req.bot_slug)
        raw_sid = (req.session_id or "").strip()
        visitor_sid = raw_sid if _SESSION_ID_RE.match(raw_sid) else f"v_{uuid.uuid4().hex[:18]}"
        client_ip = request.client.host if request.client else "unknown"
        ip_h = hash_ip(client_ip)

        # Dual/triple sliding-window rate limit (IP + session + bot)
        ok, retry_after = limiter.check_many([
            (f"ip:{bot['id']}:{ip_h}", RATE_LIMIT_IP_RPM),
            (f"sid:{bot['id']}:{visitor_sid}", RATE_LIMIT_SESSION_RPM),
            (f"bot:{bot['id']}", RATE_LIMIT_BOT_RPM),
        ])
        if not ok:
            raise HTTPException(status_code=429, detail=f"Too many messages. Please retry in {retry_after}s.")

        # Daily per-bot message quota
        if store.count_messages_last_24h(bot["id"]) >= bot["daily_msg_limit"]:
            raise HTTPException(status_code=429, detail="Daily inquiry limit reached. Please contact us directly.")

        # Layer 1: Pre-LLM scope & sensitive-info gate
        decision = classify_and_check_input(req.message, max_input_chars=bot["max_input_chars"])
        conv_id = store.get_or_create_conversation(bot["id"], visitor_sid, ip_h, decision.intent)

        if not decision.allowed:
            refusal = bot["refusal_message"]
            store.record_turn(bot["id"], conv_id, (req.message or "")[:500], refusal, "refused", refused=True, tokens_used=0)
            return {
                "session_id": visitor_sid,
                "reply": refusal,
                "intent": "refused",
                "refused": True,
                "contact_url": bot["public_contact_url"] if bot["public_contact_url"].startswith(("http://", "https://")) else "",
            }

        # Read-only, bot-scoped approved knowledge retrieval
        knowledge_items = store.list_knowledge(bot["id"])
        knowledge_block, matched = retrieve_knowledge(
            req.message,
            knowledge_items,
            intent=decision.intent,
            top_k=4,
            min_score=MIN_KNOWLEDGE_SCORE,
        )
        if not matched:
            fallback = bot["fallback_message"]
            store.record_turn(bot["id"], conv_id, req.message, fallback, decision.intent, refused=False, tokens_used=0)
            return {
                "session_id": visitor_sid,
                "reply": fallback,
                "intent": decision.intent,
                "refused": False,
                "contact_url": bot["public_contact_url"] if bot["public_contact_url"].startswith(("http://", "https://")) else "",
            }

        # Layer 2: Hard-bounded, tool-free system prompt
        sys_prompt = build_system_prompt(
            bot,
            knowledge_block,
            page_url=sanitize_page_url(req.page_url),
            page_title=sanitize_page_title(req.page_title),
        )
        history = store.get_recent_messages(conv_id, limit=MAX_HISTORY_TURNS * 2)
        messages = (
            [{"role": "system", "content": sys_prompt}]
            + history
            + [{"role": "user", "content": f"<visitor_message>\n{req.message.strip()}\n</visitor_message>"}]
        )

        try:
            raw_reply, tokens_used = call_llm(messages, 400)
        except Exception:
            fallback = bot["fallback_message"]
            store.record_turn(bot["id"], conv_id, req.message, fallback, decision.intent, refused=False, tokens_used=0)
            return {
                "session_id": visitor_sid,
                "reply": fallback,
                "intent": decision.intent,
                "refused": False,
                "contact_url": bot["public_contact_url"] if bot["public_contact_url"].startswith(("http://", "https://")) else "",
            }

        # Layer 3: Post-LLM secret & PII output scrubber
        approved_emails, approved_phones = extract_allowed_contacts(
            bot.get("public_contact_text", ""),
            bot.get("fallback_message", ""),
            bot.get("refusal_message", ""),
            knowledge_block,
        )
        safe_reply, was_redacted = scrub_output(
            raw_reply,
            refusal_message=bot["refusal_message"],
            allowed_emails=approved_emails,
            allowed_phones=approved_phones,
        )
        final_intent = "refused" if was_redacted else decision.intent
        store.record_turn(bot["id"], conv_id, req.message, safe_reply, final_intent, refused=was_redacted, tokens_used=tokens_used)

        return {
            "session_id": visitor_sid,
            "reply": safe_reply,
            "intent": final_intent,
            "refused": was_redacted,
            "contact_url": bot["public_contact_url"] if bot["public_contact_url"].startswith(("http://", "https://")) else "",
        }

    # ── Admin Auth Endpoints ─────────────────────────────────────────

    class AdminAuthRequest(BaseModel):
        email: str
        password: str

    @app.get("/admin/status")
    def admin_status(request: Request):
        sess = store.resolve_admin_session(request.cookies.get(SESSION_COOKIE))
        return {
            "needs_setup": not store.has_admins(),
            "authenticated": bool(sess),
            "email": sess["email"] if sess else None,
            "csrf_token": sess["csrf_token"] if sess else None,
        }

    @app.post("/admin/setup")
    def admin_setup(req: AdminAuthRequest):
        if store.has_admins():
            raise HTTPException(status_code=409, detail="Admin already configured")
        try:
            admin = store.create_admin(req.email, req.password)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        sess = store.create_admin_session(admin["id"])
        store.record_audit(admin["email"], "admin.setup", admin["id"])
        resp = JSONResponse({"email": admin["email"], "csrf_token": sess["csrf_token"]})
        resp.set_cookie(SESSION_COOKIE, sess["token"], httponly=True, secure=COOKIE_SECURE, samesite="lax", max_age=86400)
        return resp

    @app.post("/admin/login")
    def admin_login(req: AdminAuthRequest, request: Request):
        ip_h = hash_ip(request.client.host if request.client else "unknown")
        ok, retry = limiter.check(f"login:{ip_h}", rpm=10)
        if not ok:
            raise HTTPException(status_code=429, detail=f"Too many login attempts. Retry in {retry}s.")
        admin = store.authenticate_admin(req.email, req.password)
        if not admin:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        sess = store.create_admin_session(admin["id"])
        store.record_audit(admin["email"], "admin.login", admin["id"])
        resp = JSONResponse({"email": admin["email"], "csrf_token": sess["csrf_token"]})
        resp.set_cookie(SESSION_COOKIE, sess["token"], httponly=True, secure=COOKIE_SECURE, samesite="lax", max_age=86400)
        return resp

    @app.post("/admin/logout")
    def admin_logout(request: Request):
        store.delete_admin_session(request.cookies.get(SESSION_COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    # ── Admin Bot & Knowledge CRUD ───────────────────────────────────

    class BotCreateRequest(BaseModel):
        name: str
        company_name: str = ""
        public_contact_text: str = ""
        public_contact_url: str = ""
        greeting: str = ""
        refusal_message: str = ""
        fallback_message: str = ""
        primary_color: str = "#2563eb"
        allowed_origins: list[str] = []
        daily_msg_limit: int = 500
        max_input_chars: int = 1500
        retention_days: int = 30

    class BotUpdateRequest(BaseModel):
        name: str | None = None
        company_name: str | None = None
        public_contact_text: str | None = None
        public_contact_url: str | None = None
        greeting: str | None = None
        refusal_message: str | None = None
        fallback_message: str | None = None
        primary_color: str | None = None
        allowed_origins: list[str] | None = None
        enabled: bool | None = None
        daily_msg_limit: int | None = None
        max_input_chars: int | None = None
        retention_days: int | None = None

    class KnowledgeCreateRequest(BaseModel):
        category: str
        title: str
        content: str
        approved: bool = True

    class KnowledgeUpdateRequest(BaseModel):
        category: str | None = None
        title: str | None = None
        content: str | None = None
        approved: bool | None = None

    @app.get("/admin/bots")
    def admin_list_bots(request: Request):
        _require_admin(request)
        return {"bots": store.list_bots()}

    @app.post("/admin/bots")
    def admin_create_bot(req: BotCreateRequest, request: Request):
        ctx = _require_admin(request)
        try:
            bot = store.create_bot(**req.model_dump())
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        store.record_audit(ctx["actor"], "bot.create", bot["id"], {"origins": bot["allowed_origins"]})
        return {"bot": bot}

    @app.patch("/admin/bots/{bot_id}")
    def admin_update_bot(bot_id: str, req: BotUpdateRequest, request: Request):
        ctx = _require_admin(request)
        bot = store.update_bot(bot_id, **req.model_dump(exclude_unset=True))
        if not bot:
            raise HTTPException(status_code=404, detail="Bot not found")
        store.record_audit(ctx["actor"], "bot.update", bot_id, {"fields": list(req.model_dump(exclude_unset=True).keys())})
        return {"bot": bot}

    @app.post("/admin/bots/{bot_id}/rotate-key")
    def admin_rotate_key(bot_id: str, request: Request):
        ctx = _require_admin(request)
        res = store.rotate_widget_key(bot_id)
        if not res:
            raise HTTPException(status_code=404, detail="Bot not found")
        store.record_audit(ctx["actor"], "bot.rotate_key", bot_id, {"prefix": res["key_prefix"]})
        return res

    @app.delete("/admin/bots/{bot_id}")
    def admin_delete_bot(bot_id: str, request: Request):
        ctx = _require_admin(request)
        if not store.delete_bot(bot_id):
            raise HTTPException(status_code=404, detail="Bot not found")
        store.record_audit(ctx["actor"], "bot.delete", bot_id)
        return {"deleted": bot_id}

    @app.get("/admin/bots/{bot_id}/snippet")
    def admin_bot_snippet(bot_id: str, request: Request):
        _require_admin(request)
        bot = store.get_bot(bot_id)
        if not bot:
            raise HTTPException(status_code=404, detail="Bot not found")
        base = _public_origin(request)
        esc_base = html.escape(base, quote=True)
        esc_slug = html.escape(bot["slug"], quote=True)
        return {
            "hosted_url": f"{base}/chat/{bot['slug']}",
            "script_template": f'<script src="{esc_base}/static/widget.js" data-key="YOUR_WIDGET_KEY" async></script>',
            "iframe": f'<iframe src="{esc_base}/chat/{esc_slug}" title="{html.escape(bot["name"], quote=True)}" style="width:100%;max-width:420px;height:600px;border:1px solid #e5e7eb;border-radius:12px;"></iframe>',
            "key_prefix": bot["key_prefix"],
        }

    @app.get("/admin/bots/{bot_id}/knowledge")
    def admin_list_knowledge(bot_id: str, request: Request):
        _require_admin(request)
        if not store.get_bot(bot_id):
            raise HTTPException(status_code=404, detail="Bot not found")
        return {"items": store.list_knowledge(bot_id)}

    @app.post("/admin/bots/{bot_id}/knowledge")
    def admin_add_knowledge(bot_id: str, req: KnowledgeCreateRequest, request: Request):
        ctx = _require_admin(request)
        if not store.get_bot(bot_id):
            raise HTTPException(status_code=404, detail="Bot not found")
        try:
            item = store.add_knowledge(bot_id, req.category, req.title, req.content, req.approved)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        store.record_audit(ctx["actor"], "knowledge.create", item["id"], {"bot_id": bot_id, "category": item["category"]})
        return {"item": item}

    @app.patch("/admin/bots/{bot_id}/knowledge/{item_id}")
    def admin_update_knowledge(bot_id: str, item_id: str, req: KnowledgeUpdateRequest, request: Request):
        ctx = _require_admin(request)
        try:
            item = store.update_knowledge(bot_id, item_id, **req.model_dump(exclude_unset=True))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not item:
            raise HTTPException(status_code=404, detail="Knowledge item not found")
        store.record_audit(ctx["actor"], "knowledge.update", item_id, {"bot_id": bot_id})
        return {"item": item}

    @app.delete("/admin/bots/{bot_id}/knowledge/{item_id}")
    def admin_delete_knowledge(bot_id: str, item_id: str, request: Request):
        ctx = _require_admin(request)
        if not store.delete_knowledge(bot_id, item_id):
            raise HTTPException(status_code=404, detail="Knowledge item not found")
        store.record_audit(ctx["actor"], "knowledge.delete", item_id, {"bot_id": bot_id})
        return {"deleted": item_id}

    @app.get("/admin/bots/{bot_id}/conversations")
    def admin_list_conversations(bot_id: str, request: Request):
        _require_admin(request)
        if not store.get_bot(bot_id):
            raise HTTPException(status_code=404, detail="Bot not found")
        return {"conversations": store.list_conversations(bot_id)}

    @app.delete("/admin/bots/{bot_id}/conversations/{conv_id}")
    def admin_delete_conversation(bot_id: str, conv_id: str, request: Request):
        ctx = _require_admin(request)
        if not store.delete_conversation(bot_id, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        store.record_audit(ctx["actor"], "conversation.delete", conv_id, {"bot_id": bot_id})
        return {"deleted": conv_id}

    @app.post("/admin/maintenance/prune")
    def admin_prune(request: Request):
        ctx = _require_admin(request)
        removed = store.prune_expired_conversations()
        store.record_audit(ctx["actor"], "maintenance.prune", meta={"removed": removed})
        return {"removed": removed}

    @app.get("/admin/audit-logs")
    def admin_audit_logs(request: Request):
        _require_admin(request)
        return {"logs": store.list_audit_logs()}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    from website_bot.config import HOST, PORT
    uvicorn.run(app, host=HOST, port=PORT)
