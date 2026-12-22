import argparse
import json
import os
import subprocess
import sys
import webbrowser

from app.core.config import BASE_DIR
from app.core.installer import (
    detect_hardware,
    install_extras_for_modules,
    module_dependency_status,
    read_env_file,
    resolve_preset_modules,
    run_doctor,
    write_env_config,
)
from app.core.modules import ALL_MODULES, MODULE_CATALOG, PRESETS

_GREEN = "\033[92m"
_AMBER = "\033[93m"
_RED = "\033[91m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _c(text: str, color: str) -> str:
    return f"{color}{text}{_RESET}" if sys.stdout.isatty() else text


def _interactive_pick_modules(hw: dict) -> list[str]:
    print(_c("\nChoose what to install on this device:\n", _BOLD))
    optional = [m for m in ALL_MODULES if m != "chat"]
    gpu = hw["gpu"]
    recommended_idx = {"website_bot", "rag", "coding_agent", "web", "pdf_gen"}
    if gpu["detected"] and gpu["vram_gb"] >= 3.5:
        recommended_idx.add("images")

    for i, mid in enumerate(optional, start=1):
        info = MODULE_CATALOG[mid]
        tag = _c(" [recommended]", _GREEN) if mid in recommended_idx else ""
        if info["requires_gpu"] and not gpu["detected"]:
            tag = _c(" [no GPU detected — slow CPU download ~2+ GB]", _AMBER)
        print(f"  {i}. {info['label']}{tag}")
        print(f"     {_c(info['description'], _DIM)}")

    print("\nPresets: minimal | website-bot | developer | full")
    raw = input("Enter numbers (e.g. 1,2,3) or preset name [website-bot]: ").strip().lower()
    if not raw:
        return list(PRESETS["website-bot"])
    if raw in PRESETS:
        return list(PRESETS[raw])

    chosen = ["chat"]
    for tok in raw.replace(" ", ",").split(","):
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(optional):
                mid = optional[idx]
                if mid not in chosen:
                    chosen.append(mid)
        elif tok in ALL_MODULES and tok not in chosen:
            chosen.append(tok)
    return chosen


def cmd_setup(args) -> int:
    env_path = os.path.join(args.dir or BASE_DIR, ".env")
    hw = detect_hardware(args.dir or BASE_DIR)
    print(_c("\nDoremon Setup", _BOLD))
    print(f"  OS: {hw['os']} {hw['arch']} | Python: {hw['python']} | Free disk: {hw['free_disk_gb']} GB")
    if hw["gpu"]["detected"]:
        print(f"  GPU: {hw['gpu']['name']} ({hw['gpu']['vram_gb']} GB VRAM)")
    else:
        print("  GPU: none detected (cloud providers recommended)")

    if args.non_interactive or args.preset or args.modules:
        modules = resolve_preset_modules(preset=args.preset, modules_csv=args.modules)
    else:
        modules = _interactive_pick_modules(hw)

    if args.install_deps:
        print(f"\nInstalling dependencies for: {', '.join(modules)} ...")
        ok = install_extras_for_modules(modules, base_dir=args.dir or BASE_DIR)
        if not ok:
            print(_c("Dependency installation failed.", _RED))
            return 1

    updates = {
        "DOREMON_ENABLED_MODULES": ",".join(modules),
        "DOREMON_HOST": args.host,
        "DOREMON_PORT": str(args.port),
    }
    if args.auth_required:
        updates["DOREMON_AUTH_REQUIRED"] = "true"
    write_env_config(env_path, updates)

    print(_c(f"\nSaved configuration to {env_path}", _GREEN))
    print(f"Enabled modules: {', '.join(modules)}")
    print("\nNext steps:")
    print("  doremon doctor   # verify environment & installed packages")
    print("  doremon start    # start web UI (http://127.0.0.1:8000)")
    if "website_bot" in modules:
        print("  open http://127.0.0.1:8000/portal for the Website Bot wizard")
    return 0


def cmd_doctor(args) -> int:
    root = args.dir or BASE_DIR
    report = run_doctor(base_dir=root, port=args.port)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["healthy"] else 1

    print(_c("\nDoremon Doctor", _BOLD))
    for c in report["checks"]:
        badge = (
            _c("PASS", _GREEN) if c["status"] == "ok"
            else _c("WARN", _AMBER) if c["status"] == "warn"
            else _c("FAIL", _RED) if c["status"] == "error"
            else _c("INFO", _DIM)
        )
        print(f"  [{badge}] {c['name']}: {c['detail']}")
        if c.get("fix"):
            print(f"         -> {c['fix']}")
    print()
    return 0 if report["healthy"] else 1


def cmd_modules(args) -> int:
    root = args.dir or BASE_DIR
    env_path = os.path.join(root, ".env")
    action = args.action or "list"

    if action == "list":
        print(_c("\nDoremon Modules", _BOLD))
        for m in module_dependency_status(env_path):
            en = _c("enabled", _GREEN) if m["enabled"] else _c("disabled", _DIM)
            inst = _c("installed", _GREEN) if m["installed"] else _c("missing deps", _AMBER)
            print(f"  {m['id']:13s} [{en} | {inst}] - {m['label']}")
            if m["enabled"] and m["missing_imports"]:
                print(f"                missing: {', '.join(m['missing_imports'])}")
        return 0

    target = (args.module or "").strip().lower()
    if target not in ALL_MODULES:
        print(_c(f"Unknown module '{target}'. Available: {', '.join(ALL_MODULES)}", _RED))
        return 1
    if action == "disable" and target == "chat":
        print(_c("'chat' is required and cannot be disabled.", _RED))
        return 1

    env_vals = read_env_file(env_path)
    raw = env_vals.get("DOREMON_ENABLED_MODULES", "all")
    current = list(ALL_MODULES) if raw.strip().lower() == "all" else [m.strip() for m in raw.split(",") if m.strip()]
    if "chat" not in current:
        current.insert(0, "chat")

    if action == "enable":
        if target not in current:
            current.append(target)
        if args.install_deps:
            if not install_extras_for_modules([target], base_dir=root):
                print(_c(f"Failed to install dependencies for '{target}'.", _RED))
                return 1
        write_env_config(env_path, {"DOREMON_ENABLED_MODULES": ",".join(current)})
        print(_c(f"Enabled module '{target}'.", _GREEN))
        return 0

    if action == "disable":
        current = [m for m in current if m != target]
        write_env_config(env_path, {"DOREMON_ENABLED_MODULES": ",".join(current)})
        print(_c(f"Disabled module '{target}'.", _GREEN))
        return 0

    return 1


def cmd_start(args) -> int:
    import uvicorn
    env_vals = read_env_file(os.path.join(args.dir or BASE_DIR, ".env"))
    host = args.host or env_vals.get("DOREMON_HOST") or "127.0.0.1"
    port = int(args.port or env_vals.get("DOREMON_PORT") or 8000)
    if args.open:
        webbrowser.open(f"http://127.0.0.1:{port}")
    uvicorn.run("app.main:app", host=host, port=port)
    return 0


def cmd_update(args) -> int:
    root = args.dir or BASE_DIR
    backup_script = os.path.join(root, "scripts", "backup.sh")
    if os.path.isfile(backup_script) and os.name != "nt":
        subprocess.call(["bash", backup_script], cwd=root)
    subprocess.check_call(["git", "pull", "--ff-only"], cwd=root)
    env_vals = read_env_file(os.path.join(root, ".env"))
    raw = env_vals.get("DOREMON_ENABLED_MODULES", "all")
    mods = list(ALL_MODULES) if raw.strip().lower() == "all" else [m.strip() for m in raw.split(",") if m.strip()]
    install_extras_for_modules(mods, base_dir=root)
    return cmd_doctor(argparse.Namespace(dir=root, port=8000, json=False))


def cmd_chat(_args) -> int:
    cli_path = os.path.join(BASE_DIR, "cli.py")
    return subprocess.call([sys.executable, cli_path])


def cmd_server(args) -> int:
    root = args.dir or BASE_DIR
    action = args.action

    if action == "init":
        modules = resolve_preset_modules(preset=args.preset)
        origins = f"https://{args.domain}" if args.domain else f"http://127.0.0.1:{args.port},http://localhost:{args.port}"
        env_path = os.path.join(root, ".env")
        write_env_config(env_path, {
            "DOREMON_HOST": "0.0.0.0",
            "DOREMON_PORT": str(args.port),
            "DOREMON_ENABLED_MODULES": ",".join(modules),
            "DOREMON_AUTH_REQUIRED": "true",
            "DOREMON_ALLOWED_ORIGINS": origins,
            "DOREMON_RATE_LIMIT_RPM": str(args.rpm),
            "DOREMON_LOG_LEVEL": "INFO",
            "DOREMON_LOG_FORMAT": "json",
            "DOREMON_SECRET_KEY_PATH": "/app/data/.secret_key",
        })
        try:
            os.chmod(env_path, 0o600)
        except OSError:
            pass

        if args.domain:
            caddy_path = os.path.join(root, "Caddyfile")
            with open(caddy_path, "w", encoding="utf-8") as f:
                f.write(
                    f"{args.domain} {{\n"
                    "    encode gzip\n"
                    "    reverse_proxy doremon:8000 {\n"
                    "        flush_interval -1\n"
                    "    }\n"
                    "    header {\n"
                    "        X-Content-Type-Options nosniff\n"
                    "        Referrer-Policy strict-origin-when-cross-origin\n"
                    "    }\n"
                    "}\n"
                )
            print(_c(f"Wrote {env_path} and {caddy_path} for https://{args.domain}", _GREEN))
            print("Start: docker compose -f docker-compose.prod.yml --profile ssl up -d --build")
        else:
            print(_c(f"Wrote hardened {env_path}", _GREEN))
            print("Start: docker compose -f docker-compose.prod.yml up -d --build")
        return 0

    if action == "bootstrap-admin":
        from app.core.tenancy import TenancyStore
        db_path = args.db_path or os.path.join(root, "data", "doremon.db")
        store = TenancyStore(db_path=db_path)
        try:
            origins = [o.strip() for o in (args.origin or "*").split(",") if o.strip()]
            modules = resolve_preset_modules(preset=args.preset)
            tenant = store.create_tenant(
                name=args.name,
                plan="admin",
                allowed_modules=modules,
                allowed_origins=origins,
                monthly_token_limit=0,
            )
            key = store.create_api_key(tenant["id"], key_type="admin", name="bootstrap")
            print(f"TENANT_ID={tenant['id']}")
            print(f"ADMIN_KEY={key['api_key']}")
            print(_c("Save ADMIN_KEY now — it is hashed in SQLite and never shown again.", _AMBER))
            return 0
        finally:
            store.close()

    if action == "status":
        import urllib.request
        url = f"http://127.0.0.1:{args.port}/ready"
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                print(resp.read().decode("utf-8"))
                return 0
        except Exception as e:
            print(_c(f"Server not ready at {url}: {e}", _RED))
            return 1

    if action == "quick-bot":
        from urllib.parse import urlparse
        from app.core.tenancy import TenancyStore
        from app.core.widget_installer import build_snippet, inject_widget_into_site
        from app.services.crawler_service import crawl_website, normalize_crawl_url

        start_norm = normalize_crawl_url(args.url)
        if not start_norm:
            print(_c("Invalid --url (must be http:// or https://)", _RED))
            return 1
        origin_host = f"{urlparse(start_norm).scheme}://{urlparse(start_norm).netloc}"
        name = args.name or urlparse(start_norm).hostname or "Website Bot"
        db_path = args.db_path or os.path.join(root, "data", "doremon.db")
        store = TenancyStore(db_path=db_path)
        try:
            tenant = store.create_tenant(
                name=name,
                plan="starter",
                allowed_modules=["chat", "rag", "website_bot"],
                allowed_origins=[args.origin or origin_host],
            )
            bot = store.create_bot(
                tenant_id=tenant["id"],
                name=name,
                model=args.model,
                strict_rag=True,
                fallback_message=f"I don't see that on {name}'s site yet.",
            )
            if args.byok_key:
                store.save_tenant_provider_key(
                    tenant_id=tenant["id"],
                    provider_name=args.byok_provider,
                    provider_type=args.byok_type,
                    api_key=args.byok_key,
                    base_url=args.byok_base_url or None,
                )
            if not args.skip_crawl:
                pages_dir = os.path.join(root, "uploads", "bots", tenant["id"], bot["id"], "pages")
                res = crawl_website(start_norm, pages_dir=pages_dir, max_pages=args.max_pages)
                for pg in res["pages"]:
                    store.upsert_bot_page(
                        tenant["id"], bot["id"], pg["url"], pg["title"],
                        pg["filename"], pg["content_hash"], pg["chars"],
                    )
                print(f"Crawled: {res['pages_indexed']} indexed, {res['pages_skipped']} unchanged")

            wkey = store.create_api_key(tenant["id"], key_type="widget", name="quick-bot", bot_id=bot["id"])
            server_url = args.server or f"http://127.0.0.1:{args.port}"
            print(f"TENANT_ID={tenant['id']}")
            print(f"BOT_ID={bot['id']}")
            print(f"WIDGET_KEY={wkey['api_key']}")
            print("\nEmbed snippet:")
            print(build_snippet(server_url, wkey["api_key"], platform="html"))
            if args.inject:
                info = inject_widget_into_site(args.inject, server_url, wkey["api_key"])
                print(_c(f"Injected into {info['file']}", _GREEN))
            return 0
        finally:
            store.close()

    return 1


def cmd_widget(args) -> int:
    from app.core.widget_installer import build_snippet, inject_widget_into_site
    if args.action == "inject":
        try:
            res = inject_widget_into_site(args.path, args.server, args.key, dry_run=args.dry_run)
        except (ValueError, FileNotFoundError) as e:
            print(_c(str(e), _RED))
            return 1
        if res["already_installed"]:
            print(_c(f"Already installed in {res['file']}", _AMBER))
        elif res.get("dry_run"):
            print(_c(f"[dry-run] Would inject widget into {res['file']}", _GREEN))
        else:
            print(_c(f"Injected widget into {res['file']}", _GREEN))
        return 0
    if args.action == "snippet":
        try:
            print(build_snippet(args.server, args.key, platform=args.platform))
            return 0
        except ValueError as e:
            print(_c(str(e), _RED))
            return 1
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doremon", description="Doremon AI CLI & modular installer")
    sub = parser.add_subparsers(dest="command")

    p_setup = sub.add_parser("setup", help="Interactive feature selector & .env setup")
    p_setup.add_argument("--preset", choices=sorted(PRESETS.keys()))
    p_setup.add_argument("--modules", help="Comma-separated module IDs")
    p_setup.add_argument("--dir", help="Target install directory")
    p_setup.add_argument("--host", default="127.0.0.1")
    p_setup.add_argument("--port", type=int, default=8000)
    p_setup.add_argument("--auth-required", action="store_true")
    p_setup.add_argument("--install-deps", action="store_true")
    p_setup.add_argument("--non-interactive", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check system health & module dependencies")
    p_doc.add_argument("--dir")
    p_doc.add_argument("--port", type=int, default=8000)
    p_doc.add_argument("--json", action="store_true")

    p_mod = sub.add_parser("modules", help="List, enable, or disable modules")
    p_mod.add_argument("action", nargs="?", default="list", choices=["list", "enable", "disable"])
    p_mod.add_argument("module", nargs="?")
    p_mod.add_argument("--dir")
    p_mod.add_argument("--install-deps", action="store_true")

    p_start = sub.add_parser("start", help="Start the Doremon web server")
    p_start.add_argument("--dir")
    p_start.add_argument("--host")
    p_start.add_argument("--port", type=int)
    p_start.add_argument("--open", action="store_true")

    p_upd = sub.add_parser("update", help="Backup data, pull latest code, sync extras, run doctor")
    p_upd.add_argument("--dir")

    p_srv = sub.add_parser("server", help="Production server setup & admin bootstrap helpers")
    srv_sub = p_srv.add_subparsers(dest="action", required=True)
    p_srv_init = srv_sub.add_parser("init", help="Generate hardened .env and optional Caddyfile")
    p_srv_init.add_argument("--dir")
    p_srv_init.add_argument("--domain", default="")
    p_srv_init.add_argument("--preset", default="website-bot", choices=sorted(PRESETS.keys()))
    p_srv_init.add_argument("--port", type=int, default=8000)
    p_srv_init.add_argument("--rpm", type=int, default=60)

    p_srv_boot = srv_sub.add_parser("bootstrap-admin", help="Create initial admin tenant and sk_live_ key")
    p_srv_boot.add_argument("--dir")
    p_srv_boot.add_argument("--db-path")
    p_srv_boot.add_argument("--name", default="Admin")
    p_srv_boot.add_argument("--origin", default="*")
    p_srv_boot.add_argument("--preset", default="website-bot", choices=sorted(PRESETS.keys()))

    p_srv_st = srv_sub.add_parser("status", help="Check local server /ready endpoint")
    p_srv_st.add_argument("--dir")
    p_srv_st.add_argument("--port", type=int, default=8000)

    p_srv_qb = srv_sub.add_parser("quick-bot", help="Create tenant, bot, crawl site, and emit embed snippet")
    p_srv_qb.add_argument("--url", required=True)
    p_srv_qb.add_argument("--name", default="")
    p_srv_qb.add_argument("--origin", default="")
    p_srv_qb.add_argument("--model", default="auto")
    p_srv_qb.add_argument("--server", default="")
    p_srv_qb.add_argument("--port", type=int, default=8000)
    p_srv_qb.add_argument("--max-pages", type=int, default=25)
    p_srv_qb.add_argument("--byok-provider", default="groq")
    p_srv_qb.add_argument("--byok-type", default="openai_compatible")
    p_srv_qb.add_argument("--byok-base-url", default="https://api.groq.com/openai/v1")
    p_srv_qb.add_argument("--byok-key", default="")
    p_srv_qb.add_argument("--skip-crawl", action="store_true")
    p_srv_qb.add_argument("--inject", default="", help="Optional local site directory to inject widget into")
    p_srv_qb.add_argument("--dir")
    p_srv_qb.add_argument("--db-path")

    p_wid = sub.add_parser("widget", help="Auto-inject or generate website widget snippets")
    wid_sub = p_wid.add_subparsers(dest="action", required=True)
    p_winj = wid_sub.add_parser("inject", help="Insert widget script tag into HTML/Vite/Next.js project")
    p_winj.add_argument("path", help="Site directory or HTML/layout file")
    p_winj.add_argument("--server", required=True, help="Doremon server URL (e.g. https://bot.example.com)")
    p_winj.add_argument("--key", required=True, help="Widget key (pk_live_...)")
    p_winj.add_argument("--dry-run", action="store_true")
    p_wsnip = wid_sub.add_parser("snippet", help="Print platform-specific embed snippet")
    p_wsnip.add_argument("--server", required=True)
    p_wsnip.add_argument("--key", required=True)
    p_wsnip.add_argument("--platform", default="html", choices=["html", "nextjs", "wordpress", "shopify", "gtm"])

    sub.add_parser("chat", help="Launch terminal chat client")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "setup":
        return cmd_setup(args)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "modules":
        return cmd_modules(args)
    if args.command == "start":
        return cmd_start(args)
    if args.command == "update":
        return cmd_update(args)
    if args.command == "server":
        return cmd_server(args)
    if args.command == "widget":
        return cmd_widget(args)
    if args.command == "chat":
        return cmd_chat(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
