(() => {
  let tenantId = null;
  let botId = null;
  let botsCache = [];
  let crawlTimer = null;

  const toast = document.getElementById("toast");
  function showToast(msg) {
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => toast.classList.remove("show"), 2600);
  }

  function authHeaders(extra = {}) {
    const k = (document.getElementById("p-admin-key").value || "").trim();
    return k ? { ...extra, "X-API-Key": k } : extra;
  }

  async function api(url, opts = {}) {
    const resp = await fetch(url, { ...opts, headers: authHeaders(opts.headers || {}) });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    return data;
  }

  function setStep(n) {
    [1, 2, 3].forEach((i) => {
      document.getElementById(`p-step-btn-${i}`).classList.toggle("active", i === n);
      document.getElementById(`p-step-${i}`).style.display = i === n ? "block" : "none";
    });
  }
  [1, 2, 3].forEach((i) => {
    document.getElementById(`p-step-btn-${i}`).onclick = () => setStep(i);
  });

  async function loadAll() {
    const setupBox = document.getElementById("p-setup-box");
    const tSel = document.getElementById("p-tenant-select");
    const bSel = document.getElementById("p-bot-select");
    try {
      const { tenants } = await api("/v1/tenants");
      if (!tenants || !tenants.length) {
        setupBox.style.display = "block";
        tSel.innerHTML = "";
        bSel.innerHTML = "";
        return;
      }
      setupBox.style.display = "none";
      tSel.innerHTML = "";
      tenants.forEach((t) => {
        const o = document.createElement("option");
        o.value = t.id;
        o.textContent = t.name;
        tSel.appendChild(o);
      });
      if (!tenantId || !tenants.some((t) => t.id === tenantId)) tenantId = tenants[0].id;
      tSel.value = tenantId;

      const { bots } = await api(`/v1/bots?tenant_id=${encodeURIComponent(tenantId)}`);
      botsCache = bots || [];
      bSel.innerHTML = "";
      botsCache.forEach((b) => {
        const o = document.createElement("option");
        o.value = b.id;
        o.textContent = b.name;
        bSel.appendChild(o);
      });
      if (!botId || !botsCache.some((b) => b.id === botId)) botId = botsCache[0]?.id || null;
      if (botId) {
        bSel.value = botId;
        fillBotForm(botsCache.find((b) => b.id === botId));
        await Promise.all([loadPages(), loadDocs(), loadByok(), loadKeys(), loadUsage()]);
      }
    } catch (e) {
      showToast(e.message);
    }
  }

  function fillBotForm(b) {
    if (!b) return;
    document.getElementById("p-bot-name").value = b.name || "";
    document.getElementById("p-bot-model").value = b.model || "auto";
    document.getElementById("p-bot-greeting").value = b.greeting || "";
    document.getElementById("p-bot-color").value = b.primary_color || "#e0a458";
    document.getElementById("p-bot-max-sent").value = b.max_reply_sentences || 0;
    document.getElementById("p-bot-fallback").value = b.fallback_message || "";
    document.getElementById("p-bot-blocked").value = b.blocked_topics || "";
    document.getElementById("p-bot-strict").checked = !!b.strict_rag;
  }

  async function loadPages() {
    const list = document.getElementById("p-pages-list");
    if (!tenantId || !botId) return;
    const { pages } = await api(`/v1/bots/${encodeURIComponent(botId)}/pages?tenant_id=${encodeURIComponent(tenantId)}`);
    document.getElementById("p-usage-pages").textContent = (pages || []).length;
    list.innerHTML = "";
    if (!pages || !pages.length) {
      list.innerHTML = '<div class="empty-note">No crawled pages yet. Enter your URL above.</div>';
      return;
    }
    pages.forEach((p) => {
      const row = document.createElement("div");
      row.className = "list-card";
      row.style.cursor = "default";
      const info = document.createElement("div");
      info.style.flex = "1";
      info.style.minWidth = "0";
      const title = document.createElement("div");
      title.style.fontWeight = "500";
      title.textContent = p.title || p.url;
      const sub = document.createElement("div");
      sub.className = "model-size";
      sub.textContent = `${p.url} · ${p.chars} chars`;
      info.appendChild(title);
      info.appendChild(sub);
      const del = document.createElement("button");
      del.type = "button";
      del.className = "remove-provider-btn";
      del.textContent = "Delete";
      del.onclick = async () => {
        await api(`/v1/bots/${encodeURIComponent(botId)}/pages/${encodeURIComponent(p.id)}?tenant_id=${encodeURIComponent(tenantId)}`, { method: "DELETE" });
        showToast("Page removed");
        loadPages();
      };
      row.appendChild(info);
      row.appendChild(del);
      list.appendChild(row);
    });
  }

  async function loadDocs() {
    const list = document.getElementById("p-docs-list");
    if (!tenantId || !botId) return;
    const { documents } = await api(`/v1/bots/${encodeURIComponent(botId)}/documents?tenant_id=${encodeURIComponent(tenantId)}`);
    list.innerHTML = "";
    if (!documents || !documents.length) {
      list.innerHTML = '<div class="empty-note">No uploaded documents yet.</div>';
      return;
    }
    documents.forEach((d) => {
      const row = document.createElement("div");
      row.className = "list-card";
      row.style.cursor = "default";
      const info = document.createElement("div");
      info.style.flex = "1";
      info.textContent = d.filename;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "remove-provider-btn";
      del.textContent = "Delete";
      del.onclick = async () => {
        await api(`/v1/bots/${encodeURIComponent(botId)}/documents/${encodeURIComponent(d.filename)}?tenant_id=${encodeURIComponent(tenantId)}`, { method: "DELETE" });
        showToast("Document removed");
        loadDocs();
      };
      row.appendChild(info);
      row.appendChild(del);
      list.appendChild(row);
    });
  }

  async function loadByok() {
    const list = document.getElementById("p-byok-list");
    if (!tenantId) return;
    const { providers } = await api(`/v1/tenants/${encodeURIComponent(tenantId)}/providers`);
    list.innerHTML = "";
    if (!providers || !providers.length) {
      list.innerHTML = '<div class="empty-note">No BYOK keys — bots use server global keys.</div>';
      return;
    }
    providers.forEach((p) => {
      const row = document.createElement("div");
      row.className = "list-card";
      row.style.cursor = "default";
      const info = document.createElement("div");
      info.style.flex = "1";
      info.textContent = `${p.provider_name} (${p.provider_type})`;
      const del = document.createElement("button");
      del.type = "button";
      del.className = "remove-provider-btn";
      del.textContent = "Remove";
      del.onclick = async () => {
        await api(`/v1/tenants/${encodeURIComponent(tenantId)}/providers/${encodeURIComponent(p.provider_name)}`, { method: "DELETE" });
        showToast("BYOK key removed");
        loadByok();
      };
      row.appendChild(info);
      row.appendChild(del);
      list.appendChild(row);
    });
  }

  async function loadKeys() {
    const list = document.getElementById("p-keys-list");
    if (!tenantId) return;
    const { keys } = await api(`/v1/tenants/${encodeURIComponent(tenantId)}/keys`);
    list.innerHTML = "";
    if (!keys || !keys.length) {
      list.innerHTML = '<div class="empty-note">No API keys yet.</div>';
      return;
    }
    keys.forEach((k) => {
      const row = document.createElement("div");
      row.className = "list-card";
      row.style.cursor = "default";
      const info = document.createElement("div");
      info.style.flex = "1";
      info.textContent = `${k.key_prefix}… (${k.key_type})${k.revoked ? " · revoked" : ""}`;
      row.appendChild(info);
      if (!k.revoked) {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "remove-provider-btn";
        del.textContent = "Revoke";
        del.onclick = async () => {
          await api(`/v1/keys/${encodeURIComponent(k.id)}`, { method: "DELETE" });
          showToast("Key revoked");
          loadKeys();
        };
        row.appendChild(del);
      }
      list.appendChild(row);
    });
  }

  async function loadUsage() {
    if (!tenantId || !botId) return;
    try {
      const data = await api(`/v1/bots/${encodeURIComponent(botId)}/usage?tenant_id=${encodeURIComponent(tenantId)}`);
      document.getElementById("p-usage-tokens").textContent = data?.totals?.chat_tokens || 0;
    } catch (_) {}
  }

  document.getElementById("p-tenant-select").onchange = (e) => { tenantId = e.target.value; botId = null; loadAll(); };
  document.getElementById("p-bot-select").onchange = (e) => {
    botId = e.target.value;
    fillBotForm(botsCache.find((b) => b.id === botId));
    Promise.all([loadPages(), loadDocs(), loadUsage()]);
  };
  document.getElementById("p-admin-key").onchange = loadAll;

  document.getElementById("p-create-tenant-btn").onclick = async () => {
    const name = document.getElementById("p-new-tenant-name").value.trim();
    const originsRaw = document.getElementById("p-new-tenant-origins").value.trim();
    if (!name) return showToast("Name required");
    const allowed_origins = originsRaw ? originsRaw.split(",").map((x) => x.trim()).filter(Boolean) : [];
    const { tenant } = await api("/v1/tenants", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, allowed_origins, allowed_modules: ["chat", "rag"] }),
    });
    tenantId = tenant.id;
    showToast("Workspace created");
    loadAll();
  };

  document.getElementById("p-crawl-btn").onclick = async () => {
    if (!tenantId || !botId) return showToast("Create or select a bot first");
    const start_url = document.getElementById("p-crawl-url").value.trim();
    const max_pages = parseInt(document.getElementById("p-crawl-max").value, 10) || 25;
    const incRaw = document.getElementById("p-crawl-include").value.trim();
    const include_paths = incRaw ? incRaw.split(",").map((x) => x.trim()).filter(Boolean) : [];
    const statusEl = document.getElementById("p-crawl-status");
    try {
      const { job } = await api(`/v1/bots/${encodeURIComponent(botId)}/crawl`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenant_id: tenantId, start_url, max_pages, include_paths }),
      });
      statusEl.textContent = `Crawling (${job.status})...`;
      clearInterval(crawlTimer);
      crawlTimer = setInterval(async () => {
        const res = await api(`/v1/bots/${encodeURIComponent(botId)}/crawl/${encodeURIComponent(job.id)}?tenant_id=${encodeURIComponent(tenantId)}`);
        const j = res.job;
        statusEl.textContent = `${j.status}: ${j.pages_indexed} indexed, ${j.pages_skipped} unchanged (${j.pages_found} visited)`;
        if (j.status === "completed" || j.status === "failed") {
          clearInterval(crawlTimer);
          if (j.error) statusEl.textContent = `Failed: ${j.error}`;
          loadPages();
        }
      }, 1500);
    } catch (e) {
      statusEl.textContent = e.message;
    }
  };

  document.getElementById("p-doc-input").onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f || !tenantId || !botId) return;
    const fd = new FormData();
    fd.append("file", f);
    try {
      await fetch(`/v1/bots/${encodeURIComponent(botId)}/documents?tenant_id=${encodeURIComponent(tenantId)}`, {
        method: "POST",
        headers: authHeaders(),
        body: fd,
      }).then(async (r) => {
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || "Upload failed");
      });
      showToast("Document indexed");
      loadDocs();
    } catch (err) {
      showToast(err.message);
    }
    e.target.value = "";
  };

  function collectBotPayload() {
    return {
      tenant_id: tenantId,
      name: document.getElementById("p-bot-name").value.trim() || "Website Bot",
      model: document.getElementById("p-bot-model").value.trim() || "auto",
      greeting: document.getElementById("p-bot-greeting").value.trim() || "Hi! How can I help you today?",
      primary_color: document.getElementById("p-bot-color").value.trim() || "#e0a458",
      max_reply_sentences: parseInt(document.getElementById("p-bot-max-sent").value, 10) || 0,
      fallback_message: document.getElementById("p-bot-fallback").value.trim(),
      blocked_topics: document.getElementById("p-bot-blocked").value.trim(),
      strict_rag: document.getElementById("p-bot-strict").checked,
    };
  }

  document.getElementById("p-save-bot-btn").onclick = async () => {
    if (!botId) return showToast("No active bot — click Create as New Bot");
    try {
      await api(`/v1/bots/${encodeURIComponent(botId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectBotPayload()),
      });
      showToast("Bot controls saved");
      loadAll();
    } catch (e) {
      showToast(e.message);
    }
  };

  document.getElementById("p-create-bot-btn").onclick = async () => {
    if (!tenantId) return showToast("Create a tenant first");
    try {
      const { bot } = await api("/v1/bots", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectBotPayload()),
      });
      botId = bot.id;
      showToast("Bot created");
      loadAll();
    } catch (e) {
      showToast(e.message);
    }
  };

  document.getElementById("p-byok-save-btn").onclick = async () => {
    if (!tenantId) return;
    try {
      await api(`/v1/tenants/${encodeURIComponent(tenantId)}/providers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider_name: document.getElementById("p-byok-name").value.trim(),
          provider_type: document.getElementById("p-byok-type").value,
          base_url: document.getElementById("p-byok-url").value.trim() || null,
          api_key: document.getElementById("p-byok-key").value.trim(),
        }),
      });
      document.getElementById("p-byok-key").value = "";
      showToast("BYOK key saved");
      loadByok();
    } catch (e) {
      showToast(e.message);
    }
  };

  let lastWidgetKey = "";
  let activePlatform = "html";

  function formatSnippet(plat) {
    const base = window.location.origin;
    const src = `${base}/static/widget.js`;
    const key = lastWidgetKey;
    if (plat === "nextjs") {
      return `import Script from "next/script";\n\n<Script src="${src}" data-key="${key}" strategy="afterInteractive" />`;
    }
    if (plat === "gtm") {
      return `<script>\n  (function () {\n    var s = document.createElement("script");\n    s.src = "${src}";\n    s.setAttribute("data-key", "${key}");\n    s.async = true;\n    document.body.appendChild(s);\n  })();\n</script>`;
    }
    if (plat === "wordpress") {
      return `Upload integrations/wordpress/doremon-chat.php, activate, then enter:\nServer URL: ${base}\nWidget Key: ${key}`;
    }
    if (plat === "shopify") {
      return `<!-- Online Store -> Themes -> Edit code -> theme.liquid (before </body>) -->\n<script src="${src}" data-key="${key}" defer></script>`;
    }
    return `<script src="${src}" data-key="${key}" defer></script>`;
  }

  function showEmbedSnippet(key) {
    lastWidgetKey = key;
    document.getElementById("p-embed-code").textContent = formatSnippet(activePlatform);
    document.getElementById("p-embed-box").style.display = "block";
  }

  document.querySelectorAll("#p-embed-box [data-plat]").forEach((btn) => {
    btn.onclick = () => {
      activePlatform = btn.getAttribute("data-plat") || "html";
      document.querySelectorAll("#p-embed-box [data-plat]").forEach((b) => b.classList.toggle("active", b === btn));
      if (lastWidgetKey) showEmbedSnippet(lastWidgetKey);
    };
  });

  document.getElementById("p-ql-btn").onclick = async () => {
    const rawUrl = document.getElementById("p-ql-url").value.trim();
    const byokKey = document.getElementById("p-ql-byok").value.trim();
    const statusEl = document.getElementById("p-ql-status");
    if (!rawUrl) return showToast("Enter your website URL");
    let origin = "*";
    let siteName = "Website Bot";
    try {
      const parsed = new URL(rawUrl);
      origin = parsed.origin;
      siteName = parsed.hostname;
    } catch (_) {
      return showToast("Enter a valid https:// URL");
    }
    try {
      statusEl.textContent = "1/4 Setting up workspace…";
      if (!tenantId) {
        const tRes = await api("/v1/tenants", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: siteName, allowed_origins: [origin], allowed_modules: ["chat", "rag", "website_bot"] }),
        });
        tenantId = tRes.tenant.id;
      }
      if (byokKey) {
        await api(`/v1/tenants/${encodeURIComponent(tenantId)}/providers`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider_name: "groq",
            provider_type: "openai_compatible",
            base_url: "https://api.groq.com/openai/v1",
            api_key: byokKey,
          }),
        });
      }
      statusEl.textContent = "2/4 Creating controlled bot…";
      const bRes = await api("/v1/bots", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_id: tenantId,
          name: siteName,
          model: byokKey ? "groq:llama-3.3-70b-versatile" : "auto",
          strict_rag: true,
          fallback_message: `I don't see that on ${siteName} yet.`,
          max_reply_sentences: 3,
        }),
      });
      botId = bRes.bot.id;

      statusEl.textContent = "3/4 Crawling site pages…";
      await api(`/v1/bots/${encodeURIComponent(botId)}/crawl`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenant_id: tenantId, start_url: rawUrl, max_pages: 20, sync: true }),
      });

      statusEl.textContent = "4/4 Generating widget key…";
      const kRes = await api(`/v1/tenants/${encodeURIComponent(tenantId)}/keys`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key_type: "widget", name: "quick-launch", bot_id: botId }),
      });

      statusEl.textContent = "Ready — copy your snippet below!";
      document.getElementById("p-ql-byok").value = "";
      await loadAll();
      setStep(3);
      showEmbedSnippet(kRes.key.api_key);
      showToast("Website bot launched!");
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
      showToast(err.message);
    }
  };

  document.getElementById("p-gen-key-btn").onclick = async () => {
    if (!tenantId || !botId) return showToast("Create a bot first");
    try {
      const { key } = await api(`/v1/tenants/${encodeURIComponent(tenantId)}/keys`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key_type: "widget", name: "portal widget", bot_id: botId }),
      });
      showEmbedSnippet(key.api_key);
      showToast("Widget key generated");
      loadKeys();
    } catch (e) {
      showToast(e.message);
    }
  };

  document.getElementById("p-copy-embed-btn").onclick = async () => {
    const txt = document.getElementById("p-embed-code").textContent || "";
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      showToast("Embed snippet copied");
    } catch (_) {
      showToast("Copy manually");
    }
  };

  // A Website Bot-only deployment serves this page at "/", so there is no workspace to link to.
  fetch("/ready").then((r) => r.json()).then(({ enabled_modules: m }) => {
    if (m.filter((x) => x !== "chat" && x !== "rag").join() === "website_bot") {
      document.getElementById("p-workspace-link").remove();
    }
  });

  loadAll();
})();
