/* Standalone Website Inquiry Bot Widget (Shadow DOM, zero dependencies)
 * Usage: <script src="https://bot.yourdomain.com/static/widget.js" data-key="pk_live_..." async></script>
 */
(() => {
  const script = document.currentScript;
  if (!script) return;
  const widgetKey = (script.getAttribute("data-key") || "").trim();
  if (!widgetKey || !widgetKey.startsWith("pk_live_")) {
    console.warn("[Inquiry Bot] Missing or invalid data-key attribute.");
    return;
  }
  const baseUrl = (script.getAttribute("data-api") || new URL(script.src).origin).replace(/\/+$/, "");
  const storageKey = `wb_sid_${widgetKey.slice(0, 14)}`;

  function getSessionId() {
    try {
      return localStorage.getItem(storageKey) || null;
    } catch (_) {
      return null;
    }
  }
  function saveSessionId(id) {
    try {
      if (id) localStorage.setItem(storageKey, id);
    } catch (_) {}
  }

  function safeColor(v) {
    return /^#[0-9a-fA-F]{3,8}$/.test(v || "") ? v : "#2563eb";
  }
  function safeHttpUrl(v) {
    return typeof v === "string" && /^https?:\/\//i.test(v) ? v : "";
  }

  const host = document.createElement("div");
  host.id = "wb-inquiry-widget-host";
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: "open" });

  let config = {
    name: "Inquiry Assistant",
    greeting: "Hi! Ask about our services, careers, or general inquiries.",
    primary_color: "#2563eb",
    public_contact_text: "",
    public_contact_url: "",
  };
  let sessionId = getSessionId();

  function render() {
    const color = safeColor(config.primary_color);
    const contactUrl = safeHttpUrl(config.public_contact_url);

    const style = document.createElement("style");
    style.textContent = `
      * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
      .wb-bubble {
        position: fixed; right: 20px; bottom: 20px; width: 54px; height: 54px;
        border-radius: 50%; border: none; cursor: pointer; background: ${color}; color: #fff;
        font-size: 22px; box-shadow: 0 8px 24px rgba(0,0,0,0.28); z-index: 2147483000;
        display: flex; align-items: center; justify-content: center;
      }
      .wb-panel {
        position: fixed; right: 20px; bottom: 84px; width: 350px; max-width: calc(100vw - 24px);
        height: 490px; max-height: calc(100dvh - 110px); background: #fff; color: #111827;
        border: 1px solid #e5e7eb; border-radius: 14px; display: none; flex-direction: column;
        overflow: hidden; box-shadow: 0 18px 42px rgba(0,0,0,0.22); z-index: 2147483000;
      }
      .wb-panel.open { display: flex; }
      .wb-head {
        background: ${color}; color: #fff; padding: 13px 15px; font-weight: 600; font-size: 14px;
        display: flex; justify-content: space-between; align-items: center;
      }
      .wb-close { background: none; border: none; color: #fff; font-size: 20px; cursor: pointer; }
      .wb-msgs { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; background: #f9fafb; }
      .wb-msg { max-width: 86%; padding: 8px 12px; border-radius: 12px; font-size: 13px; line-height: 1.45; white-space: pre-wrap; word-wrap: break-word; }
      .wb-msg.user { align-self: flex-end; background: ${color}; color: #fff; }
      .wb-msg.bot { align-self: flex-start; background: #fff; color: #111827; border: 1px solid #e5e7eb; }
      .wb-chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 12px 0; background: #f9fafb; }
      .wb-chip {
        border: 1px solid #d1d5db; background: #fff; color: #374151; border-radius: 999px;
        font-size: 11.5px; padding: 4px 10px; cursor: pointer;
      }
      .wb-chip:hover { border-color: ${color}; color: ${color}; }
      .wb-form { display: flex; gap: 6px; padding: 10px; border-top: 1px solid #e5e7eb; background: #fff; }
      .wb-input { flex: 1; border: 1px solid #d1d5db; border-radius: 999px; padding: 8px 13px; font-size: 13px; outline: none; }
      .wb-send { border: none; border-radius: 999px; background: ${color}; color: #fff; padding: 0 14px; font-weight: 600; cursor: pointer; font-size: 13px; }
      .wb-foot { font-size: 10.5px; color: #6b7280; padding: 5px 12px 8px; text-align: center; background: #fff; }
      .wb-foot a { color: ${color}; text-decoration: none; }
    `;

    const wrap = document.createElement("div");
    wrap.innerHTML = `
      <div class="wb-panel" id="wb-panel">
        <div class="wb-head">
          <span id="wb-title"></span>
          <button type="button" class="wb-close" id="wb-close" aria-label="Close">&times;</button>
        </div>
        <div class="wb-chips" id="wb-chips"></div>
        <div class="wb-msgs" id="wb-msgs"></div>
        <form class="wb-form" id="wb-form">
          <input class="wb-input" id="wb-input" maxlength="1500" placeholder="Ask about services, jobs, or inquiries..." />
          <button class="wb-send" type="submit">Send</button>
        </form>
        <div class="wb-foot" id="wb-foot">For service, career &amp; general inquiries only.</div>
      </div>
      <button type="button" class="wb-bubble" id="wb-bubble" aria-label="Open inquiry chat">💬</button>
    `;

    shadow.innerHTML = "";
    shadow.appendChild(style);
    shadow.appendChild(wrap);
    shadow.getElementById("wb-title").textContent = config.name;

    const foot = shadow.getElementById("wb-foot");
    if (contactUrl) {
      foot.appendChild(document.createTextNode(" "));
      const a = document.createElement("a");
      a.href = contactUrl;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = config.public_contact_text || "Contact Us";
      foot.appendChild(a);
    }

    const msgs = shadow.getElementById("wb-msgs");
    const panel = shadow.getElementById("wb-panel");
    const input = shadow.getElementById("wb-input");

    function addBubble(role, text, linkUrl) {
      const el = document.createElement("div");
      el.className = `wb-msg ${role}`;
      el.textContent = text;
      const safeLink = safeHttpUrl(linkUrl);
      if (role === "bot" && safeLink) {
        el.appendChild(document.createElement("br"));
        const a = document.createElement("a");
        a.href = safeLink;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.style.color = color;
        a.textContent = "Official contact page";
        el.appendChild(a);
      }
      msgs.appendChild(el);
      msgs.scrollTop = msgs.scrollHeight;
      return el;
    }

    addBubble("bot", config.greeting);

    async function sendText(text) {
      const trimmed = (text || "").trim();
      if (!trimmed) return;
      input.value = "";
      addBubble("user", trimmed);
      const botEl = addBubble("bot", "...");
      try {
        const resp = await fetch(`${baseUrl}/v1/widget/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-API-Key": widgetKey },
          body: JSON.stringify({
            message: trimmed,
            session_id: sessionId,
            page_url: window.location.origin + window.location.pathname,
            page_title: document.title || "",
          }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          botEl.textContent = data.detail || "Unable to respond right now.";
          return;
        }
        if (data.session_id) {
          sessionId = data.session_id;
          saveSessionId(sessionId);
        }
        botEl.textContent = data.reply || "Please contact us directly.";
        const safeLink = safeHttpUrl(data.contact_url);
        if (data.refused && safeLink) {
          botEl.appendChild(document.createElement("br"));
          const a = document.createElement("a");
          a.href = safeLink;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.style.color = color;
          a.textContent = "Official contact page";
          botEl.appendChild(a);
        }
      } catch (_) {
        botEl.textContent = "Connection error. Please try again.";
      }
    }

    const chips = shadow.getElementById("wb-chips");
    ["What services do you offer?", "Are you hiring?", "How can I contact you?"].forEach((prompt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "wb-chip";
      btn.textContent = prompt;
      btn.onclick = () => sendText(prompt);
      chips.appendChild(btn);
    });

    shadow.getElementById("wb-bubble").onclick = () => panel.classList.toggle("open");
    shadow.getElementById("wb-close").onclick = () => panel.classList.remove("open");
    shadow.getElementById("wb-form").onsubmit = (e) => {
      e.preventDefault();
      sendText(input.value);
    };
  }

  fetch(`${baseUrl}/v1/widget/config`, { headers: { "X-API-Key": widgetKey } })
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data) config = { ...config, ...data };
      render();
    })
    .catch(() => render());
})();
