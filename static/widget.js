/* Doremon Embeddable Website Chatbot Widget (Shadow DOM, zero dependencies)
 * Usage: <script src="https://your-host/static/widget.js" data-key="pk_live_..."></script>
 */
(() => {
  const script = document.currentScript;
  if (!script) return;
  const widgetKey = script.getAttribute("data-key");
  if (!widgetKey) {
    console.warn("[Doremon Widget] Missing data-key attribute.");
    return;
  }
  const baseUrl = (script.getAttribute("data-api") || new URL(script.src).origin).replace(/\/+$/, "");

  const host = document.createElement("div");
  host.id = "doremon-widget-host";
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: "open" });

  let config = { name: "Assistant", greeting: "Hi! How can I help you today?", primary_color: "#6b5bff" };
  let sessionId = null;

  const style = document.createElement("style");
  const container = document.createElement("div");

  function safeColor(value) {
    return /^#[0-9a-fA-F]{3,8}$/.test(value || "") ? value : "#6b5bff";
  }

  function render() {
    const color = safeColor(config.primary_color);
    style.textContent = `
      * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
      .dw-bubble {
        position: fixed; right: max(16px, env(safe-area-inset-right)); bottom: max(16px, env(safe-area-inset-bottom));
        width: 56px; height: 56px; border-radius: 50%; border: none; cursor: pointer; color: #fff;
        background: ${color}; box-shadow: 0 8px 24px rgba(0,0,0,0.3);
        font-size: 24px; z-index: 2147483000; display: flex; align-items: center; justify-content: center;
      }
      .dw-panel {
        position: fixed; right: max(16px, env(safe-area-inset-right)); bottom: calc(max(16px, env(safe-area-inset-bottom)) + 68px);
        width: 360px; max-width: calc(100vw - 24px);
        height: 500px; max-height: calc(100dvh - 110px); background: #14141d; color: #f3f4f6;
        border: 1px solid #2d2d40; border-radius: 16px; display: none; flex-direction: column;
        overflow: hidden; box-shadow: 0 18px 48px rgba(0,0,0,0.5); z-index: 2147483000;
      }
      @media (max-width: 480px) {
        .dw-panel {
          right: 0; left: 0; bottom: 0; width: 100vw; max-width: 100vw;
          height: 85dvh; max-height: 100dvh; border-radius: 16px 16px 0 0;
          padding-bottom: env(safe-area-inset-bottom);
        }
        .dw-input { font-size: 16px; }
      }
      .dw-panel.open { display: flex; }
      .dw-head {
        background: ${color}; color: #fff; padding: 14px 16px;
        font-weight: 600; display: flex; justify-content: space-between; align-items: center;
      }
      .dw-close { background: none; border: none; color: #fff; font-size: 20px; cursor: pointer; }
      .dw-msgs { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
      .dw-msg { max-width: 85%; padding: 8px 12px; border-radius: 12px; font-size: 13px; line-height: 1.45; white-space: pre-wrap; }
      .dw-msg.user { align-self: flex-end; background: ${color}; color: #fff; }
      .dw-msg.bot { align-self: flex-start; background: #232333; color: #f3f4f6; }
      .dw-form { display: flex; gap: 6px; padding: 10px; border-top: 1px solid #2d2d40; background: #101018; }
      .dw-input {
        flex: 1; border: 1px solid #303046; border-radius: 999px; background: #1c1c28;
        color: #fff; padding: 8px 14px; font-size: 13px; outline: none;
      }
      .dw-send {
        border: none; border-radius: 999px; background: ${color};
        color: #fff; padding: 0 14px; font-weight: 600; cursor: pointer;
      }
      .dw-sources { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
      .dw-source-chip {
        font-size: 10.5px; color: #d4d4d8; background: #14141d; border: 1px solid #303046;
        border-radius: 999px; padding: 2px 8px; text-decoration: none; max-width: 100%;
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
      }
      .dw-source-chip:hover { border-color: ${color}; color: #fff; }
    `;
    container.innerHTML = `
      <div class="dw-panel" id="dw-panel">
        <div class="dw-head">
          <span id="dw-title"></span>
          <button class="dw-close" id="dw-close" aria-label="Close">&times;</button>
        </div>
        <div class="dw-msgs" id="dw-msgs"></div>
        <form class="dw-form" id="dw-form">
          <input class="dw-input" id="dw-input" placeholder="Type a message..." />
          <button class="dw-send" type="submit">Send</button>
        </form>
      </div>
      <button class="dw-bubble" id="dw-bubble" aria-label="Open chat">💬</button>
    `;
    shadow.appendChild(style);
    shadow.appendChild(container);

    shadow.getElementById("dw-title").textContent = config.name;
    const msgs = shadow.getElementById("dw-msgs");
    const panel = shadow.getElementById("dw-panel");

    function addBubble(role, text) {
      const el = document.createElement("div");
      el.className = `dw-msg ${role}`;
      el.textContent = text;
      msgs.appendChild(el);
      msgs.scrollTop = msgs.scrollHeight;
      return el;
    }

    addBubble("bot", config.greeting);

    function appendSources(bubbleEl, sources) {
      if (!Array.isArray(sources) || !sources.length) return;
      const safe = sources.filter((s) => s && typeof s.url === "string" && /^https?:\/\//i.test(s.url));
      if (!safe.length) return;
      const wrap = document.createElement("div");
      wrap.className = "dw-sources";
      safe.slice(0, 3).forEach((s) => {
        const a = document.createElement("a");
        a.className = "dw-source-chip";
        a.href = s.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = s.title || s.url;
        wrap.appendChild(a);
      });
      bubbleEl.appendChild(wrap);
    }

    shadow.getElementById("dw-bubble").onclick = () => panel.classList.toggle("open");
    shadow.getElementById("dw-close").onclick = () => panel.classList.remove("open");
    shadow.getElementById("dw-form").onsubmit = async (e) => {
      e.preventDefault();
      const input = shadow.getElementById("dw-input");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      addBubble("user", text);
      const botEl = addBubble("bot", "...");
      try {
        const resp = await fetch(`${baseUrl}/v1/widget/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-API-Key": widgetKey },
          body: JSON.stringify({
            message: text,
            session_id: sessionId,
            page_url: window.location.href,
            page_title: document.title || "",
          }),
        });
        if (!resp.ok) {
          const data = await resp.json().catch(() => ({}));
          botEl.textContent = data.detail || "Unable to respond right now.";
          return;
        }
        const reader = resp.body && resp.body.getReader ? resp.body.getReader() : null;
        if (!reader) {
          const data = await resp.json();
          sessionId = data.session_id || sessionId;
          botEl.textContent = data.reply || "";
          appendSources(botEl, data.sources);
          return;
        }
        const decoder = new TextDecoder();
        let buffer = "";
        let assembled = "";
        let lastSources = null;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() || "";
          for (const frame of frames) {
            const line = frame.split("\n").find((l) => l.startsWith("data: "));
            if (!line) continue;
            const payload = line.slice(6).trim();
            if (!payload || payload === "[DONE]") continue;
            try {
              const ev = JSON.parse(payload);
              if (ev.token) {
                assembled += ev.token;
                botEl.textContent = assembled;
                msgs.scrollTop = msgs.scrollHeight;
              } else if (ev.type === "done") {
                if (ev.session_id) sessionId = ev.session_id;
                if (ev.sources) lastSources = ev.sources;
              } else if (ev.error) {
                botEl.textContent = ev.error;
              }
            } catch (_) {}
          }
        }
        if (lastSources) appendSources(botEl, lastSources);
        if (!assembled && botEl.textContent === "...") {
          botEl.textContent = "No response.";
        }
      } catch (_) {
        botEl.textContent = "Connection error.";
      }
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
