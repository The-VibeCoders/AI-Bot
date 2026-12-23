function getClientId() {
  let cid = localStorage.getItem('doremon_client_id');
  if (!cid || cid.length < 8) {
    const rand = (window.crypto && crypto.randomUUID)
      ? crypto.randomUUID().replace(/-/g, '').slice(0, 20)
      : Math.random().toString(36).slice(2, 14) + Math.random().toString(36).slice(2, 10);
    cid = `dev_${rand}`;
    localStorage.setItem('doremon_client_id', cid);
  }
  document.cookie = `doremon_client_id=${encodeURIComponent(cid)}; Path=/; SameSite=Lax`;
  return cid;
}

function getTabByokHeaders() {
  const key = (sessionStorage.getItem('doremon_byok_key') || '').trim();
  if (!key) return {};
  const h = { 'X-User-API-Key': key };
  const prov = (sessionStorage.getItem('doremon_byok_provider') || '').trim();
  const base = (sessionStorage.getItem('doremon_byok_base_url') || '').trim();
  const model = (sessionStorage.getItem('doremon_byok_model') || '').trim();
  if (prov) h['X-User-Provider'] = prov;
  if (base) h['X-User-Base-URL'] = base;
  if (model) h['X-User-Model'] = model;
  return h;
}

let isSandboxMode = false;
let enabledModulesSet = new Set(['chat', 'rag', 'pdf_gen', 'images', 'web', 'coding_agent', 'website_bot']);

function apiFetch(url, options = {}) {
  const headers = Object.assign({ 'X-Client-ID': getClientId() }, options.headers || {});
  return fetch(url, Object.assign({}, options, { headers })).then(async r => {
    if (!r.ok) {
      const err = await r.json().catch(() => ({detail: r.statusText}));
      throw new Error(err.detail || 'Request failed');
    }
    return r.json();
  });
}

const API = {
  async models() { return apiFetch('/models'); },
  async switchModel(m) { return apiFetch(`/models/switch?model=${encodeURIComponent(m)}`, {method:'POST'}); },
  async upload(file) {
    const fd = new FormData();
    fd.append('file', file);
    return apiFetch('/upload', {method:'POST', body:fd});
  },
  async uploadImage(file) {
    const fd = new FormData();
    fd.append('file', file);
    return apiFetch('/image/upload', {method:'POST', body:fd});
  },
  async editImage(req) {
    return apiFetch('/image/edit', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(req)
    });
  },
  async stats() { return apiFetch('/memory/stats'); },
  async wipe() { return apiFetch('/memory/wipe', {method:'DELETE'}); },
  async getSessions() { return apiFetch('/sessions'); },
  async loadSession(id) { return apiFetch(`/sessions/${id}`, {method:'POST'}); },
  async newSession() { return apiFetch('/sessions/new', {method:'POST'}); },
  async deleteSession(id) { return apiFetch(`/sessions/${encodeURIComponent(id)}`, {method:'DELETE'}); },
  async renameSession(id, title) {
    return apiFetch(`/sessions/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({title})
    });
  },
  async getMemories() { return apiFetch('/memory/recent?limit=10'); },
  async draw(prompt, seed) {
    return apiFetch('/draw', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt, seed: seed ? parseInt(seed) : null})
    });
  },
  async aiEditImage(req) {
    return apiFetch('/image/ai-edit', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(req)
    });
  },
  async addModel(req) {
    return apiFetch('/models/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(req)
    });
  },
  async removeModel(modelId) {
    return apiFetch('/models/remove', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model_id: modelId})
    });
  },
  async providers() { return apiFetch('/providers'); },
  async addProvider(req) {
    return apiFetch('/providers/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(req)
    });
  },
  async removeProvider(name) {
    return apiFetch(`/providers/remove?name=${encodeURIComponent(name)}`, {method:'POST'});
  },
  async pullModel(modelId) {
    return apiFetch(`/models/pull?model_id=${encodeURIComponent(modelId)}`, {method:'POST'});
  },
  async personalities() { return apiFetch('/personalities'); },
  async switchPersonality(id) {
    return apiFetch(`/personalities/switch?personality_id=${encodeURIComponent(id)}`, {method:'POST'});
  },
  async getWorkDir() { return apiFetch('/work-dir'); },
  async setWorkDir(path) {
    return apiFetch('/work-dir/set', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path})
    });
  },
  async gitUndo() { return apiFetch('/git/undo', {method:'POST'}); },
  async gitRedo() { return apiFetch('/git/redo', {method:'POST'}); },
  async getProjects() { return apiFetch('/projects'); },
  async switchProject(id) {
    return apiFetch('/projects/switch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({project_id: id})
    });
  },
  async removeProject(id) {
    return apiFetch(`/projects/${id}`, {method:'DELETE'});
  },
  async approveTool(reqId, approved) {
    return apiFetch(`/approve/${reqId}`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({approved})
    });
  }
};

// ── State ────────────────────────────────────────────────────────────
let currentSessionId = null;
let isStreaming = false;
let activeBotBubble = null;
let imageGenMode = false;
let chatHistory = [];
let currentEventSource = null;
let pendingAttachments = [];
let currentPersonalityId = 'standard';
let pendingApprovalReqId = null;

// ── DOM Elements ────────────────────────────────────────────────
const sidebar = document.getElementById('sidebar');
const toggleSidebar = document.getElementById('toggle-sidebar');
const chatWindow = document.getElementById('chat-window');
const welcome = document.getElementById('welcome');
const msgInput = document.getElementById('msg-input');
const sendBtn = document.getElementById('send-btn');
const historyList = document.getElementById('history-list');
const toast = document.getElementById('toast');
const fileInput = document.getElementById('file-input');
const uploadProgress = document.getElementById('upload-progress');
const uploadBar = document.getElementById('upload-bar');
const uploadResult = document.getElementById('upload-result');
const activeModelLabel = document.getElementById('active-model-label');

// ── Initialize ────────────────────────────────────────────────
async function init() {
  await loadModels();
  await refreshSessions();
  await refreshStats();
}
(async function startup() {
  autoResizeTextarea();
  await init();
  await loadPersonalities();
})();

async function loadPersonalities() {
  try {
    const data = await API.personalities();
    const container = document.getElementById('personality-selector');
    container.innerHTML = '';
    (data.personalities || []).forEach(p => {
      const item = document.createElement('div');
      item.className = `personality-item ${p.id === currentPersonalityId ? 'active' : ''}`;
      item.title = p.description || p.name;
      item.innerHTML = `
        <div class="personality-info">
          <div class="personality-name">${p.id === 'coding_agent' ? 'Coding' : p.name}</div>
        </div>
      `;
      item.dataset.id = p.id;
      item.onclick = () => switchPersonality(p.id);
      container.appendChild(item);
    });
  } catch(e) {
    console.error('Failed to load personalities:', e);
  }
}

async function switchPersonality(id) {
  if (id === currentPersonalityId) return;
  try {
    await API.switchPersonality(id);
    currentPersonalityId = id;
    document.querySelectorAll('.personality-item').forEach(el => el.classList.toggle('active', el.dataset.id === id));
    const hLabel = document.getElementById('header-mode-label');
    if (hLabel) hLabel.textContent = id === 'coding_agent' ? 'Coding Agent' : 'Standard';
    showToast(`Mode: ${id === 'coding_agent' ? 'Coding Agent' : 'Standard'}`);
    updatePersonalitySidebarUI();
  } catch(e) {
    showToast('Failed to switch personality: ' + e.message);
  }
}

function updatePersonalitySidebarUI() {
  const container = document.getElementById('personality-sidebar-ui');
  if (currentPersonalityId === 'coding_agent') {
    if (isSandboxMode) {
      const cid = encodeURIComponent(getClientId());
      container.innerHTML = `
<div class="sidebar-section">
  <div class="section-label">Private Sandbox</div>
  <div style="font-size:11.5px;color:var(--text-muted);line-height:1.45;margin-bottom:8px;">
    Files created here stay isolated to this browser.
  </div>
  <div class="git-row">
    <a href="/playground" class="tool-btn compact" style="text-decoration:none;text-align:center;">Open Playground</a>
    <a href="/sandbox/export?client_id=${cid}" target="_blank" rel="noopener" class="tool-btn compact" style="text-decoration:none;text-align:center;">Download ZIP</a>
  </div>
</div>`;
      container.style.display = 'block';
      return;
    }
    container.innerHTML = `
<div class="sidebar-section">
  <div class="section-label">Workspace</div>
  <div id="project-list"></div>
  <div class="work-dir-input-row" style="margin-top:6px;">
    <input type="text" id="work-dir-input" class="input" placeholder="/path/to/project" style="font-family:var(--font-mono);font-size:11.5px;padding:6px 8px;" />
    <button type="button" id="set-work-dir-btn" class="tool-btn compact">Set Directory</button>
    <div id="work-dir-status" class="work-dir-status"></div>
  </div>
  <div class="git-row">
    <button type="button" id="git-undo-btn" class="tool-btn compact" title="Undo last commit">Undo</button>
    <button type="button" id="git-redo-btn" class="tool-btn compact" title="Redo undone commit">Redo</button>
  </div>
</div>`;
    container.style.display = 'block';
    refreshProjects();
    setTimeout(() => {
      const wdInput = document.getElementById('work-dir-input');
      const setBtn = document.getElementById('set-work-dir-btn');
      const status = document.getElementById('work-dir-status');
      if (setBtn) {
        setBtn.onclick = async () => {
          const path = wdInput.value.trim();
          if (!path) { status.textContent = 'Please enter a path'; return; }
          setBtn.textContent = 'Setting...';
          setBtn.disabled = true;
          try {
            const data = await API.setWorkDir(path);
            const isErr = data.message.includes('[ERROR]');
            status.textContent = data.message.replace('[SUCCESS] ', '').replace('[ERROR] ', '');
            status.style.color = isErr ? '#ff5b5b' : '#81c995';
            if (!isErr) wdInput.value = path;
            refreshProjects();
          } catch(e) {
            status.textContent = 'Error: ' + e.message;
            status.style.color = '#ff5b5b';
          }
          setBtn.textContent = 'Set Directory';
          setBtn.disabled = false;
        };
        wdInput.onkeydown = (e) => { if (e.key === 'Enter') setBtn.click(); };
      }
      // Load current work_dir into input
      API.getWorkDir().then(d => {
        if (wdInput && d.work_dir) wdInput.value = d.work_dir;
      }).catch(() => {});
      const undoBtn = document.getElementById('git-undo-btn');
      const redoBtn = document.getElementById('git-redo-btn');
      if (undoBtn) undoBtn.onclick = async () => {
        undoBtn.textContent = 'Undoing...';
        undoBtn.disabled = true;
        try {
          const data = await API.gitUndo();
          showToast(data.message || 'Undo completed');
        } catch(e) { showToast('Undo failed: ' + e.message); }
        undoBtn.textContent = 'Undo';
        undoBtn.disabled = false;
      };
      if (redoBtn) redoBtn.onclick = async () => {
        redoBtn.textContent = 'Redoing...';
        redoBtn.disabled = true;
        try {
          const data = await API.gitRedo();
          showToast(data.message || 'Redo completed');
        } catch(e) { showToast('Redo failed: ' + e.message); }
        redoBtn.textContent = 'Redo';
        redoBtn.disabled = false;
      };
    }, 0);
  } else {
    container.style.display = 'none';
    container.innerHTML = '';
  }
}

async function refreshProjects() {
  const list = document.getElementById('project-list');
  if (!list) return;
  try {
    const [projData, wdData] = await Promise.all([API.getProjects(), API.getWorkDir()]);
    const currentDir = (wdData.work_dir || '').toLowerCase().replace(/\\/g, '/');
    const projects = projData.projects || [];
    if (projects.length === 0) {
      list.innerHTML = '<div style="padding:4px 0 8px;font-size:12px;color:var(--text-muted);">No recent projects</div>';
      return;
    }
    list.innerHTML = projects.map(p => {
      const pPath = (p.path || '').toLowerCase().replace(/\\/g, '/');
      const isActive = currentDir && pPath === currentDir;
      return `
      <div class="project-item ${isActive ? 'project-active' : ''}" data-id="${escapeHtml(p.id)}" data-path="${escapeHtml(p.path)}" title="${escapeHtml(p.path)}">
        <span class="project-icon">${isActive ? '📂' : '📁'}</span>
        <span class="project-name">${escapeHtml(p.name)}</span>
        <span class="project-date">${escapeHtml(new Date(p.timestamp * 1000).toLocaleDateString())}</span>
        <button class="project-delete" title="Remove from recent">✕</button>
      </div>`;
    }).join('');
    list.querySelectorAll('.project-item').forEach(el => {
      el.addEventListener('click', async (e) => {
        if (e.target.classList.contains('project-delete')) return;
        const pid = el.dataset.id;
        const path = el.dataset.path;
        try {
          const res = await API.switchProject(pid);
          const wdInput = document.getElementById('work-dir-input');
          if (wdInput) wdInput.value = path;
          const wdStatus = document.getElementById('work-dir-status');
          if (wdStatus) { wdStatus.textContent = 'Active: ' + path; wdStatus.style.color = '#81c995'; }
          refreshProjects();
        } catch(err) {
          showToast('Failed to switch project: ' + err.message);
        }
      });
      el.querySelector('.project-delete').addEventListener('click', async (e) => {
        e.stopPropagation();
        const pid = el.dataset.id;
        try {
          await API.removeProject(pid);
          refreshProjects();
        } catch(err) {
          showToast('Failed to remove project');
        }
      });
    });
  } catch(e) {
    list.innerHTML = '<div style="padding:4px 0 8px;font-size:12px;color:var(--text-muted);">Failed to load projects</div>';
  }
}

// ── Functions ────────────────────────────────────────────────────
function escapeHtml(str) {
  return String(str ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function showToast(msg) {
  toast.textContent = msg;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), 3000);
}

function autoResizeTextarea() {
  msgInput.addEventListener('input', () => {
    msgInput.style.height = 'auto';
    msgInput.style.height = Math.min(msgInput.scrollHeight, 120) + 'px';
  });
}

function renderPendingAttachments() {
  const container = document.getElementById('pending-attachments');
  container.innerHTML = '';
  if (pendingAttachments.length === 0) {
    container.style.display = 'none';
    return;
  }
  container.style.display = 'flex';
  pendingAttachments.forEach((att, idx) => {
    const chip = document.createElement('div');
    chip.style.cssText = 'display:flex;align-items:center;gap:6px;padding:4px 8px;background:var(--surface);border:1px solid var(--border);border-radius:12px;font-size:12px;color:var(--text-secondary);cursor:default;';
    const info = att.pdf_info || {};
    const meta = [];
    if (info.page_count) meta.push(`${info.page_count}p`);
    if (info.file_size_display) meta.push(info.file_size_display);
    const metaStr = meta.length ? ` (${meta.join(', ')})` : '';
    chip.innerHTML = `
      <span>📄 ${escapeHtml((att.displayName || att.filename) + metaStr)}</span>
      <span style="cursor:pointer;color:var(--danger);font-weight:bold;" onclick="removePendingAttachment(${idx})">&times;</span>
    `;
    container.appendChild(chip);
  });
}

function removePendingAttachment(idx) {
  pendingAttachments.splice(idx, 1);
  renderPendingAttachments();
  updateSendButtonState();
}

async function loadModels() {
  try {
    const data = await API.models();
    activeModelLabel.textContent = data.active || '—';
    console.log('Models loaded:', data.models?.length || 0);
  } catch(e) {
    console.error('Model load error:', e);
    activeModelLabel.textContent = 'Error';
    showToast('Could not load models: ' + (e.name === 'AbortError' ? 'timeout' : e.message));
  }
}

let activeHistoryPopover = null;

function closeHistoryPopover() {
  if (activeHistoryPopover) {
    activeHistoryPopover.popover.remove();
    activeHistoryPopover.trigger?.setAttribute('aria-expanded', 'false');
    activeHistoryPopover = null;
  }
}

document.addEventListener('click', (e) => {
  if (activeHistoryPopover && !activeHistoryPopover.popover.contains(e.target) && e.target !== activeHistoryPopover.trigger && !activeHistoryPopover.trigger?.contains(e.target)) {
    closeHistoryPopover();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeHistoryPopover();
});

function openHistoryMenu(trigger, sess) {
  const alreadyOpen = activeHistoryPopover && activeHistoryPopover.trigger === trigger;
  closeHistoryPopover();
  if (alreadyOpen) return;

  const popover = document.createElement('div');
  popover.className = 'history-popover';
  popover.setAttribute('role', 'menu');

  const renameBtn = document.createElement('button');
  renameBtn.type = 'button';
  renameBtn.className = 'history-popover-item';
  renameBtn.setAttribute('role', 'menuitem');
  renameBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg><span>Rename</span>';
  renameBtn.onclick = async (e) => {
    e.stopPropagation();
    closeHistoryPopover();
    const next = prompt('Rename chat:', sess.title || '');
    if (!next || !next.trim() || next.trim() === sess.title) return;
    try {
      await API.renameSession(sess.id, next.trim());
      await refreshSessions();
      showToast('Chat renamed');
    } catch (err) {
      showToast('Rename failed: ' + err.message);
    }
  };
  popover.appendChild(renameBtn);

  const delBtn = document.createElement('button');
  delBtn.type = 'button';
  delBtn.className = 'history-popover-item danger';
  delBtn.setAttribute('role', 'menuitem');
  delBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg><span>Delete chat</span>';
  delBtn.onclick = async (e) => {
    e.stopPropagation();
    closeHistoryPopover();
    if (!confirm(`Delete "${sess.title || 'this chat'}"?`)) return;
    try {
      const wasActive = sess.id === currentSessionId;
      await API.deleteSession(sess.id);
      if (wasActive) {
        chatWindow.querySelectorAll('.msg').forEach(el => el.remove());
        welcome?.classList.remove('hidden');
        pendingAttachments = [];
        renderPendingAttachments();
      }
      await refreshSessions();
      if (wasActive && currentSessionId && currentSessionId !== sess.id) {
        // Load replacement session if backend selected an existing one
        const loaded = await API.loadSession(currentSessionId);
        if (loaded.messages && loaded.messages.length) {
          await switchSession(currentSessionId);
        }
      }
      showToast('Chat deleted');
    } catch (err) {
      showToast('Failed to delete chat: ' + err.message);
    }
  };
  popover.appendChild(delBtn);

  document.body.appendChild(popover);
  const rect = trigger.getBoundingClientRect();
  const popRect = popover.getBoundingClientRect();
  const left = Math.min(rect.left, window.innerWidth - popRect.width - 8);
  const top = rect.bottom + popRect.height + 8 > window.innerHeight ? rect.top - popRect.height - 4 : rect.bottom + 4;
  popover.style.left = `${Math.max(8, left)}px`;
  popover.style.top = `${Math.max(8, top)}px`;

  trigger.setAttribute('aria-expanded', 'true');
  activeHistoryPopover = { popover, trigger };
}

let cachedSessions = [];

function renderSessionRows(sessions) {
  const query = (document.getElementById('thread-search-input')?.value || '').trim().toLowerCase();
  const filtered = query
    ? sessions.filter(s => (s.title || '').toLowerCase().includes(query))
    : sessions;
  historyList.innerHTML = '';

  if (!filtered.length) {
    historyList.innerHTML = `<div style="padding:12px; color:var(--text-muted); font-size:12px;">${query ? 'No matching chats' : 'No chats yet'}</div>`;
    return;
  }

  filtered.forEach(sess => {
    const row = document.createElement('div');
    row.className = `history-item-row ${sess.id === currentSessionId ? 'active' : ''}`;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'history-item';
    const title = document.createElement('span');
    title.className = 'history-item-title';
    title.textContent = sess.title || 'New chat';
    btn.appendChild(title);
    btn.onclick = () => switchSession(sess.id);

    const menuBtn = document.createElement('button');
    menuBtn.type = 'button';
    menuBtn.className = 'history-menu-btn';
    menuBtn.title = 'Chat options';
    menuBtn.setAttribute('aria-label', 'Chat options');
    menuBtn.setAttribute('aria-haspopup', 'menu');
    menuBtn.setAttribute('aria-expanded', 'false');
    menuBtn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="1.8"/><circle cx="12" cy="12" r="1.8"/><circle cx="19" cy="12" r="1.8"/></svg>';
    menuBtn.onclick = (e) => {
      e.stopPropagation();
      openHistoryMenu(menuBtn, sess);
    };

    row.appendChild(btn);
    row.appendChild(menuBtn);
    historyList.appendChild(row);
  });
}

document.getElementById('thread-search-input')?.addEventListener('input', () => renderSessionRows(cachedSessions));

async function refreshSessions() {
  try {
    closeHistoryPopover();
    const data = await API.getSessions();
    currentSessionId = data.active_id || null;
    cachedSessions = data.sessions || [];
    renderSessionRows(cachedSessions);
  } catch(e) {
    console.error('Failed to refresh sessions:', e);
  }
};

async function refreshStats() {
  try {
    const s = await API.stats();
    const el = document.getElementById('memory-count');
    if (el) el.textContent = s.total_records || '0';
  } catch(e) {}
}

function reattachMediaNodes(bubble) {
  if (bubble && Array.isArray(bubble._mediaNodes) && bubble._mediaNodes.length > 0) {
    bubble._mediaNodes.forEach(node => bubble.appendChild(node));
  }
}

function appendStreamedMedia(bubble, node) {
  if (!bubble) return;
  if (!Array.isArray(bubble._mediaNodes)) bubble._mediaNodes = [];
  bubble._mediaNodes.push(node);
  bubble.appendChild(node);
}

// ── Markdown Rendering ──────────────────────────────────────
function renderMarkdown(bubble) {
  const raw = bubble.getAttribute('data-raw') || bubble.textContent;
  bubble.setAttribute('data-raw', raw);

  let html;
  try {
    const parsed = marked.parse(raw, { breaks: true, gfm: true });
    html = (window.DOMPurify && typeof window.DOMPurify.sanitize === 'function')
      ? window.DOMPurify.sanitize(parsed)
      : `<p>${escapeHtml(raw).replace(/\n/g, '<br/>')}</p>`;
  } catch(e) {
    html = `<p>${escapeHtml(raw)}</p>`;
  }

  bubble.innerHTML = html;
  bubble.querySelectorAll('pre code').forEach((block) => {
    const lang = block.className.replace(/^lang-/, '') || 'code';
    const code = block.textContent;

    const wrapper = document.createElement('div');
    wrapper.className = 'code-block';

    const header = document.createElement('div');
    header.className = 'code-header';
    const langLabel = document.createElement('span');
    langLabel.className = 'code-lang';
    langLabel.textContent = lang;
    const copyBtn = document.createElement('button');
    copyBtn.className = 'code-copy-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.onclick = () => {
      navigator.clipboard.writeText(code).then(() => {
        copyBtn.textContent = 'Copied!';
        setTimeout(() => copyBtn.textContent = 'Copy', 2000);
      });
    };
    header.appendChild(langLabel);
    header.appendChild(copyBtn);

    const pre = document.createElement('pre');
    const codeEl = document.createElement('code');
    codeEl.className = block.className;
    codeEl.textContent = code;
    pre.appendChild(codeEl);

    wrapper.appendChild(header);
    wrapper.appendChild(pre);
    block.parentNode.replaceChild(wrapper, block);
  });

  reattachMediaNodes(bubble);
  try { hljs.highlightAll(); } catch(e) {}
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

// ── Chat Functions ────────────────────────────────────────────
function renderCodeBlocks(bubble) {
  renderMarkdown(bubble);
}

function renderFilePreviewCard(att) {
  const fileName = att.filename || att;
  const displayName = att.displayName || fileName;
  const fileType = att.type || '';
  const info = att.pdf_info || {};
  const thumbUrl = att.thumbnail_url || null;
  const pageCount = info.page_count || 0;

  const card = document.createElement('div');
  card.className = 'pdf-preview-card';

  let icon = '📄', iconHtml = '';
  let metaParts = [];
  let openLabel = 'Open';

  if (fileType === 'pdf' || fileName.toLowerCase().endsWith('.pdf')) {
    icon = '📄';
    openLabel = 'Open PDF';
    if (thumbUrl && (thumbUrl.startsWith('/') || thumbUrl.startsWith('https://'))) {
      iconHtml = `<img class="pdf-thumb" src="${escapeHtml(thumbUrl)}" alt="PDF preview" loading="lazy"/>`;
    } else {
      iconHtml = `<div class="pdf-thumb pdf-thumb-placeholder">📄</div>`;
    }
    if (pageCount > 0) metaParts.push(`${pageCount} page${pageCount > 1 ? 's' : ''}`);
    metaParts.push('Ingested');
  } else if (fileType === 'image' || fileName.match(/\.(png|jpg|jpeg|gif|webp)$/i)) {
    icon = '🖼️';
    openLabel = 'View Image';
    if (thumbUrl && thumbUrl.startsWith('/uploads/')) {
      iconHtml = `<img class="pdf-thumb" src="${escapeHtml(thumbUrl)}" alt="Image preview" style="object-fit:cover;" loading="lazy"/>`;
    } else {
      iconHtml = `<div class="pdf-thumb pdf-thumb-placeholder">🖼️</div>`;
    }
    metaParts.push('Image');
  } else if (fileType === 'text' || fileName.match(/\.(txt|py|js|ts|html|css|json|md|csv|xml|yaml|yml|sh|bat|ps1)$/i)) {
    icon = '📝';
    openLabel = 'View File';
    iconHtml = `<div class="pdf-thumb pdf-thumb-placeholder">📝</div>`;
    metaParts.push('Text');
  } else {
    iconHtml = `<div class="pdf-thumb pdf-thumb-placeholder">📎</div>`;
    metaParts.push('File');
  }

  const safeHref = `/uploads/${encodeURIComponent(fileName)}`;
  card.innerHTML = `
    ${iconHtml}
    <div class="pdf-card-body">
      <div class="pdf-card-name">${escapeHtml(displayName)}</div>
      <div class="pdf-card-meta">
        <span>${escapeHtml(metaParts.join(' · '))}</span>
      </div>
      <a href="${safeHref}" target="_blank" rel="noopener noreferrer" class="pdf-open-btn" title="${escapeHtml(openLabel)}">📂 ${escapeHtml(openLabel)}</a>
    </div>
  `;
  return card;
}

function addMessage(role, text, attachments = []) {
  const bubble = document.createElement('div');
  const displayRole = role === 'assistant' ? 'bot' : role;
  bubble.className = `msg ${displayRole}`;
  
  if (displayRole === 'bot') {
    bubble.setAttribute('data-raw', text);
    renderCodeBlocks(bubble);
  } else {
    if (attachments && attachments.length > 0) {
      const attContainer = document.createElement('div');
      attContainer.className = 'attachments-container';
      attachments.forEach(att => {
        const card = renderFilePreviewCard(att);
        attContainer.appendChild(card);
      });
      bubble.appendChild(attContainer);
    }
    
    const textSpan = document.createElement('span');
    textSpan.className = 'msg-text';
    textSpan.textContent = text;
    bubble.appendChild(textSpan);
  }
  
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return bubble;
}

function addAttachmentMessage(att) {
  const bubble = document.createElement('div');
  bubble.className = 'msg user attachment';
  const card = renderFilePreviewCard(att);
  bubble.appendChild(card);
  chatWindow.appendChild(bubble);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

async function sendMessage() {
  if (isStreaming) {
    stopStreaming();
    return;
  }

  const text = msgInput.value.trim();
  if (!text && pendingAttachments.length === 0) return;

  if (imageGenMode) {
    setImageGenMode(false);
    await generateImage(text);
    return;
  }

  if (pendingAttachments.length === 0) {
    const autoImgPrompt = extractImagePrompt(text);
    if (autoImgPrompt) {
      await generateImage(autoImgPrompt, text);
      return;
    }
  }
  
  msgInput.value = '';
  autoResizeInput();
  setStreamingState(true);
  
  // Add user message with any pending attachments
  addMessage('user', text, pendingAttachments);
  
  const botBubble = addMessage('bot', '');
  activeBotBubble = botBubble;
  botBubble.setAttribute('data-raw', '');
  botBubble.classList.add('streaming');
  welcome.classList.add('hidden');
  
  // Clear pending attachments
  const currentAttachments = [...pendingAttachments];
  pendingAttachments = [];
  renderPendingAttachments();
  updateSendButtonState();
  
  try {
    const params = new URLSearchParams({ message: text, client_id: getClientId() });
    if (currentSessionId) params.set('session_id', currentSessionId);
    if (currentAttachments.length > 0) {
      params.set('attachments', currentAttachments.map(a => a.displayName || a.filename).join(','));
    }

    const handleEventPayload = (payload) => {
      try {
        const d = JSON.parse(payload);
        if (d.token) {
          const raw = botBubble.getAttribute('data-raw') + d.token;
          botBubble.setAttribute('data-raw', raw);
          const cleanDisplay = raw.replace(/```tool_call[\s\S]*?```/gi, '').replace(/\[\[TOOL_CALL:[\s\S]*?\]\]/g, '').trim();
          botBubble.textContent = cleanDisplay;
          reattachMediaNodes(botBubble);
        } else if (d.type === 'model_status' && d.model) {
          showToast(`Model: ${d.model} (${d.reason || 'auto'})`);
          if (activeModelLabel && d.reason && d.reason.startsWith('failover')) {
            activeModelLabel.title = `Active failover: ${d.model}`;
          }
        } else if (d.type === 'tool_status') {
          if (d.status === 'running') {
            showToast(`Running tool: ${d.tool}`);
          } else if (d.status === 'error') {
            showToast(`Tool error (${d.tool})`);
          }
        } else if (d.type === 'image' && d.filename) {
          const img = document.createElement('img');
          img.src = `/images/${d.filename}`;
          img.style.maxWidth = '100%';
          img.style.borderRadius = '8px';
          img.style.marginTop = '12px';
          appendStreamedMedia(botBubble, img);
        } else if (d.type === 'pdf' && d.filename) {
          const card = document.createElement('div');
          card.className = 'pdf-preview-card';
          card.style.marginTop = '10px';
          const icon = document.createElement('div');
          icon.className = 'pdf-thumb pdf-thumb-placeholder';
          icon.textContent = '📄';
          const body = document.createElement('div');
          body.className = 'pdf-card-body';
          const name = document.createElement('div');
          name.className = 'pdf-card-name';
          name.textContent = d.title || d.filename;
          const link = document.createElement('a');
          link.className = 'pdf-open-btn';
          const pdfUrl = d.url || `/pdfs/${d.filename}`;
          link.href = isSandboxMode ? `${pdfUrl}?client_id=${encodeURIComponent(getClientId())}` : pdfUrl;
          link.target = '_blank';
          link.rel = 'noopener';
          link.textContent = 'Download PDF';
          body.appendChild(name);
          body.appendChild(link);
          card.appendChild(icon);
          card.appendChild(body);
          appendStreamedMedia(botBubble, card);
        } else if (d.type === 'approval') {
          showApprovalDialog(d.req_id, d.tool, d.args);
        } else if (d.type === 'approval_result') {
          hideApprovalDialog();
          if (d.approved) {
            showToast('Tool approved and executed');
          } else {
            showToast('Tool execution denied');
          }
        }
      } catch(_) {}
    };

    const byokHeaders = getTabByokHeaders();
    if (byokHeaders['X-User-API-Key']) {
      const resp = await fetch(`/chat?${params}`, {
        headers: Object.assign({ 'X-Client-ID': getClientId() }, byokHeaders),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || 'Chat failed');
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const dataStr = line.slice(6).trim();
          if (dataStr === '[DONE]') continue;
          handleEventPayload(dataStr);
        }
      }
      setStreamingState(false);
      currentEventSource = null;
      activeBotBubble = null;
      botBubble.classList.remove('streaming');
      renderCodeBlocks(botBubble);
      refreshSessions();
      return;
    }

    const source = new EventSource(`/chat?${params}`);
    currentEventSource = source;
    source.onmessage = (e) => {
      if (e.data === '[DONE]') {
        source.close();
        setStreamingState(false);
        currentEventSource = null;
        activeBotBubble = null;
        botBubble.classList.remove('streaming');
        renderCodeBlocks(botBubble);
        refreshSessions();
        return;
      }
      handleEventPayload(e.data);
    };
    source.onerror = () => {
      source.close();
      setStreamingState(false);
      currentEventSource = null;
      activeBotBubble = null;
      botBubble.classList.remove('streaming');
      if (!botBubble.getAttribute('data-raw')) {
        botBubble.textContent = 'Error: Failed to get response';
      }
      renderCodeBlocks(botBubble);
      refreshSessions();
    };
  } catch(e) {
    setStreamingState(false);
    currentEventSource = null;
    activeBotBubble = null;
    botBubble.classList.remove('streaming');
    botBubble.textContent = 'Error: ' + e.message;
    reattachMediaNodes(botBubble);
    refreshSessions();
  }
}

async function createNewChat() {
  try {
    const data = await API.newSession();
    currentSessionId = data.id;
    chatWindow.querySelectorAll('.msg').forEach(el => el.remove());
    welcome?.classList.remove('hidden');
    chatHistory = [];
    pendingAttachments = [];
    renderPendingAttachments();
    refreshSessions();
  } catch(e) {
    showToast('Failed to create new chat');
  }
}

async function switchSession(id) {
  try {
    const data = await API.loadSession(id);
    currentSessionId = id;
    chatWindow.querySelectorAll('.msg').forEach(el => el.remove());
    const hasMessages = data.messages && data.messages.length > 0;
    const hasAttachments = data.attachments && data.attachments.length > 0;
    if (hasMessages || hasAttachments) {
      welcome?.classList.add('hidden');
    } else {
      welcome?.classList.remove('hidden');
    }
    if (hasMessages) {
      data.messages.forEach(m => {
        addMessage(m.role || 'user', m.content || m);
      });
    }
    if (hasAttachments) {
      data.attachments.forEach(att => {
        addAttachmentMessage(att);
      });
    }
    refreshSessions();
  } catch(e) {
    showToast('Failed to load session');
  }
}

// ── Event Listeners ────────────────────────────────────────────
const sidebarBackdrop = document.getElementById('sidebar-backdrop');
function isNarrowViewport() { return window.innerWidth <= 900; }
function syncSidebarBackdrop() {
  if (!sidebarBackdrop) return;
  const open = isNarrowViewport() && !document.body.classList.contains('sidebar-collapsed');
  sidebarBackdrop.classList.toggle('open', open);
}
if (isNarrowViewport()) {
  document.body.classList.add('sidebar-collapsed');
}
syncSidebarBackdrop();
window.addEventListener('resize', syncSidebarBackdrop);

toggleSidebar.onclick = () => {
  document.body.classList.toggle('sidebar-collapsed');
  syncSidebarBackdrop();
};
sidebarBackdrop?.addEventListener('click', () => {
  document.body.classList.add('sidebar-collapsed');
  syncSidebarBackdrop();
});

document.getElementById('new-chat-btn').onclick = createNewChat;

// ── Composer State & Menu Controls ──────────────────────────────
const attachMenuBtn = document.getElementById('attach-menu-btn');
const attachMenu = document.getElementById('attach-menu');
const composerChips = document.getElementById('composer-chips');

function setAttachMenuOpen(open) {
  if (!attachMenuBtn || !attachMenu) return;
  attachMenuBtn.classList.toggle('open', open);
  attachMenu.classList.toggle('open', open);
  attachMenuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  attachMenu.setAttribute('aria-hidden', open ? 'false' : 'true');
}

function setStreamingState(streaming) {
  isStreaming = streaming;
  sendBtn.classList.toggle('is-streaming', streaming);
  sendBtn.title = streaming ? 'Stop generating' : 'Send message';
  sendBtn.setAttribute('aria-label', streaming ? 'Stop generating' : 'Send message');
  updateSendButtonState();
}

function updateSendButtonState() {
  if (isStreaming) {
    sendBtn.disabled = false;
    return;
  }
  const hasContent = msgInput.value.trim().length > 0 || pendingAttachments.length > 0;
  sendBtn.disabled = !hasContent;
}

function autoResizeInput() {
  msgInput.style.height = 'auto';
  msgInput.style.height = Math.min(msgInput.scrollHeight, 160) + 'px';
}

function setImageGenMode(enabled) {
  imageGenMode = enabled;
  composerChips.innerHTML = '';
  if (enabled) {
    const chip = document.createElement('span');
    chip.className = 'mode-chip';
    chip.innerHTML = '<span>🎨 Create image</span>';
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'mode-chip-close';
    closeBtn.setAttribute('aria-label', 'Exit image generation mode');
    closeBtn.textContent = '×';
    closeBtn.onclick = () => setImageGenMode(false);
    chip.appendChild(closeBtn);
    composerChips.appendChild(chip);
    msgInput.placeholder = 'Describe the image you want to generate...';
    msgInput.focus();
  } else {
    msgInput.placeholder = 'Message Doremon...';
  }
  updateSendButtonState();
}

function stopStreaming() {
  if (currentEventSource) {
    currentEventSource.close();
    currentEventSource = null;
  }
  if (activeBotBubble) {
    activeBotBubble.classList.remove('streaming');
    renderCodeBlocks(activeBotBubble);
    activeBotBubble = null;
  }
  setStreamingState(false);
  if (currentSessionId) {
    fetch(`/cancel?session_id=${encodeURIComponent(currentSessionId)}`, { method: 'POST' }).catch(() => {});
  }
  showToast('Response stopped');
}

attachMenuBtn.onclick = (e) => {
  e.stopPropagation();
  setAttachMenuOpen(!attachMenu.classList.contains('open'));
};

document.addEventListener('click', (e) => {
  if (!e.target.closest('.attach-menu-wrap')) {
    setAttachMenuOpen(false);
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (attachMenu.classList.contains('open')) {
      setAttachMenuOpen(false);
    } else if (imageGenMode) {
      setImageGenMode(false);
    }
  }
});

sendBtn.onclick = () => {
  if (isStreaming) {
    stopStreaming();
  } else {
    sendMessage();
  }
};

msgInput.addEventListener('input', () => {
  autoResizeInput();
  updateSendButtonState();
});

msgInput.onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!isStreaming) {
      sendMessage();
    }
  }
};

updateSendButtonState();

function createLoadingSpinner(text) {
  const el = document.createElement('div');
  el.className = 'gen-loading';
  el.innerHTML = `
    <div class="gen-spinner"><div class="spinner-ring"></div></div>
    <div class="gen-status">${escapeHtml(text)}</div>
  `;
  return el;
}

function extractImagePrompt(text) {
  if (!text) return null;
  const cleaned = text.trim();
  if (cleaned.length < 4) return null;

  const slashMatch = cleaned.match(/^\/draw\s+(.+)$/is);
  if (slashMatch) {
    const p = slashMatch[1].trim().replace(/[.!]+$/, '');
    return p.length >= 2 ? p : null;
  }

  if (/^\s*(?:how\b|why\b|what\b|when\b|where\b|explain\b|tell me\b|show me how\b|write\s+(?:code|a\s+script|a\s+function|python|js|html|css)\b|fix\b|debug\b|refactor\b)/i.test(cleaned)) {
    return null;
  }

  if (cleaned.endsWith('?') && !/^\s*(?:can|could|would|will)\s+you\b/i.test(cleaned)) {
    return null;
  }

  const prefix = '^\\s*(?:(?:hey|hi|ok|okay|doremon)[,\\s]+)?(?:(?:please|can you|could you|would you|will you)\\s+)?(?:(?:i\\s+(?:want|would like|need|wanna)\\s+(?:you\\s+)?to|i\'?d\\s+like\\s+(?:you\\s+)?to|let\'?s)\\s+)?';
  const verb = '(?:create|generate|make|draw|paint|render|produce|design)';
  const noun = '(?:image|img|picture|pic|photo|photograph|illustration|artwork|drawing|painting|portrait|wallpaper|poster|icon|logo|sketch|rendering)';
  const codeObj = /\b(?:code|script|function|class|svg\s+code|html|canvas|css|diagram\s+code|api|bug|error|endpoint|upload)\b/i;

  const genericNouns = new Set(['image', 'img', 'picture', 'pic', 'photo', 'photograph', 'artwork', 'rendering']);
  const nonImageCtx = /\b(?:how\s+to|tutorial|guide|example\s+of|code\s+to|script\s+to|function\s+(?:to|that)|method\s+to|way\s+to)\b/i;
  const explicitRe = new RegExp('\\b' + verb + '(?:\\s+(?:me|us))?\\s+((?:(?:a|an|some|the)\\s+)?' + noun + ')\\s+(?:of|showing|depicting|with|featuring|for|about)\\s+(.+)$', 'is');
  let m = cleaned.match(explicitRe);
  if (m) {
    const before = cleaned.slice(0, m.index || 0);
    if (nonImageCtx.test(before)) return null;
    const nounPhrase = m[1].trim();
    const nounWord = nounPhrase.split(/\s+/).pop().toLowerCase();
    const subject = m[2].trim().replace(/[.!?]+$/, '');
    if (subject.length < 2 || codeObj.test(subject)) return null;
    return genericNouns.has(nounWord) ? subject : `${nounPhrase} of ${subject}`;
  }

  const directRe = new RegExp(prefix + '(?:draw|paint|sketch)(?:\\s+(?:me|us))?\\s+(.+)$', 'is');
  m = cleaned.match(directRe);
  if (m) {
    const p = m[1].trim().replace(/[.!?]+$/, '');
    return p.length >= 2 && !codeObj.test(p) ? p : null;
  }

  return null;
}

async function generateImage(prompt, displayText = null) {
  if (!prompt) {
    showToast('Enter a prompt for image generation');
    return;
  }

  welcome.classList.add('hidden');
  addMessage('user', displayText || `🎨 ${prompt}`);
  msgInput.value = '';
  autoResizeInput();
  updateSendButtonState();

  const botBubble = addMessage('bot', '');
  const spinner = createLoadingSpinner('Initializing model...');
  botBubble.appendChild(spinner);
  botBubble.classList.add('streaming');

  const statusEl = spinner.querySelector('.gen-status');
  const phases = [
    { after: 2000, text: 'Loading Stable Diffusion...' },
    { after: 5000, text: 'Generating image...' },
    { after: 15000, text: 'Still working... almost there!' },
  ];
  const timers = phases.map(p => setTimeout(() => { if (statusEl) statusEl.textContent = p.text; }, p.after));

  try {
    const data = await API.draw(prompt);
    timers.forEach(clearTimeout);
    botBubble.classList.remove('streaming');
    botBubble.innerHTML = '';
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg-text';
    msgDiv.textContent = data.message;
    botBubble.appendChild(msgDiv);
    if (data.filename) {
      const img = document.createElement('img');
      img.src = `/images/${data.filename}`;
      img.style.maxWidth = '100%';
      img.style.borderRadius = '8px';
      img.style.marginTop = '12px';
      botBubble.appendChild(img);
    }
  } catch(e) {
    timers.forEach(clearTimeout);
    botBubble.classList.remove('streaming');
    botBubble.innerHTML = '<div class="msg-text">Error generating image</div>';
  }
}

document.getElementById('draw-btn').onclick = async () => {
  setAttachMenuOpen(false);
  const prompt = msgInput.value.trim();
  if (prompt) {
    await generateImage(prompt);
  } else {
    setImageGenMode(true);
  }
};

document.getElementById('upload-btn').onclick = () => {
  setAttachMenuOpen(false);
  fileInput.click();
};
fileInput.onchange = async () => {
  if (!fileInput.files[0]) return;
  
  const file = fileInput.files[0];
  const allowedExts = ['.pdf','.png','.jpg','.jpeg','.gif','.webp','.txt','.py','.js','.ts','.html','.css','.json','.md','.csv','.xml','.yaml','.yml','.sh','.bat','.ps1'];
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!allowedExts.includes(ext)) {
    showToast('File type not supported');
    return;
  }
  
  uploadProgress.classList.add('active');
  uploadBar.style.width = '30%';
  
  try {
    const r = await API.upload(file);
    uploadBar.style.width = '100%';
    if (r.success) {
      uploadResult.className = 'upload-result success';
      uploadResult.textContent = r.message;
      pendingAttachments.push({ filename: r.attachment.filename, displayName: file.name, info: r.attachment });
      renderPendingAttachments();
      updateSendButtonState();
    } else {
      uploadResult.className = 'upload-result error';
      uploadResult.textContent = r.message;
    }
    refreshStats();
  } catch(e) {
    uploadResult.className = 'upload-result error';
    uploadResult.textContent = 'Upload failed';
  }
  
  setTimeout(() => {
    uploadProgress.classList.remove('active');
    uploadBar.style.width = '0%';
  }, 2000);
};

document.getElementById('wipe-btn')?.addEventListener('click', async () => {
  if (!confirm('Wipe all vector memory? Pinned facts are kept. This cannot be undone.')) return;
  try {
    await API.wipe();
    showToast('Vector memory wiped');
    refreshStats();
    loadVectorsList();
  } catch(e) {
    showToast('Failed to wipe memory');
  }
});

// Stop handling is unified inside sendBtn / stopStreaming() above

// ── Approval Dialog ──────────────────────────────────────────────
function showApprovalDialog(reqId, toolName, args) {
  pendingApprovalReqId = reqId;
  document.getElementById('approval-tool-name').textContent = toolName;
  document.getElementById('approval-tool-args').textContent = JSON.stringify(args, null, 2);
  document.getElementById('approval-dialog').style.display = 'flex';
}

function hideApprovalDialog() {
  pendingApprovalReqId = null;
  document.getElementById('approval-dialog').style.display = 'none';
}

document.getElementById('approval-approve-btn').onclick = async () => {
  if (!pendingApprovalReqId) return;
  const reqId = pendingApprovalReqId;
  hideApprovalDialog();
  try {
    await API.approveTool(reqId, true);
  } catch(e) {
    showToast('Failed to send approval: ' + e.message);
  }
};

document.getElementById('approval-deny-btn').onclick = async () => {
  if (!pendingApprovalReqId) return;
  const reqId = pendingApprovalReqId;
  hideApprovalDialog();
  try {
    await API.approveTool(reqId, false);
  } catch(e) {
    showToast('Failed to send denial: ' + e.message);
  }
};

// ── Unified Settings Modal (Models | Providers | System) ─────────
const settingsModal = document.getElementById('settings-modal');
const setTabs = {
  models: [document.getElementById('set-tab-models'), document.getElementById('set-panel-models')],
  providers: [document.getElementById('set-tab-providers'), document.getElementById('set-panel-providers')],
  bots: [document.getElementById('set-tab-bots'), document.getElementById('set-panel-bots')],
  system: [document.getElementById('set-tab-system'), document.getElementById('set-panel-system')],
};

function switchSettingsTab(tab) {
  Object.entries(setTabs).forEach(([k, [btn, panel]]) => {
    btn?.classList.toggle('active', k === tab);
    if (panel) panel.style.display = k === tab ? 'block' : 'none';
  });
  if (tab === 'models') loadAndShowModels();
  if (tab === 'providers') refreshProvidersList();
  if (tab === 'bots') loadBotsTab();
  if (tab === 'system') loadSystemStatusPanel();
}

function showSettingsModal(tab = 'models') {
  settingsModal.style.display = 'flex';
  switchSettingsTab(tab);
}
function closeSettingsModal() { settingsModal.style.display = 'none'; }
function showModelModal() { showSettingsModal('models'); }
function closeModelModal() { closeSettingsModal(); }
function showProvidersModal() { showSettingsModal('providers'); }
function closeProvidersModal() { closeSettingsModal(); }

document.getElementById('settings-btn')?.addEventListener('click', () => showSettingsModal('models'));
document.getElementById('model-pill-btn')?.addEventListener('click', () => showSettingsModal('models'));
document.getElementById('settings-modal-close')?.addEventListener('click', closeSettingsModal);
settingsModal?.addEventListener('click', (e) => { if (e.target === settingsModal) closeSettingsModal(); });
Object.entries(setTabs).forEach(([k, [btn]]) => btn?.addEventListener('click', () => switchSettingsTab(k)));

async function loadAndShowModels() {
  const list = document.getElementById('model-modal-list');
  if (list) list.innerHTML = '<div class="empty-note">Loading models...</div>';
  try {
    const data = await API.models();
    populateModelList(data.models || [], data.active, data.cloud || [], data.local || [], data.router_status || {});
  } catch (e) {
    if (list) list.innerHTML = '<div class="empty-note">Failed to load models.</div>';
    showToast('Error loading models: ' + e.message);
  }
}

function formatTokenCount(n) {
  if (n == null || n < 0) return '—';
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 1000) return `${Math.round(n / 1000)}k`;
  return String(n);
}

function makeTokenBadge(status) {
  const b = document.createElement('span');
  b.className = 'token-badge';
  if (!status) {
    b.textContent = 'ready';
    b.classList.add('ok');
    return b;
  }
  if (status.cooldown_seconds > 0) {
    b.textContent = `wait ${status.cooldown_seconds}s`;
    b.classList.add('down');
    b.title = status.last_error_msg || status.last_error_code || 'Model in cooldown';
    return b;
  }
  if (status.source === 'unlimited') {
    b.textContent = 'local ∞';
    b.classList.add('ok');
    return b;
  }
  const rem = status.remaining_tokens ?? 0;
  const lim = Math.max(1, status.limit_tokens ?? 1);
  const ratio = rem / lim;
  b.textContent = `${formatTokenCount(rem)} left`;
  b.title = status.source === 'header'
    ? 'From provider rate-limit headers'
    : `Estimated (${formatTokenCount(status.used_today || 0)} used today, ${formatTokenCount(status.used_1m || 0)}/min)`;
  if (rem <= 0) b.classList.add('down');
  else if (ratio < 0.2) b.classList.add('low');
  else b.classList.add('ok');
  return b;
}

function populateModelList(models, current, cloud = [], local = [], routerStatus = {}) {
  const list = document.getElementById('model-modal-list');
  const currentLabel = document.getElementById('model-modal-current');
  if (currentLabel) currentLabel.textContent = current === 'auto' ? 'Auto (best available)' : (current || '—');
  if (!list) return;
  list.innerHTML = '';

  // Always offer Auto router at top
  const autoLabel = document.createElement('div');
  autoLabel.className = 'section-label';
  autoLabel.textContent = 'Smart Routing';
  list.appendChild(autoLabel);

  const autoItem = document.createElement('div');
  autoItem.className = `model-item ${current === 'auto' ? 'active' : ''}`;
  autoItem.innerHTML = `<div class="model-check">${current === 'auto' ? '●' : ''}</div><span class="model-name">Auto (best available & tokens)</span><span class="token-badge ok">failover</span>`;
  autoItem.onclick = async () => {
    if (current === 'auto') { closeSettingsModal(); return; }
    try {
      await API.switchModel('auto');
      activeModelLabel.textContent = 'auto';
      showToast('Auto-routing enabled');
      populateModelList(models, 'auto', cloud, local, routerStatus);
    } catch (err) {
      showToast('Failed to switch: ' + err.message);
    }
  };
  list.appendChild(autoItem);

  const total = (local?.length || 0) + (cloud?.length || 0);
  if (!total) {
    const empty = document.createElement('div');
    empty.className = 'empty-note';
    empty.textContent = 'No models configured yet. Add one below.';
    list.appendChild(empty);
    return;
  }

  function addSection(title, items, isCloud) {
    if (!items || !items.length) return;
    const label = document.createElement('div');
    label.className = 'section-label';
    label.textContent = title;
    list.appendChild(label);
    items.forEach(m => {
      const item = document.createElement('div');
      item.className = `model-item ${m === current ? 'active' : ''}`;
      const colonIdx = typeof m === 'string' ? m.indexOf(':') : -1;
      const displayName = isCloud && colonIdx > 0 ? m.slice(colonIdx + 1) : m;
      const provider = isCloud && colonIdx > 0 ? m.slice(0, colonIdx) : 'ollama';

      const check = document.createElement('div');
      check.className = 'model-check';
      check.textContent = m === current ? '●' : '';
      const nameSpan = document.createElement('span');
      nameSpan.className = 'model-name';
      nameSpan.textContent = displayName;
      const sizeSpan = document.createElement('span');
      sizeSpan.className = 'model-size';
      sizeSpan.textContent = provider;
      item.appendChild(check);
      item.appendChild(nameSpan);
      item.appendChild(makeTokenBadge(routerStatus[m]));
      item.appendChild(sizeSpan);

      if (isCloud) {
        const bg = document.createElement('button');
        bg.type = 'button';
        bg.className = 'budget-model-btn';
        bg.textContent = 'Budget';
        bg.onclick = (e) => {
          e.stopPropagation();
          openBudgetModal(m, routerStatus[m]);
        };
        item.appendChild(bg);

        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'remove-model-btn';
        rm.textContent = 'Remove';
        rm.onclick = async (e) => {
          e.stopPropagation();
          if (!confirm(`Remove model "${m}"?`)) return;
          try {
            await API.removeModel(m);
            showToast(`Removed ${displayName}`);
            loadAndShowModels();
            loadModels();
          } catch (err) {
            showToast('Remove failed: ' + err.message);
          }
        };
        item.appendChild(rm);
      }

      item.onclick = async () => {
        if (m === current) { closeSettingsModal(); return; }
        try {
          await API.switchModel(m);
          activeModelLabel.textContent = m;
          showToast(`Switched to ${displayName}`);
          populateModelList(models, m, cloud, local, routerStatus);
        } catch (err) {
          showToast('Failed to switch model: ' + err.message);
        }
      };
      list.appendChild(item);
    });
  }

  addSection('Local (Ollama)', local, false);
  addSection('Cloud Providers', cloud, true);
}

async function refreshProviderSelect() {
  const sel = document.getElementById('add-model-provider');
  const current = sel.value;
  sel.innerHTML = '<option value="ollama">Ollama (Local)</option>';
  try {
    const data = await API.providers();
    (data.providers || []).forEach(p => {
      if (p.name !== 'ollama') {
        const opt = document.createElement('option');
        opt.value = p.name;
        opt.textContent = p.name.charAt(0).toUpperCase() + p.name.slice(1);
        sel.appendChild(opt);
      }
    });
  } catch (_) {}
  if ([...sel.options].some(o => o.value === current)) sel.value = current;
}

function showAddModelModal() {
  refreshProviderSelect();
  document.getElementById('add-model-modal').style.display = 'flex';
  document.getElementById('add-model-error').textContent = '';
  document.getElementById('add-model-id').value = '';
  document.getElementById('add-model-api-key').value = '';
  toggleApiKeyField();
}
function closeAddModelModal() { document.getElementById('add-model-modal').style.display = 'none'; }
function toggleApiKeyField() {
  const provider = document.getElementById('add-model-provider').value;
  document.getElementById('add-model-api-section').style.display = provider === 'ollama' ? 'none' : 'block';
}

document.getElementById('add-model-btn').onclick = showAddModelModal;
document.getElementById('reset-cooldowns-btn')?.addEventListener('click', async () => {
  try {
    await fetch('/models/reset-cooldown', { method: 'POST' });
    showToast('All model cooldowns reset');
    loadAndShowModels();
  } catch (e) {
    showToast('Reset failed: ' + e.message);
  }
});
document.getElementById('add-model-provider').onchange = toggleApiKeyField;
document.getElementById('add-model-close').onclick = closeAddModelModal;
document.getElementById('add-model-modal').onclick = (e) => { if (e.target === e.currentTarget) closeAddModelModal(); };
document.getElementById('add-model-add-provider-link').onclick = (e) => {
  e.preventDefault();
  closeAddModelModal();
  showSettingsModal('providers');
};

document.getElementById('add-model-submit').onclick = async () => {
  const provider = document.getElementById('add-model-provider').value;
  const modelId = document.getElementById('add-model-id').value.trim();
  const apiKey = document.getElementById('add-model-api-key').value.trim();
  const errEl = document.getElementById('add-model-error');
  if (!modelId) { errEl.textContent = 'Model ID is required'; return; }
  errEl.textContent = '';
  const btn = document.getElementById('add-model-submit');
  btn.textContent = 'Adding...';
  btn.disabled = true;
  try {
    await API.addModel({ model_id: modelId, provider, api_key: apiKey || undefined });
    showToast(`Added ${provider}:${modelId}`);
    closeAddModelModal();
    loadAndShowModels();
    loadModels();
  } catch (e) {
    errEl.textContent = e.message;
  } finally {
    btn.textContent = 'Add Model';
    btn.disabled = false;
  }
};

async function refreshProvidersList() {
  const list = document.getElementById('providers-list');
  if (!list) return;
  list.innerHTML = '<div class="empty-note">Loading...</div>';
  try {
    const data = await API.providers();
    list.innerHTML = '';
    (data.providers || []).forEach(p => {
      const card = document.createElement('div');
      card.className = 'list-card';
      card.style.cursor = 'default';
      const isBuiltin = ['ollama', 'openai', 'anthropic'].includes(p.name);
      const info = document.createElement('div');
      info.style.flex = '1';
      info.style.minWidth = '0';
      const title = document.createElement('div');
      title.style.fontWeight = '500';
      title.textContent = `${p.name} `;
      const typeTag = document.createElement('span');
      typeTag.className = 'model-size';
      typeTag.textContent = p.type;
      title.appendChild(typeTag);
      const meta = document.createElement('div');
      meta.className = 'model-size';
      meta.textContent = `${(p.models || []).length} model(s)${p.base_url ? ' · ' + p.base_url : ''}`;
      info.appendChild(title);
      info.appendChild(meta);
      card.appendChild(info);

      if (isBuiltin) {
        const tag = document.createElement('span');
        tag.className = 'model-size';
        tag.textContent = 'built-in';
        card.appendChild(tag);
      } else {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'remove-provider-btn';
        btn.textContent = 'Remove';
        btn.onclick = async () => {
          if (!confirm(`Remove provider "${p.name}" and its models?`)) return;
          try {
            await API.removeProvider(p.name);
            showToast(`Removed ${p.name}`);
            refreshProvidersList();
            loadModels();
          } catch (e) {
            showToast('Failed to remove provider: ' + e.message);
          }
        };
        card.appendChild(btn);
      }
      list.appendChild(card);
    });
  } catch (_) {
    list.innerHTML = '<div class="empty-note">Failed to load providers.</div>';
  }
}

document.getElementById('add-provider-btn').onclick = () => {
  showAddProviderModal();
};

async function loadSystemStatusPanel() {
  const panel = document.getElementById('system-health-panel');
  const mods = document.getElementById('system-modules-list');
  if (!panel || !mods) return;
  panel.innerHTML = '<div class="empty-note">Checking...</div>';
  mods.innerHTML = '';
  try {
    const r = await fetch('/health');
    const d = await r.json();
    const gpuText = d.vram_gb > 0 ? `${d.cuda_available ? 'CUDA' : 'CPU'} · ${d.vram_gb} GB` : 'Standby (lazy)';
    const rows = [
      ['Status', d.status === 'ok' ? 'Online' : 'Degraded'],
      ['ChromaDB', `${d.chromadb_records ?? 0} vectors`],
      ['Ollama', d.ollama_reachable ? 'Reachable' : 'Not running'],
      ['Image Engine', gpuText],
    ];
    panel.innerHTML = rows.map(([k, v]) => `<div class="sys-card"><div class="sys-key">${k}</div><div class="sys-val">${v}</div></div>`).join('');
    (d.enabled_modules || []).forEach(m => {
      const pill = document.createElement('span');
      pill.className = 'module-pill';
      pill.textContent = m;
      mods.appendChild(pill);
    });
  } catch (_) {
    panel.innerHTML = '<div class="empty-note">Unable to read /health.</div>';
  }
}

// ── Per-Model Token Budget Modal ─────────────────────────────────
const budgetModal = document.getElementById('budget-modal');
let editingBudgetModelId = null;

function openBudgetModal(modelId, status) {
  editingBudgetModelId = modelId;
  document.getElementById('budget-model-label').textContent = modelId;
  document.getElementById('budget-tpm-input').value = status?.tpm_limit && status.tpm_limit < 1000000 ? status.tpm_limit : '';
  document.getElementById('budget-daily-input').value = status?.daily_limit && status.daily_limit < 1000000 ? status.daily_limit : '';
  document.getElementById('budget-error').textContent = '';
  budgetModal.style.display = 'flex';
}
function closeBudgetModal() {
  budgetModal.style.display = 'none';
  editingBudgetModelId = null;
}
document.getElementById('budget-modal-close')?.addEventListener('click', closeBudgetModal);
budgetModal?.addEventListener('click', (e) => { if (e.target === budgetModal) closeBudgetModal(); });
document.getElementById('budget-save-btn')?.addEventListener('click', async () => {
  if (!editingBudgetModelId) return;
  const errEl = document.getElementById('budget-error');
  const tpmVal = document.getElementById('budget-tpm-input').value.trim();
  const dailyVal = document.getElementById('budget-daily-input').value.trim();
  const payload = { model_id: editingBudgetModelId };
  if (tpmVal) payload.tpm_limit = parseInt(tpmVal, 10);
  if (dailyVal) payload.daily_limit = parseInt(dailyVal, 10);
  if (!payload.tpm_limit && !payload.daily_limit) {
    errEl.textContent = 'Enter at least one limit (TPM or Daily).';
    return;
  }
  errEl.textContent = '';
  try {
    await apiFetch('/models/budget', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    closeBudgetModal();
    showToast('Token budget updated');
    loadAndShowModels();
  } catch (e) {
    errEl.textContent = e.message;
  }
});

// ── Bots & Widget Management Tab (Settings → Bots) ───────────────
let activeBotsTenantId = null;

async function loadBotsTab() {
  const emptyEl = document.getElementById('bots-tenant-empty');
  const wsEl = document.getElementById('bots-workspace');
  const select = document.getElementById('bots-tenant-select');
  const label = document.getElementById('bots-tenant-label');
  const embedBox = document.getElementById('bot-embed-box');
  if (embedBox) embedBox.style.display = 'none';
  try {
    const data = await apiFetch('/v1/tenants');
    const tenants = data.tenants || [];
    if (!tenants.length) {
      emptyEl.style.display = 'block';
      wsEl.style.display = 'none';
      return;
    }
    emptyEl.style.display = 'none';
    wsEl.style.display = 'block';
    select.innerHTML = '';
    tenants.forEach(t => {
      const opt = document.createElement('option');
      opt.value = t.id;
      opt.textContent = t.name;
      select.appendChild(opt);
    });
    if (!activeBotsTenantId || !tenants.some(t => t.id === activeBotsTenantId)) {
      activeBotsTenantId = tenants[0].id;
    }
    select.value = activeBotsTenantId;
    const currentTenant = tenants.find(t => t.id === activeBotsTenantId);
    label.textContent = currentTenant ? `${currentTenant.name} (${currentTenant.plan})` : activeBotsTenantId;
    await Promise.all([
      loadBotsList(activeBotsTenantId),
      loadTenantKeysList(activeBotsTenantId),
      loadByokProvidersList(activeBotsTenantId),
    ]);
  } catch (e) {
    emptyEl.style.display = 'block';
    wsEl.style.display = 'none';
    showToast('Bots API unavailable: ' + e.message);
  }
}

document.getElementById('bots-tenant-select')?.addEventListener('change', (e) => {
  activeBotsTenantId = e.target.value;
  loadBotsTab();
});

document.getElementById('tenant-create-btn')?.addEventListener('click', async () => {
  const name = document.getElementById('tenant-name-input').value.trim();
  if (!name) { showToast('Tenant name required'); return; }
  const originsRaw = document.getElementById('tenant-origins-input').value.trim();
  const allowed_origins = originsRaw ? originsRaw.split(',').map(x => x.trim()).filter(Boolean) : [];
  try {
    const data = await apiFetch('/v1/tenants', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, allowed_origins, allowed_modules: ['chat', 'rag'] }),
    });
    activeBotsTenantId = data.tenant.id;
    showToast(`Created tenant "${name}"`);
    loadBotsTab();
  } catch (e) {
    showToast('Create tenant failed: ' + e.message);
  }
});

async function loadBotsList(tenantId) {
  const list = document.getElementById('bots-list');
  if (!list) return;
  list.innerHTML = '<div class="empty-note">Loading bots...</div>';
  try {
    const data = await apiFetch(`/v1/bots?tenant_id=${encodeURIComponent(tenantId)}`);
    const bots = data.bots || [];
    list.innerHTML = '';
    if (!bots.length) {
      list.innerHTML = '<div class="empty-note">No bots yet. Open "+ New Bot" below.</div>';
      return;
    }
    for (const b of bots) {
      let usedTokens = 0;
      try {
        const usage = await apiFetch(`/v1/bots/${encodeURIComponent(b.id)}/usage?tenant_id=${encodeURIComponent(tenantId)}`);
        usedTokens = usage?.totals?.chat_tokens || 0;
      } catch (_) {}

      const card = document.createElement('div');
      card.className = 'list-card';
      card.style.cursor = 'default';
      const info = document.createElement('div');
      info.style.flex = '1';
      info.style.minWidth = '0';
      const title = document.createElement('div');
      title.style.fontWeight = '500';
      title.textContent = b.name;
      const meta = document.createElement('div');
      meta.className = 'model-size';
      meta.textContent = `${b.model} · ${formatTokenCount(usedTokens)} tokens${b.strict_rag ? ' · strict RAG' : ''}`;
      info.appendChild(title);
      info.appendChild(meta);
      card.appendChild(info);

      const docBtn = document.createElement('button');
      docBtn.type = 'button';
      docBtn.className = 'btn sm';
      docBtn.textContent = 'Upload Doc';
      docBtn.title = 'Upload PDF/TXT/MD for strict tenant RAG';
      docBtn.onclick = () => {
        const inp = document.getElementById('bot-doc-file-input');
        inp.value = '';
        inp.onchange = async () => {
          const f = inp.files && inp.files[0];
          if (!f) return;
          const fd = new FormData();
          fd.append('file', f);
          try {
            const resp = await fetch(`/v1/bots/${encodeURIComponent(b.id)}/documents?tenant_id=${encodeURIComponent(tenantId)}`, {
              method: 'POST',
              body: fd,
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || 'Upload failed');
            showToast(`Indexed ${data.document.original_name} (${data.document.chars} chars)`);
          } catch (err) {
            showToast('Doc upload failed: ' + err.message);
          }
        };
        inp.click();
      };
      card.appendChild(docBtn);

      const genBtn = document.createElement('button');
      genBtn.type = 'button';
      genBtn.className = 'btn sm';
      genBtn.textContent = 'New Widget Key';
      genBtn.onclick = async () => {
        try {
          const res = await apiFetch(`/v1/tenants/${encodeURIComponent(tenantId)}/keys`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ key_type: 'widget', name: `${b.name} widget`, bot_id: b.id }),
          });
          const key = res.key.api_key;
          const snippet = `<script src="${window.location.origin}/static/widget.js" data-key="${key}"></script>`;
          document.getElementById('bot-embed-snippet').textContent = snippet;
          document.getElementById('bot-embed-box').style.display = 'block';
          showToast('Widget key generated — copy snippet now');
          loadTenantKeysList(tenantId);
        } catch (err) {
          showToast('Key error: ' + err.message);
        }
      };
      card.appendChild(genBtn);
      list.appendChild(card);
    }
  } catch (_) {
    list.innerHTML = '<div class="empty-note">Failed to load bots.</div>';
  }
}

document.getElementById('bot-embed-copy-btn')?.addEventListener('click', async () => {
  const txt = document.getElementById('bot-embed-snippet').textContent || '';
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    showToast('Embed snippet copied');
  } catch (_) {
    showToast('Copy manually from the box');
  }
});

document.getElementById('bot-create-btn')?.addEventListener('click', async () => {
  if (!activeBotsTenantId) return;
  const name = document.getElementById('bot-name-input').value.trim();
  if (!name) { showToast('Bot name required'); return; }
  const model = document.getElementById('bot-model-input').value.trim() || 'auto';
  const primary_color = document.getElementById('bot-color-input').value.trim() || '#e0a458';
  const greeting = document.getElementById('bot-greeting-input').value.trim() || 'Hi! How can I help you today?';
  const strict_rag = document.getElementById('bot-strict-rag-input').checked;
  try {
    await apiFetch('/v1/bots', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tenant_id: activeBotsTenantId, name, model, primary_color, greeting, strict_rag }),
    });
    document.getElementById('bot-name-input').value = '';
    showToast(`Created bot "${name}"`);
    loadBotsList(activeBotsTenantId);
  } catch (e) {
    showToast('Create bot failed: ' + e.message);
  }
});

async function loadTenantKeysList(tenantId) {
  const list = document.getElementById('bots-keys-list');
  if (!list) return;
  try {
    const data = await apiFetch(`/v1/tenants/${encodeURIComponent(tenantId)}/keys`);
    const keys = data.keys || [];
    list.innerHTML = '';
    if (!keys.length) {
      list.innerHTML = '<div class="empty-note" style="padding:10px;">No keys created yet.</div>';
      return;
    }
    keys.forEach(k => {
      const card = document.createElement('div');
      card.className = 'list-card';
      card.style.cursor = 'default';
      const info = document.createElement('div');
      info.style.flex = '1';
      info.style.minWidth = '0';
      const title = document.createElement('div');
      title.style.fontFamily = 'var(--font-mono)';
      title.style.fontSize = '11.5px';
      title.textContent = `${k.key_prefix}… (${k.key_type})`;
      const meta = document.createElement('div');
      meta.className = 'model-size';
      meta.textContent = `${k.name || 'unnamed'}${k.revoked ? ' · revoked' : ''}`;
      info.appendChild(title);
      info.appendChild(meta);
      card.appendChild(info);

      if (!k.revoked) {
        const revBtn = document.createElement('button');
        revBtn.type = 'button';
        revBtn.className = 'remove-provider-btn';
        revBtn.textContent = 'Revoke';
        revBtn.onclick = async () => {
          if (!confirm(`Revoke key "${k.key_prefix}…"?`)) return;
          try {
            await apiFetch(`/v1/keys/${encodeURIComponent(k.id)}`, { method: 'DELETE' });
            showToast('Key revoked');
            loadTenantKeysList(tenantId);
          } catch (err) {
            showToast('Revoke failed: ' + err.message);
          }
        };
        card.appendChild(revBtn);
      }
      list.appendChild(card);
    });
  } catch (_) {
    list.innerHTML = '<div class="empty-note" style="padding:10px;">Failed to load keys.</div>';
  }
}

async function loadByokProvidersList(tenantId) {
  const list = document.getElementById('byok-providers-list');
  if (!list) return;
  try {
    const data = await apiFetch(`/v1/tenants/${encodeURIComponent(tenantId)}/providers`);
    const items = data.providers || [];
    list.innerHTML = '';
    if (!items.length) {
      list.innerHTML = '<div class="empty-note" style="padding:6px;">No BYOK keys — bots use global server keys.</div>';
      return;
    }
    items.forEach(p => {
      const row = document.createElement('div');
      row.className = 'list-card';
      row.style.cursor = 'default';
      const info = document.createElement('div');
      info.style.flex = '1';
      info.textContent = `${p.provider_name} (${p.provider_type})`;
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'remove-provider-btn';
      del.textContent = 'Remove';
      del.onclick = async () => {
        if (!confirm(`Remove BYOK key for "${p.provider_name}"?`)) return;
        try {
          await apiFetch(`/v1/tenants/${encodeURIComponent(tenantId)}/providers/${encodeURIComponent(p.provider_name)}`, { method: 'DELETE' });
          showToast(`Removed BYOK key for ${p.provider_name}`);
          loadByokProvidersList(tenantId);
        } catch (err) {
          showToast('Remove failed: ' + err.message);
        }
      };
      row.appendChild(info);
      row.appendChild(del);
      list.appendChild(row);
    });
  } catch (_) {
    list.innerHTML = '<div class="empty-note" style="padding:6px;">Failed to load BYOK keys.</div>';
  }
}

document.getElementById('byok-save-btn')?.addEventListener('click', async () => {
  if (!activeBotsTenantId) return;
  const provider_name = document.getElementById('byok-provider-name').value.trim();
  const provider_type = document.getElementById('byok-provider-type').value;
  const base_url = document.getElementById('byok-base-url').value.trim() || null;
  const api_key = document.getElementById('byok-api-key').value.trim();
  if (!provider_name || !api_key) {
    showToast('Provider name and API key required');
    return;
  }
  try {
    await apiFetch(`/v1/tenants/${encodeURIComponent(activeBotsTenantId)}/providers`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider_name, provider_type, base_url, api_key }),
    });
    document.getElementById('byok-api-key').value = '';
    showToast(`Saved encrypted BYOK key for ${provider_name}`);
    loadByokProvidersList(activeBotsTenantId);
  } catch (e) {
    showToast('BYOK save failed: ' + e.message);
  }
});

// ── Add Provider Modal ─────────────────────────────────────────

const PROVIDER_PRESETS = {
  groq: { name: 'groq', type: 'openai_compatible', base_url: 'https://api.groq.com/openai/v1' },
  anthropic: { name: 'anthropic', type: 'anthropic', base_url: '' },
  openai: { name: 'openai', type: 'openai', base_url: '' },
  gemini: { name: 'gemini', type: 'gemini', base_url: '' },
  openrouter: { name: 'openrouter', type: 'openai_compatible', base_url: 'https://openrouter.ai/api/v1' },
  deepseek: { name: 'deepseek', type: 'openai_compatible', base_url: 'https://api.deepseek.com/v1' },
  mistral: { name: 'mistral', type: 'mistral', base_url: '' },
  cohere: { name: 'cohere', type: 'cohere', base_url: '' },
};

function applyProviderPreset(key) {
  const p = PROVIDER_PRESETS[key];
  if (!p) return;
  document.getElementById('add-provider-name').value = p.name;
  document.getElementById('add-provider-type').value = p.type;
  document.getElementById('add-provider-base-url').value = p.base_url;
  document.getElementById('add-provider-error').textContent = '';
  toggleProviderFields();
  document.getElementById('add-provider-api-key').focus();
}

function toggleProviderFields() {
  const type = document.getElementById('add-provider-type').value;
  const baseUrlSection = document.getElementById('add-provider-base-url-section');
  baseUrlSection.style.display = type === 'openai_compatible' ? 'block' : 'none';
}

function showAddProviderModal() {
  document.getElementById('add-provider-modal').style.display = 'flex';
  document.getElementById('add-provider-error').textContent = '';
  document.getElementById('add-provider-name').value = '';
  document.getElementById('add-provider-base-url').value = '';
  document.getElementById('add-provider-api-key').value = '';
  toggleProviderFields();
}

function closeAddProviderModal() {
  document.getElementById('add-provider-modal').style.display = 'none';
}

document.getElementById('add-provider-close').onclick = closeAddProviderModal;
document.getElementById('add-provider-modal').onclick = (e) => {
  if (e.target === e.currentTarget) closeAddProviderModal();
};

document.getElementById('add-provider-submit').onclick = async () => {
  const name = document.getElementById('add-provider-name').value.trim();
  const type = document.getElementById('add-provider-type').value;
  const baseUrl = document.getElementById('add-provider-base-url').value.trim();
  const apiKey = document.getElementById('add-provider-api-key').value.trim();
  const errEl = document.getElementById('add-provider-error');

  if (!name) { errEl.textContent = 'Provider name is required'; return; }
  if (type === 'openai_compatible' && !baseUrl) { errEl.textContent = 'Base URL is required for OpenAI Compatible'; return; }
  if (!apiKey) { errEl.textContent = 'API key is required'; return; }

  try {
    const btn = document.getElementById('add-provider-submit');
    btn.textContent = 'Adding & detecting models...';
    btn.disabled = true;
    const data = await API.addProvider({ name, type, api_key: apiKey, base_url: baseUrl || undefined });
    const count = (data.detected_models || []).length;
    if (data.warning) {
      showToast(`Provider "${name}" saved, but model detection failed: ${data.warning}`);
    } else {
      showToast(`Provider "${name}" added! ${count} model(s) auto-detected.`);
    }
    closeAddProviderModal();
    if (settingsModal && settingsModal.style.display === 'flex') refreshProvidersList();
    loadModels();
  } catch(e) {
    errEl.textContent = e.message;
  } finally {
    const btn = document.getElementById('add-provider-submit');
    btn.textContent = 'Add Provider';
    btn.disabled = false;
  }
};

// ── Image Editor ─────────────────────────────────────────────────────
let currentImagePath = null;

function openImageEditor() {
  document.getElementById('img-editor-modal').style.display = 'flex';
  currentImagePath = null;
  document.getElementById('img-preview').style.display = 'none';
  document.getElementById('edit-actions').style.display = 'none';
  document.getElementById('edit-result').style.display = 'none';
  document.getElementById('img-upload-area').style.display = 'block';
}

function closeImageEditor() {
  document.getElementById('img-editor-modal').style.display = 'none';
}

function updateEditParams() {
  const action = document.getElementById('edit-action-select').value;
  const paramsDiv = document.getElementById('edit-params');
  let html = '';

  // Add strength slider listener if exists
  setTimeout(() => {
    const strengthSlider = document.getElementById('param-strength');
    const strengthVal = document.getElementById('strength-val');
    if (strengthSlider && strengthVal) {
      strengthSlider.oninput = () => strengthVal.textContent = strengthSlider.value;
    }
  }, 0);

  switch(action) {
    case 'resize':
      html = '<input type="number" id="param-width" placeholder="Width" value="800"/>' +
             '<input type="number" id="param-height" placeholder="Height" value="600"/>';
      break;
    case 'crop':
      html = '<input type="number" id="param-x" placeholder="X" value="0"/>' +
             '<input type="number" id="param-y" placeholder="Y" value="0"/>' +
             '<input type="number" id="param-width" placeholder="Width" value="100"/>' +
             '<input type="number" id="param-height" placeholder="Height" value="100"/>';
      break;
    case 'rotate':
      html = '<input type="number" id="param-degrees" placeholder="Degrees" value="90"/>';
      break;
    case 'blur':
    case 'sharpen':
      html = '<input type="number" id="param-factor" placeholder="Factor (1-5)" value="2"/>';
      break;
    case 'brightness':
    case 'contrast':
      html = '<input type="number" id="param-factor" placeholder="Factor (0.1-3)" value="1.2" step="0.1"/>';
      break;
    case 'text':
      html = '<input type="text" id="param-text" placeholder="Text"/>' +
             '<input type="number" id="param-x" placeholder="X" value="10"/>' +
             '<input type="number" id="param-y" placeholder="Y" value="10"/>' +
             '<input type="number" id="param-font-size" placeholder="Font Size" value="24"/>' +
             '<input type="text" id="param-color" placeholder="Color (R,G,B)" value="255,255,255"/>';
      break;
    case 'border':
      html = '<input type="number" id="param-border-width" placeholder="Border Width" value="5"/>' +
             '<input type="text" id="param-border-color" placeholder="Color (R,G,B)" value="0,0,0"/>';
      break;
    case 'ai_edit':
      html = '<textarea id="param-prompt" placeholder="Describe what you want to change in the image (e.g., &#34;change sky to orange sunset while keeping the person&#34;)..." style="width:100%;padding:8px;margin:4px 0;border-radius:6px;background:#333;color:#fff;border:1px solid #555;min-height:80px;"></textarea>' +
             '<div style="display:flex;gap:8px;align-items:center;margin-top:8px;">' +
               '<label style="flex:1;">Strength: <span id="strength-val">0.5</span></label>' +
               '<input type="range" id="param-strength" min="0.1" max="0.7" value="0.5" step="0.05" style="flex:2;"/>' +
             '</div>' +
             '<small style="color:#888;margin-top:4px;display:block;">Lower = stays consistent with original, Higher = more dramatic changes</small>' +
             '<input type="number" id="param-seed" placeholder="Seed (optional)" style="margin-top:8px;"/>' +
             '<label style="display:flex;align-items:center;margin-top:8px;gap:8px;"><input type="checkbox" id="param-high-quality" checked/> High Quality Mode</label>';
      break;
  }

  paramsDiv.innerHTML = html;
}

document.getElementById('img-btn').onclick = () => {
  setAttachMenuOpen(false);
  openImageEditor();
};

document.getElementById('img-file-input').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  try {
    const data = await API.uploadImage(file);
    if (data.success) {
      currentImagePath = data.filepath;
      const preview = document.getElementById('preview-img');
      preview.src = URL.createObjectURL(file);
      document.getElementById('img-preview').style.display = 'block';
      document.getElementById('img-info').textContent = `${file.name} (${(file.size/1024).toFixed(1)} KB)`;
      document.getElementById('edit-actions').style.display = 'block';
      document.getElementById('img-upload-area').style.display = 'none';
      updateEditParams();
    } else {
      showToast(data.message);
    }
  } catch(e) {
    showToast('Upload failed: ' + e.message);
  }
};

document.getElementById('edit-action-select').onchange = updateEditParams;

document.getElementById('apply-edit-btn').onclick = async () => {
  if (!currentImagePath) {
    showToast('Please upload an image first');
    return;
  }

  const action = document.getElementById('edit-action-select').value;
  const req = { action, filepath: currentImagePath };

  const getVal = (id) => document.getElementById(id)?.value;

  switch(action) {
    case 'resize':
      req.width = parseInt(getVal('param-width')) || 800;
      req.height = parseInt(getVal('param-height')) || 600;
      break;
    case 'crop':
      req.x = parseInt(getVal('param-x')) || 0;
      req.y = parseInt(getVal('param-y')) || 0;
      req.width = parseInt(getVal('param-width')) || 100;
      req.height = parseInt(getVal('param-height')) || 100;
      break;
    case 'rotate':
      req.degrees = parseFloat(getVal('param-degrees')) || 90;
      break;
    case 'blur':
      req.radius = parseInt(getVal('param-factor')) || 2;
      break;
    case 'sharpen':
      req.factor = parseFloat(getVal('param-factor')) || 1.5;
      break;
    case 'brightness':
    case 'contrast':
      req.factor = parseFloat(getVal('param-factor')) || 1.2;
      break;
    case 'text':
      req.text = getVal('param-text') || '';
      req.x = parseInt(getVal('param-x')) || 10;
      req.y = parseInt(getVal('param-y')) || 10;
      req.font_size = parseInt(getVal('param-font-size')) || 24;
      req.color = getVal('param-color') || '255,255,255';
      break;
    case 'border':
      req.border_width = parseInt(getVal('param-border-width')) || 5;
      req.border_color = getVal('param-border-color') || '0,0,0';
      break;
    case 'ai_edit':
      const prompt = getVal('param-prompt');
      if (!prompt) {
        showToast('Please enter a prompt for AI editing');
        return;
      }
      showToast('AI editing image... (this may take a while)');
      try {
        const data = await API.aiEditImage({
          filepath: currentImagePath,
          prompt: prompt,
          strength: parseFloat(getVal('param-strength')) || 0.6,
          seed: getVal('param-seed') ? parseInt(getVal('param-seed')) : null,
          high_quality: document.getElementById('param-high-quality').checked
        });
        if (data.success) {
          const resultDiv = document.getElementById('edit-result');
          const resultImg = document.getElementById('result-img');
          resultImg.src = `/images/${data.filename}`;
          resultDiv.style.display = 'block';
          showToast('AI edit applied successfully!');
          currentImagePath = data.filename;
        } else {
          showToast(data.message);
        }
      } catch(e) {
        showToast('AI edit failed: ' + e.message);
      }
      return;
  }

  try {
    const data = await API.editImage(req);
    if (data.success) {
      const resultDiv = document.getElementById('edit-result');
      const resultImg = document.getElementById('result-img');
      resultImg.src = data.filepath;
      resultDiv.style.display = 'block';
      showToast('Edit applied successfully!');
      currentImagePath = data.filepath;
    } else {
      showToast(data.message);
    }
  } catch(e) {
    showToast('Edit failed: ' + e.message);
  }
};

document.getElementById('reset-img-btn').onclick = () => {
  document.getElementById('img-file-input').value = '';
  currentImagePath = null;
  document.getElementById('img-preview').style.display = 'none';
  document.getElementById('edit-actions').style.display = 'none';
  document.getElementById('edit-result').style.display = 'none';
  document.getElementById('img-upload-area').style.display = 'block';
};



// ── Health Status, Memory, Library, PDF & Welcome Prompts ─────────
function applyModuleVisibility(enabledList, sandboxFlag) {
  isSandboxMode = Boolean(sandboxFlag);
  enabledModulesSet = new Set(enabledList || []);
  const showIf = (elId, mod) => {
    const el = document.getElementById(elId);
    if (el) el.style.display = enabledModulesSet.has(mod) ? '' : 'none';
  };
  showIf('draw-btn', 'images');
  showIf('img-btn', 'images');
  showIf('lib-tab-images', 'images');
  showIf('pdf-gen-menu-btn', 'pdf_gen');
  showIf('lib-tab-pdfs', 'pdf_gen');
  showIf('set-tab-bots', 'website_bot');
  const sbxPill = document.getElementById('sandbox-pill');
  if (sbxPill) sbxPill.style.display = isSandboxMode ? 'inline-flex' : 'none';
  const pgLink = document.getElementById('playground-link');
  if (pgLink) pgLink.style.display = enabledModulesSet.has('coding_agent') ? 'inline-flex' : 'none';
  if (currentPersonalityId === 'coding_agent') updatePersonalitySidebarUI();
}

function wireTabByokControls() {
  const saveBtn = document.getElementById('tab-byok-save-btn');
  const clearBtn = document.getElementById('tab-byok-clear-btn');
  const statusEl = document.getElementById('tab-byok-status');
  const provEl = document.getElementById('tab-byok-provider');
  const modelEl = document.getElementById('tab-byok-model');
  const baseEl = document.getElementById('tab-byok-base-url');
  const keyEl = document.getElementById('tab-byok-key');
  const syncStatus = () => {
    if (!statusEl) return;
    const activeKey = sessionStorage.getItem('doremon_byok_key');
    statusEl.textContent = activeKey
      ? `Active for this tab (${sessionStorage.getItem('doremon_byok_provider') || 'openai_compatible'})`
      : 'Using server default model';
  };
  if (provEl && sessionStorage.getItem('doremon_byok_provider')) provEl.value = sessionStorage.getItem('doremon_byok_provider');
  if (modelEl && sessionStorage.getItem('doremon_byok_model')) modelEl.value = sessionStorage.getItem('doremon_byok_model');
  if (baseEl && sessionStorage.getItem('doremon_byok_base_url')) baseEl.value = sessionStorage.getItem('doremon_byok_base_url');
  saveBtn?.addEventListener('click', () => {
    const k = (keyEl?.value || '').trim();
    if (!k) { showToast('Enter an API key first'); return; }
    sessionStorage.setItem('doremon_byok_key', k);
    sessionStorage.setItem('doremon_byok_provider', provEl?.value || 'openai_compatible');
    sessionStorage.setItem('doremon_byok_model', (modelEl?.value || '').trim());
    sessionStorage.setItem('doremon_byok_base_url', (baseEl?.value || '').trim());
    if (keyEl) keyEl.value = '';
    syncStatus();
    showToast('Personal key active for this tab only');
  });
  clearBtn?.addEventListener('click', () => {
    ['doremon_byok_key', 'doremon_byok_provider', 'doremon_byok_model', 'doremon_byok_base_url'].forEach(k => sessionStorage.removeItem(k));
    if (keyEl) keyEl.value = '';
    syncStatus();
    showToast('Cleared personal tab key');
  });
  syncStatus();
}
wireTabByokControls();

async function refreshHealthStatus() {
  const dot = document.getElementById('health-dot');
  const txt = document.getElementById('health-text');
  const badge = document.getElementById('health-badge');
  if (!dot || !txt) return;
  try {
    const r = await fetch('/health', { headers: { 'X-Client-ID': getClientId() } });
    const data = await r.json();
    const ok = r.ok && data.status === 'ok';
    dot.classList.toggle('online', ok);
    dot.classList.toggle('offline', !ok);
    txt.textContent = ok ? (data.sandbox_mode ? 'sandbox' : 'online') : 'issue';
    applyModuleVisibility(data.enabled_modules, data.sandbox_mode);
    if (badge) {
      badge.title = `Modules: ${(data.enabled_modules || []).join(', ')} | Sandbox: ${data.sandbox_mode ? 'on' : 'off'} | Vectors: ${data.chromadb_records ?? 0} | Ollama: ${data.ollama_reachable ? 'up' : 'down'}`;
    }
  } catch (_) {
    dot.classList.remove('online');
    dot.classList.add('offline');
    txt.textContent = 'offline';
  }
}
refreshHealthStatus();
setInterval(refreshHealthStatus, 30000);

// Welcome prompt chips
document.querySelectorAll('.prompt-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    const prompt = chip.getAttribute('data-prompt') || '';
    msgInput.value = prompt;
    autoResizeTextarea();
    msgInput.focus();
  });
});

// Unified Memory Modal (Pinned Facts + Recent Vectors)
const memoryModal = document.getElementById('memory-modal');
const memTabFacts = document.getElementById('mem-tab-facts');
const memTabVectors = document.getElementById('mem-tab-vectors');
const memPanelFacts = document.getElementById('mem-panel-facts');
const memPanelVectors = document.getElementById('mem-panel-vectors');

function switchMemoryTab(tab) {
  memTabFacts?.classList.toggle('active', tab === 'facts');
  memTabVectors?.classList.toggle('active', tab === 'vectors');
  if (memPanelFacts) memPanelFacts.style.display = tab === 'facts' ? 'block' : 'none';
  if (memPanelVectors) memPanelVectors.style.display = tab === 'vectors' ? 'block' : 'none';
  if (tab === 'facts') loadFactsList();
  else loadVectorsList();
}

async function loadFactsList() {
  const list = document.getElementById('facts-list');
  if (!list) return;
  list.innerHTML = '<div class="empty-note">Loading...</div>';
  try {
    const r = await fetch('/memory/facts');
    const data = await r.json();
    const facts = data.facts || [];
    list.innerHTML = '';
    if (!facts.length) {
      list.innerHTML = '<div class="empty-note">No pinned facts yet. Pin one above or say "Remember that..." in chat.</div>';
      return;
    }
    facts.forEach(fact => {
      const row = document.createElement('div');
      row.className = 'list-card';
      row.style.cursor = 'default';
      const span = document.createElement('span');
      span.style.flex = '1';
      span.textContent = fact.content;
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'modal-close';
      del.style.fontSize = '16px';
      del.textContent = '×';
      del.title = 'Delete fact';
      del.onclick = async () => {
        await fetch(`/memory/facts/${encodeURIComponent(fact.id)}`, { method: 'DELETE' });
        loadFactsList();
      };
      row.appendChild(span);
      row.appendChild(del);
      list.appendChild(row);
    });
  } catch (_) {
    list.innerHTML = '<div class="empty-note">Failed to load facts.</div>';
  }
}

async function loadVectorsList() {
  const list = document.getElementById('vectors-list');
  if (!list) return;
  list.innerHTML = '<div class="empty-note">Loading...</div>';
  try {
    const data = await API.getMemories();
    const memories = data.memories || [];
    list.innerHTML = '';
    if (!memories.length) {
      list.innerHTML = '<div class="empty-note">No vector memories stored yet.</div>';
      return;
    }
    memories.forEach(m => {
      const card = document.createElement('div');
      card.className = 'list-card';
      card.style.flexDirection = 'column';
      card.style.alignItems = 'flex-start';
      card.style.gap = '4px';
      card.style.cursor = 'default';
      const role = document.createElement('span');
      role.className = 'model-size';
      role.textContent = m.role || 'memory';
      const body = document.createElement('div');
      body.style.fontSize = '12.5px';
      body.style.color = 'var(--text-secondary)';
      body.textContent = (m.content || '').slice(0, 220);
      card.appendChild(role);
      card.appendChild(body);
      list.appendChild(card);
    });
  } catch (_) {
    list.innerHTML = '<div class="empty-note">RAG module disabled or failed to load.</div>';
  }
}

document.getElementById('memory-btn')?.addEventListener('click', () => {
  memoryModal.style.display = 'flex';
  switchMemoryTab('facts');
});
document.getElementById('memory-modal-close')?.addEventListener('click', () => { memoryModal.style.display = 'none'; });
memoryModal?.addEventListener('click', (e) => { if (e.target === memoryModal) memoryModal.style.display = 'none'; });
memTabFacts?.addEventListener('click', () => switchMemoryTab('facts'));
memTabVectors?.addEventListener('click', () => switchMemoryTab('vectors'));

document.getElementById('fact-add-btn')?.addEventListener('click', async () => {
  const input = document.getElementById('fact-input');
  const content = input.value.trim();
  if (!content) return;
  const r = await fetch('/memory/facts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  });
  if (r.ok) {
    input.value = '';
    loadFactsList();
    showToast('Fact pinned');
  }
});
document.getElementById('fact-input')?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') document.getElementById('fact-add-btn')?.click();
});

// Media Library Modal
const libraryModal = document.getElementById('library-modal');
const libTabImages = document.getElementById('lib-tab-images');
const libTabPdfs = document.getElementById('lib-tab-pdfs');

async function loadLibraryTab(kind) {
  const grid = document.getElementById('library-grid');
  if (!grid) return;
  libTabImages?.classList.toggle('active', kind === 'images');
  libTabPdfs?.classList.toggle('active', kind === 'pdfs');
  grid.innerHTML = '<div class="empty-note">Loading...</div>';
  try {
    const r = await fetch(kind === 'images' ? '/images' : '/pdfs');
    const data = await r.json();
    const items = (kind === 'images' ? data.images : data.pdfs) || [];
    grid.innerHTML = '';
    if (!items.length) {
      grid.innerHTML = `<div class="empty-note">No generated ${kind} yet.</div>`;
      return;
    }
    items.forEach(item => {
      const card = document.createElement('a');
      card.href = item.url;
      card.target = '_blank';
      card.rel = 'noopener';
      card.className = 'lib-card';
      if (kind === 'images') {
        const img = document.createElement('img');
        img.src = item.url;
        img.className = 'lib-thumb';
        card.appendChild(img);
      } else {
        const icon = document.createElement('div');
        icon.className = 'lib-pdf-icon';
        icon.innerHTML = '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>';
        card.appendChild(icon);
      }
      const label = document.createElement('div');
      label.className = 'lib-name';
      label.textContent = item.filename;
      card.appendChild(label);
      grid.appendChild(card);
    });
  } catch (_) {
    grid.innerHTML = '<div class="empty-note">Module disabled or failed to load.</div>';
  }
}

document.getElementById('library-btn')?.addEventListener('click', () => {
  libraryModal.style.display = 'flex';
  loadLibraryTab('images');
});
document.getElementById('library-modal-close')?.addEventListener('click', () => { libraryModal.style.display = 'none'; });
libraryModal?.addEventListener('click', (e) => { if (e.target === libraryModal) libraryModal.style.display = 'none'; });
libTabImages?.addEventListener('click', () => loadLibraryTab('images'));
libTabPdfs?.addEventListener('click', () => loadLibraryTab('pdfs'));

// Generate PDF Modal (inside + menu)
const pdfGenModal = document.getElementById('pdf-gen-modal');
document.getElementById('pdf-gen-menu-btn')?.addEventListener('click', () => {
  setAttachMenuOpen(false);
  pdfGenModal.style.display = 'flex';
});
document.getElementById('pdf-gen-modal-close')?.addEventListener('click', () => { pdfGenModal.style.display = 'none'; });
pdfGenModal?.addEventListener('click', (e) => { if (e.target === pdfGenModal) pdfGenModal.style.display = 'none'; });
document.getElementById('pdf-gen-submit')?.addEventListener('click', async () => {
  const title = document.getElementById('pdf-gen-title').value.trim();
  const content = document.getElementById('pdf-gen-content').value.trim();
  const filename = document.getElementById('pdf-gen-filename').value.trim() || null;
  if (!title && !content) {
    showToast('Enter a title or content');
    return;
  }
  const r = await fetch('/pdf/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Client-ID': getClientId() },
    body: JSON.stringify({ title, content, filename }),
  });
  const data = await r.json();
  if (data.success && data.filename) {
    pdfGenModal.style.display = 'none';
    welcome.classList.add('hidden');
    const bubble = addMessage('bot', data.message);
    const card = document.createElement('div');
    card.className = 'pdf-preview-card';
    card.style.marginTop = '10px';
    const link = document.createElement('a');
    link.className = 'pdf-open-btn';
    link.href = isSandboxMode ? `${data.url}?client_id=${encodeURIComponent(getClientId())}` : data.url;
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = 'Download PDF';
    card.appendChild(link);
    appendStreamedMedia(bubble, card);
    showToast('PDF generated');
  } else {
    showToast(data.message || data.detail || 'PDF generation failed');
  }
});
