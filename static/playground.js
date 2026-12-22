(() => {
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

  function getByokHeaders() {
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

  const clientId = getClientId();
  let activeFilePath = null;
  let pgSessionId = null;
  let isDirty = false;
  let isStreaming = false;
  let pendingReqId = null;
  let activeAbort = null;

  const fileListEl = document.getElementById('file-list');
  const editorEl = document.getElementById('code-editor');
  const previewEl = document.getElementById('preview-frame');
  const activeLabel = document.getElementById('active-file-label');
  const saveBtn = document.getElementById('save-file-btn');
  const statsEl = document.getElementById('workspace-stats');
  const chatEl = document.getElementById('pg-chat-messages');
  const promptEl = document.getElementById('pg-prompt-input');
  const sendBtn = document.getElementById('pg-send-btn');
  const statusEl = document.getElementById('pg-status-line');
  const toastEl = document.getElementById('toast');
  const exportBtn = document.getElementById('export-zip-btn');
  const approvalBar = document.getElementById('pg-approval-bar');
  const approvalText = document.getElementById('pg-approval-text');

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.style.display = 'block';
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { toastEl.style.display = 'none'; }, 2400);
  }

  async function api(url, opts = {}) {
    const headers = Object.assign({ 'X-Client-ID': clientId }, opts.headers || {});
    const res = await fetch(url, Object.assign({}, opts, { headers }));
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Request failed');
    }
    return res.json();
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function updatePreview() {
    if (!activeFilePath) {
      previewEl.srcdoc = '<!doctype html><html><body style="font-family:sans-serif;padding:24px;color:#555;">Select an <code>.html</code>, <code>.svg</code>, or <code>.md</code> file to preview.</body></html>';
      return;
    }
    const ext = activeFilePath.toLowerCase().split('.').pop();
    const content = editorEl.value || '';
    if (ext === 'html' || ext === 'htm') {
      previewEl.srcdoc = content;
    } else if (ext === 'svg') {
      previewEl.srcdoc = `<!doctype html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#111;">${content}</body></html>`;
    } else if (ext === 'md') {
      previewEl.srcdoc = `<!doctype html><html><body style="font-family:sans-serif;padding:20px;line-height:1.55;color:#111;white-space:pre-wrap;">${escapeHtml(content)}</body></html>`;
    } else {
      previewEl.srcdoc = `<!doctype html><html><body style="font-family:monospace;padding:16px;white-space:pre-wrap;font-size:12px;color:#222;">${escapeHtml(content)}</body></html>`;
    }
  }

  const collapsedDirs = new Set();

  function buildTree(files, dirs) {
    const root = { name: '', path: '', dirs: new Map(), files: [] };
    const ensureDir = (dirPath) => {
      if (!dirPath) return root;
      const parts = dirPath.split('/').filter(Boolean);
      let node = root;
      let cur = '';
      for (const part of parts) {
        cur = cur ? `${cur}/${part}` : part;
        if (!node.dirs.has(part)) {
          node.dirs.set(part, { name: part, path: cur, dirs: new Map(), files: [] });
        }
        node = node.dirs.get(part);
      }
      return node;
    };
    (dirs || []).forEach(d => ensureDir(d));
    (files || []).forEach(f => {
      const idx = f.path.lastIndexOf('/');
      const parentPath = idx >= 0 ? f.path.slice(0, idx) : '';
      const baseName = idx >= 0 ? f.path.slice(idx + 1) : f.path;
      const parent = ensureDir(parentPath);
      parent.files.push({ ...f, name: baseName });
    });
    return root;
  }

  function renderTreeNode(node, depth, container) {
    const sortedDirs = Array.from(node.dirs.values()).sort((a, b) => a.name.localeCompare(b.name));
    sortedDirs.forEach(d => {
      const isCollapsed = collapsedDirs.has(d.path);
      const row = document.createElement('div');
      row.className = 'file-row folder-row';
      row.style.paddingLeft = `${8 + depth * 12}px`;
      const name = document.createElement('span');
      name.className = 'file-row-name';
      name.textContent = `${isCollapsed ? '▸' : '▾'} ${d.name}/`;
      name.title = d.path;
      name.onclick = () => {
        if (collapsedDirs.has(d.path)) collapsedDirs.delete(d.path);
        else collapsedDirs.add(d.path);
        refreshFiles(true);
      };
      const actions = document.createElement('span');
      actions.className = 'file-actions';
      const ren = document.createElement('button');
      ren.className = 'file-del rename';
      ren.type = 'button';
      ren.title = 'Rename folder';
      ren.textContent = '✎';
      ren.onclick = async (e) => {
        e.stopPropagation();
        const next = prompt(`Rename folder "${d.path}" to:`, d.path);
        if (!next || next.trim() === d.path) return;
        try {
          await api('/sandbox/rename', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ old_path: d.path, new_path: next.trim() }),
          });
          if (activeFilePath && activeFilePath.startsWith(d.path + '/')) {
            activeFilePath = next.trim() + activeFilePath.slice(d.path.length);
            activeLabel.textContent = activeFilePath;
          }
          refreshFiles(true);
        } catch (err) {
          showToast(err.message);
        }
      };
      const del = document.createElement('button');
      del.className = 'file-del';
      del.type = 'button';
      del.title = 'Delete folder';
      del.textContent = '×';
      del.onclick = async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete folder "${d.path}" and all contents?`)) return;
        try {
          await api(`/sandbox/dir?path=${encodeURIComponent(d.path)}`, { method: 'DELETE' });
          if (activeFilePath && activeFilePath.startsWith(d.path + '/')) {
            activeFilePath = null;
            editorEl.value = '';
            activeLabel.textContent = 'No file selected';
            saveBtn.disabled = true;
            updatePreview();
          }
          refreshFiles(true);
        } catch (err) {
          showToast(err.message);
        }
      };
      actions.appendChild(ren);
      actions.appendChild(del);
      row.appendChild(name);
      row.appendChild(actions);
      container.appendChild(row);
      if (!isCollapsed) renderTreeNode(d, depth + 1, container);
    });

    const sortedFiles = [...node.files].sort((a, b) => a.name.localeCompare(b.name));
    sortedFiles.forEach(f => {
      const row = document.createElement('div');
      row.className = 'file-row' + (f.path === activeFilePath ? ' active' : '');
      row.dataset.path = f.path;
      row.style.paddingLeft = `${10 + depth * 12}px`;
      const name = document.createElement('span');
      name.className = 'file-row-name';
      name.textContent = f.name;
      name.title = `${f.path} (${f.size_bytes} bytes)`;
      name.onclick = () => openFile(f.path);
      const actions = document.createElement('span');
      actions.className = 'file-actions';
      const ren = document.createElement('button');
      ren.className = 'file-del rename';
      ren.type = 'button';
      ren.title = 'Rename / move file';
      ren.textContent = '✎';
      ren.onclick = async (e) => {
        e.stopPropagation();
        const next = prompt(`Rename/move "${f.path}" to:`, f.path);
        if (!next || next.trim() === f.path) return;
        try {
          await api('/sandbox/rename', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ old_path: f.path, new_path: next.trim() }),
          });
          if (activeFilePath === f.path) {
            activeFilePath = next.trim();
            activeLabel.textContent = activeFilePath;
          }
          refreshFiles(true);
        } catch (err) {
          showToast(err.message);
        }
      };
      const del = document.createElement('button');
      del.className = 'file-del';
      del.type = 'button';
      del.title = 'Delete file';
      del.textContent = '×';
      del.onclick = async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete ${f.path}?`)) return;
        try {
          await api(`/sandbox/file?path=${encodeURIComponent(f.path)}`, { method: 'DELETE' });
          if (activeFilePath === f.path) {
            activeFilePath = null;
            editorEl.value = '';
            activeLabel.textContent = 'No file selected';
            saveBtn.disabled = true;
            updatePreview();
          }
          refreshFiles(true);
        } catch (err) {
          showToast(err.message);
        }
      };
      actions.appendChild(ren);
      actions.appendChild(del);
      row.appendChild(name);
      row.appendChild(actions);
      container.appendChild(row);
    });
  }

  async function refreshFiles(keepSelection = true) {
    try {
      const [info, data] = await Promise.all([api('/sandbox/info'), api('/sandbox/files')]);
      const badge = document.getElementById('sandbox-badge');
      if (badge) badge.textContent = info.sandbox_mode ? 'Private Sandbox' : 'Local Workspace';
      if (statsEl) {
        statsEl.textContent = `${info.file_count} file(s) · ${(info.total_bytes / 1024).toFixed(1)} KB`;
      }
      if (exportBtn) {
        exportBtn.href = `/sandbox/export?client_id=${encodeURIComponent(clientId)}`;
      }
      const files = data.files || [];
      const dirs = data.dirs || [];
      if (!files.length && !dirs.length) {
        fileListEl.innerHTML = '<div class="empty-hint">Your project is empty.<br/>Pick a template above (<b>Init</b>), click <b>+ File</b> / <b>+ Dir</b>, or ask the Coding Agent to build a project.</div>';
        return;
      }
      fileListEl.innerHTML = '';
      renderTreeNode(buildTree(files, dirs), 0, fileListEl);
      if (!keepSelection && files.length && !activeFilePath) {
        const preferred = files.find(f => f.path.endsWith('index.html')) || files[0];
        openFile(preferred.path);
      }
    } catch (err) {
      fileListEl.innerHTML = `<div class="empty-hint">${escapeHtml(err.message)}</div>`;
    }
  }

  async function openFile(relPath) {
    try {
      const data = await api(`/sandbox/file?path=${encodeURIComponent(relPath)}`);
      activeFilePath = data.path;
      editorEl.value = data.content;
      isDirty = false;
      saveBtn.disabled = true;
      activeLabel.textContent = activeFilePath;
      updatePreview();
      document.querySelectorAll('.file-row').forEach(el => {
        el.classList.toggle('active', el.dataset.path === activeFilePath);
      });
      if (window.innerWidth <= 1024 && typeof setMobilePane === 'function') {
        setMobilePane('editor');
      }
    } catch (err) {
      showToast(err.message);
    }
  }

  async function saveActiveFile() {
    if (!activeFilePath) return;
    try {
      await api('/sandbox/file', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: activeFilePath, content: editorEl.value }),
      });
      isDirty = false;
      saveBtn.disabled = true;
      activeLabel.textContent = activeFilePath;
      updatePreview();
      showToast(`Saved ${activeFilePath}`);
      refreshFiles(true);
    } catch (err) {
      showToast(err.message);
    }
  }

  editorEl.addEventListener('input', () => {
    if (!activeFilePath) return;
    isDirty = true;
    saveBtn.disabled = false;
    activeLabel.textContent = `${activeFilePath} *`;
    clearTimeout(editorEl._pt);
    editorEl._pt = setTimeout(updatePreview, 250);
  });
  editorEl.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      saveActiveFile();
    }
  });
  saveBtn.onclick = saveActiveFile;

  document.querySelectorAll('.mode-tab').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('.mode-tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const wrap = document.getElementById('editor-wrap');
      wrap.className = `editor-wrap mode-${btn.dataset.mode}`;
    };
  });

  // Mobile / tablet single-pane tab switcher
  const pgLayout = document.getElementById('pg-layout');
  const setMobilePane = (pane) => {
    if (!pgLayout) return;
    const wrap = document.getElementById('editor-wrap');
    document.querySelectorAll('.mobile-pane-tab').forEach(b => b.classList.toggle('active', b.dataset.pane === pane));
    if (pane === 'preview') {
      pgLayout.dataset.mobilePane = 'editor';
      if (wrap) wrap.className = 'editor-wrap mode-preview';
      updatePreview();
    } else if (pane === 'editor') {
      pgLayout.dataset.mobilePane = 'editor';
      if (wrap) wrap.className = window.innerWidth <= 1024 ? 'editor-wrap mode-code' : 'editor-wrap mode-split';
    } else {
      pgLayout.dataset.mobilePane = pane;
    }
  };
  document.querySelectorAll('.mobile-pane-tab').forEach(btn => {
    btn.onclick = () => setMobilePane(btn.dataset.pane);
  });
  if (window.innerWidth <= 1024) {
    setMobilePane('chat');
  }

  const newFileBox = document.getElementById('new-file-box');
  const newFileInput = document.getElementById('new-file-input');
  const newFolderBox = document.getElementById('new-folder-box');
  const newFolderInput = document.getElementById('new-folder-input');
  document.getElementById('new-file-btn').onclick = () => {
    newFolderBox.classList.remove('open');
    newFileBox.classList.toggle('open');
    if (newFileBox.classList.contains('open')) newFileInput.focus();
  };
  document.getElementById('new-folder-btn').onclick = () => {
    newFileBox.classList.remove('open');
    newFolderBox.classList.toggle('open');
    if (newFolderBox.classList.contains('open')) newFolderInput.focus();
  };
  async function createNewFolder() {
    const p = newFolderInput.value.trim();
    if (!p) return;
    try {
      await api('/sandbox/mkdir', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: p }),
      });
      newFolderInput.value = '';
      newFolderBox.classList.remove('open');
      showToast(`Created folder ${p}`);
      await refreshFiles(true);
    } catch (err) {
      showToast(err.message);
    }
  }
  document.getElementById('new-folder-create-btn').onclick = createNewFolder;
  newFolderInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') createNewFolder(); });

  document.getElementById('scaffold-btn').onclick = async () => {
    const tpl = document.getElementById('scaffold-select').value || 'web';
    try {
      const res = await api('/sandbox/scaffold', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ template: tpl }),
      });
      showToast(`Created ${res.created.length} item(s) (${tpl})`);
      await refreshFiles(false);
    } catch (err) {
      showToast(err.message);
    }
  };
  document.getElementById('refresh-files-btn').onclick = () => refreshFiles(true);
  async function createNewFile() {
    const p = newFileInput.value.trim();
    if (!p) return;
    try {
      const starter = p.endsWith('.html')
        ? '<!doctype html>\n<html>\n<head><meta charset="utf-8"><title>Sandbox</title></head>\n<body>\n  <h1>Hello Sandbox</h1>\n</body>\n</html>\n'
        : '';
      await api('/sandbox/file', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: p, content: starter }),
      });
      newFileInput.value = '';
      newFileBox.classList.remove('open');
      await refreshFiles(true);
      await openFile(p);
    } catch (err) {
      showToast(err.message);
    }
  }
  document.getElementById('new-file-create-btn').onclick = createNewFile;
  newFileInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') createNewFile(); });

  function addChatBubble(role, text) {
    const div = document.createElement('div');
    div.className = `chat-msg ${role}`;
    div.textContent = text;
    chatEl.appendChild(div);
    chatEl.scrollTop = chatEl.scrollHeight;
    return div;
  }

  function addToolPill(parent, label) {
    const pill = document.createElement('span');
    pill.className = 'tool-pill';
    pill.textContent = label;
    parent.prepend(pill);
  }

  async function resolveApproval(approved) {
    if (!pendingReqId) return;
    const rid = pendingReqId;
    pendingReqId = null;
    approvalBar.classList.remove('open');
    try {
      await api(`/approve/${rid}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ approved }),
      });
    } catch (_) {}
  }
  document.getElementById('pg-approve-btn').onclick = () => resolveApproval(true);
  document.getElementById('pg-deny-btn').onclick = () => resolveApproval(false);

  async function sendPrompt() {
    if (isStreaming) {
      if (activeAbort) activeAbort.abort();
      if (pgSessionId) fetch(`/cancel?session_id=${encodeURIComponent(pgSessionId)}`, { method: 'POST', headers: { 'X-Client-ID': clientId } }).catch(() => {});
      return;
    }
    const text = promptEl.value.trim();
    if (!text) return;
    promptEl.value = '';
    addChatBubble('user', text);
    const botDiv = addChatBubble('bot', '');
    let rawText = '';

    isStreaming = true;
    sendBtn.textContent = 'Stop';
    statusEl.textContent = 'running...';
    activeAbort = new AbortController();

    try {
      if (!pgSessionId) {
        const s = await api('/sessions/new', { method: 'POST' });
        pgSessionId = s.id;
      }
      await api('/personalities/switch?personality_id=coding_agent', { method: 'POST' });
      const params = new URLSearchParams({ message: text, session_id: pgSessionId, client_id: clientId });
      const headers = Object.assign({ 'X-Client-ID': clientId }, getByokHeaders());
      const res = await fetch(`/chat?${params}`, { headers, signal: activeAbort.signal });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || 'Chat request failed');
      }
      const reader = res.body.getReader();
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
          const payload = line.slice(6).trim();
          if (payload === '[DONE]') continue;
          try {
            const d = JSON.parse(payload);
            if (d.token) {
              rawText += d.token;
              botDiv.textContent = rawText.replace(/```tool_call[\s\S]*?```/gi, '').replace(/\[\[TOOL_CALL:[\s\S]*?\]\]/g, '').trim();
              chatEl.scrollTop = chatEl.scrollHeight;
            } else if (d.type === 'model_status' && d.model) {
              statusEl.textContent = d.model;
            } else if (d.type === 'tool_status' && d.status === 'done') {
              addToolPill(botDiv, `${d.tool}`);
            } else if (d.type === 'approval') {
              pendingReqId = d.req_id;
              approvalText.textContent = `Run ${d.tool}: ${JSON.stringify(d.args || {}).slice(0, 70)}`;
              approvalBar.classList.add('open');
            } else if (d.type === 'approval_result') {
              approvalBar.classList.remove('open');
            }
          } catch (_) {}
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        botDiv.textContent = rawText || `Error: ${err.message}`;
      }
    } finally {
      isStreaming = false;
      activeAbort = null;
      sendBtn.textContent = 'Send';
      statusEl.textContent = sessionStorage.getItem('doremon_byok_key') ? 'personal key (tab only)' : 'isolated to this browser';
      approvalBar.classList.remove('open');
      const prevActive = activeFilePath;
      await refreshFiles(true);
      if (prevActive && !isDirty) {
        await openFile(prevActive);
      } else if (!prevActive) {
        await refreshFiles(false);
      }
    }
  }

  sendBtn.onclick = sendPrompt;
  promptEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  document.getElementById('pg-new-chat-btn').onclick = async () => {
    try {
      const s = await api('/sessions/new', { method: 'POST' });
      pgSessionId = s.id;
      chatEl.innerHTML = '';
      addChatBubble('bot', 'Started a new Coding Agent thread in this sandbox.');
    } catch (err) {
      showToast(err.message);
    }
  };

  (async function boot() {
    if (sessionStorage.getItem('doremon_byok_key')) {
      statusEl.textContent = 'personal key (tab only)';
    }
    try {
      await api('/personalities/switch?personality_id=coding_agent', { method: 'POST' });
    } catch (_) {}
    await refreshFiles(false);
    updatePreview();
  })();
})();
