import { esc, get, post, toast } from './api.js';
import { appState, readStateFromHash, syncHashFromState, VIEW_TITLES } from './state.js';
import { renderDatasets } from './views/datasets.js';
import { closeInspectorDrawer, isInspectorOpen, stepInspector } from './views/inspect.js';
import { renderOverview } from './views/overview.js';
import { renderResults } from './views/results.js';
import { patchLivePanel, renderRun } from './views/run.js';
import { renderSettings } from './views/settings.js';
import { renderTasks } from './views/tasks.js';

const main = document.querySelector('#main');
const pageName = document.querySelector('#page-name');
const statusPill = document.querySelector('#global-run-status');
const sidebar = document.querySelector('#sidebar');
const backdrop = document.querySelector('#sidebar-backdrop');
const mobileToggle = document.querySelector('#mobile-nav-toggle');

function setMobileNav(open) {
  sidebar?.classList.toggle('open', open);
  if (backdrop) backdrop.hidden = !open;
  mobileToggle?.setAttribute('aria-expanded', open ? 'true' : 'false');
}

function updateGlobalStatus(snapshot) {
  if (!snapshot) return;
  const active = ['running', 'paused', 'cancelling'].includes(snapshot.status);
  if (statusPill) {
    statusPill.textContent = active
      ? `${snapshot.status} · ${snapshot.completed || 0}/${snapshot.total || 0}`
      : snapshot.status === 'idle'
        ? 'No active run'
        : snapshot.status;
    statusPill.className = `status-pill ${snapshot.status || 'idle'}`;
  }

  // Always keep Live Run panel in sync, including terminal completion transitions!
  if (appState.view === 'run') {
    patchLivePanel(main, snapshot, navigate);
  }
  const ovLive = main.querySelector('#overview-live');
  if (ovLive && active) {
    const pctDone = snapshot.total ? Math.min(100, (snapshot.completed || 0) / snapshot.total * 100) : 0;
    const bar = ovLive.querySelector('.progress > span');
    if (bar) bar.style.width = `${pctDone}%`;
  }
  appState.lastRunStatus = snapshot.status;
}

async function renderCurrentView() {
  document.querySelectorAll('.nav-item').forEach((item) => {
    item.classList.toggle('active', item.dataset.view === appState.view);
  });
  if (pageName) pageName.textContent = VIEW_TITLES[appState.view] || 'Overview';
  syncHashFromState();

  try {
    if (appState.view === 'overview') await renderOverview(main, navigate);
    else if (appState.view === 'run') await renderRun(main, navigate);
    else if (appState.view === 'results') await renderResults(main);
    else if (appState.view === 'tasks') await renderTasks(main);
    else if (appState.view === 'datasets') await renderDatasets(main);
    else if (appState.view === 'settings') await renderSettings(main);
  } catch (err) {
    main.innerHTML = `<div class="notice error">${esc(err.message)}</div>`;
  }
}

export function navigate(nextView) {
  appState.view = VIEW_TITLES[nextView] ? nextView : 'overview';
  setMobileNav(false);
  renderCurrentView();
}

function connectRunStream() {
  if (typeof EventSource === 'undefined') {
    setInterval(async () => {
      try {
        const snap = await fetch('/api/run').then((r) => r.json());
        updateGlobalStatus(snap);
      } catch {
        // ignore transient poll error
      }
    }, 1800);
    return;
  }
  const source = new EventSource('/api/run/stream');
  source.onmessage = (msg) => {
    try {
      const snap = JSON.parse(msg.data);
      updateGlobalStatus(snap);
    } catch {
      // ignore parse hiccup
    }
  };
  source.onerror = () => {
    source.close();
    setTimeout(connectRunStream, 3000);
  };
}

document.querySelectorAll('.nav-item').forEach((btn) => {
  btn.addEventListener('click', () => navigate(btn.dataset.view));
});
document.querySelector('#refresh-button')?.addEventListener('click', () => renderCurrentView());
mobileToggle?.addEventListener('click', () => setMobileNav(!sidebar?.classList.contains('open')));
backdrop?.addEventListener('click', () => setMobileNav(false));

main?.addEventListener('click', async (e) => {
  const gotoBtn = e.target.closest('[data-goto]');
  if (gotoBtn) {
    navigate(gotoBtn.dataset.goto);
    return;
  }
  const ctrlBtn = e.target.closest('[data-control]');
  if (ctrlBtn) {
    try {
      const snap = await post('/api/run/control', { action: ctrlBtn.dataset.control });
      updateGlobalStatus(snap);
      toast(`${ctrlBtn.dataset.control} requested`);
    } catch (err) {
      toast(err.message);
    }
  }
});

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    openCommandPalette();
    return;
  }
  const activeTag = document.activeElement?.tagName;
  if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(activeTag) && !isInspectorOpen()) {
    e.preventDefault();
    openCommandPalette();
    return;
  }
  if (e.key === 'Escape') {
    const cmd = document.querySelector('#cmd-palette');
    if (cmd && !cmd.hidden) {
      cmd.hidden = true;
      cmd.innerHTML = '';
      return;
    }
    if (isInspectorOpen()) closeInspectorDrawer();
    setMobileNav(false);
    return;
  }
  if (isInspectorOpen() && !['INPUT', 'TEXTAREA', 'SELECT'].includes(activeTag)) {
    if (e.key === 'j') stepInspector(1);
    else if (e.key === 'k') stepInspector(-1);
  }
});

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem('hb-theme', theme);
}

const savedTheme = localStorage.getItem('hb-theme');
if (savedTheme === 'dark' || savedTheme === 'light') {
  applyTheme(savedTheme);
}

document.querySelector('#theme-toggle')?.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  applyTheme(next);
});

async function openCommandPalette() {
  const host = document.querySelector('#cmd-palette');
  if (!host) return;
  host.hidden = false;
  host.innerHTML = `<div class="cmd-modal" role="dialog" aria-label="Quick command palette">
    <input class="cmd-input" id="cmd-search" placeholder="Jump to view, run_id, or task_id… (Esc to close)" autofocus>
    <div class="cmd-list" id="cmd-results"></div>
  </div>`;

  const items = Object.entries(VIEW_TITLES).map(([view, label]) => ({
    label: `View: ${label}`,
    meta: `#${view}`,
    action: () => navigate(view),
  }));

  try {
    const [runs, cov] = await Promise.all([
      get('/api/runs').catch(() => []),
      get('/api/coverage?dataset=' + encodeURIComponent(appState.selectedDataset)).catch(() => null),
    ]);
    for (const r of runs.slice(0, 20)) {
      items.push({
        label: `Run: ${r.run_id}`,
        meta: r.model_id || '',
        action: () => {
          appState.selectedRunId = r.run_id;
          navigate('results');
        },
      });
    }
    for (const t of (cov?.tasks || []).slice(0, 50)) {
      items.push({
        label: `Task: ${t.id}`,
        meta: t.category || '',
        action: () => {
          appState.selectedTaskId = t.id;
          navigate('tasks');
        },
      });
    }
  } catch {
    // keep static items
  }

  const input = host.querySelector('#cmd-search');
  const listEl = host.querySelector('#cmd-results');

  function renderList(q) {
    const needle = String(q || '').trim().toLowerCase();
    const matched = items.filter((it) => !needle || it.label.toLowerCase().includes(needle) || it.meta.toLowerCase().includes(needle)).slice(0, 18);
    listEl.innerHTML = matched.map((it, idx) => `<button type="button" class="cmd-item" data-cmd-idx="${idx}">
      <span>${esc(it.label)}</span><span class="quiet-text mono">${esc(it.meta)}</span>
    </button>`).join('') || '<div class="quiet-text" style="padding:12px">No matches.</div>';
    listEl.querySelectorAll('[data-cmd-idx]').forEach((btn, i) => {
      btn.addEventListener('click', () => {
        host.hidden = true;
        host.innerHTML = '';
        matched[i].action();
      });
    });
  }

  input.addEventListener('input', () => renderList(input.value));
  host.addEventListener('click', (ev) => {
    if (ev.target === host) {
      host.hidden = true;
      host.innerHTML = '';
    }
  });
  renderList('');
  input.focus();
}

document.querySelector('#cmd-palette-btn')?.addEventListener('click', openCommandPalette);

window.addEventListener('hashchange', () => {
  readStateFromHash();
  renderCurrentView();
});

readStateFromHash();
renderCurrentView();
connectRunStream();
