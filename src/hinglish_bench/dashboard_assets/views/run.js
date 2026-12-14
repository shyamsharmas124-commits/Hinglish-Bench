import { esc, fmtSec, get, heading, panel, post, tag, toast } from '../api.js';
import { appState } from '../state.js';
import { openInspectorDrawer } from './inspect.js';

function baseFileName(outputPath) {
  return String(outputPath || '').split(/[\\/]/).pop() || '';
}

function buildLiveMatrix(status) {
  const cells = new Map();
  for (const ev of status.events || []) {
    if (!ev.task_id || !ev.lang || ev.run_index === undefined) continue;
    const key = `${ev.task_id}::${ev.lang}::${ev.run_index}`;
    const prev = cells.get(key) || {
      key,
      task_id: ev.task_id,
      lang: ev.lang,
      run_index: ev.run_index,
      state: 'running',
      filename: null,
      latency: null,
    };
    if (ev.event === 'run_started') {
      prev.state = 'running';
    } else if (ev.event === 'run_completed') {
      prev.state = ev.status || 'ok';
      prev.filename = baseFileName(ev.output_path);
      prev.latency = ev.latency_seconds;
    } else if (ev.event === 'run_skipped') {
      prev.state = 'ok';
    }
    cells.set(key, prev);
  }
  const list = Array.from(cells.values());
  if (!list.length) return '';
  return `<div class="live-matrix">${list.map((c) => {
    const cls = c.state === 'ok' ? 'ok' : c.state === 'running' ? 'running' : 'error';
    const meta = c.latency !== null ? fmtSec(c.latency) : c.state;
    return `<button type="button" class="matrix-cell ${cls}" data-matrix-file="${esc(c.filename || '')}" data-run-id="${esc(status.run_id || '')}" ${c.filename ? '' : 'disabled'}>
      <strong>${esc(c.task_id)}</strong>
      <span class="quiet-text">${esc(c.lang)} · r${esc(c.run_index)} · ${esc(meta)}</span>
    </button>`;
  }).join('')}</div>`;
}

function estimateEtaText(status) {
  const completed = status.completed || 0;
  const total = status.total || 0;
  if (!completed || completed >= total || !status.started_at) return '';
  const elapsedSec = (Date.now() - Date.parse(status.started_at)) / 1000;
  if (!Number.isFinite(elapsedSec) || elapsedSec <= 0) return '';
  const remaining = Math.max(0, Math.round((elapsedSec / completed) * (total - completed)));
  const mins = Math.floor(remaining / 60);
  const secs = remaining % 60;
  return ` · ETA ~${mins > 0 ? `${mins}m ` : ''}${secs}s`;
}

function liveControlsHtml(status) {
  const active = ['running', 'paused', 'cancelling'].includes(status.status);
  if (active) {
    return `<div class="button-row">
      ${status.status === 'running' ? '<button class="btn small" type="button" data-control="pause">Pause</button>' : ''}
      ${status.status === 'paused' ? '<button class="btn small primary" type="button" data-control="resume">Resume</button>' : ''}
      <button class="btn small danger" type="button" data-control="cancel" ${status.status === 'cancelling' ? 'disabled' : ''}>Cancel</button>
    </div>`;
  }
  if (status.run_id) {
    return `<button class="btn small primary" type="button" id="live-open-results" data-run-id="${esc(status.run_id)}">Inspect results &amp; report</button>`;
  }
  return '';
}

function formatEventText(e) {
  if (e.event === 'run_started') return `Started ${e.task_id} (${e.lang}, run ${Number(e.run_index) + 1})`;
  if (e.event === 'run_completed') return `Completed ${e.task_id} (${e.lang}, r${e.run_index}) — ${e.status} in ${fmtSec(e.latency_seconds)}`;
  if (e.event === 'run_skipped') return `Skipped existing ${e.task_id} (${e.lang}, r${e.run_index})`;
  if (e.event === 'model_attempt') return `Calling model (${e.task_id || ''}, step ${e.step})`;
  if (e.event === 'model_response') return `Model step ${e.step}: ${(e.tool_names || []).join(', ') || 'final reply'}`;
  if (e.event === 'tool_started') return `Tool call: ${e.tool_name}`;
  if (e.event === 'tool_completed') return `Tool finished: ${e.tool_name}`;
  if (e.event === 'model_retry') return `Retry (${e.reason}), waited ${fmtSec(e.wait_seconds)}`;
  if (e.event === 'pacing_wait') return `RPM pacing wait (${fmtSec(e.wait_seconds)})`;
  if (e.event === 'budget_exceeded') return `Budget cap reached ($${Number(e.known_cost_usd || 0).toFixed(4)})`;
  if (e.event === 'run_finished') return `Run finished: ${e.status}`;
  return e.message || e.event || '';
}

export function patchLivePanel(main, status, navigate) {
  const host = main.querySelector('#live-run');
  if (!host) return;
  const completed = status.completed || 0;
  const total = status.total || 0;
  const pctWidth = total ? Math.min(100, (completed / total) * 100) : 0;

  if (status.status === 'idle' && !status.run_id) {
    host.innerHTML = '<div class="empty">No benchmark run has started in this dashboard session.</div>';
    return;
  }

  let shell = host.querySelector('#live-shell');
  if (!shell) {
    host.innerHTML = `<div id="live-shell">
      <div class="live-head">
        <div><strong id="live-model-title"></strong><div class="quiet-text" id="live-sub"></div></div>
        <span id="live-status-badge"></span>
      </div>
      <div class="divider"></div>
      <div class="progress"><span id="live-bar" style="width:0%"></span></div>
      <p class="quiet-text" id="live-counts"></p>
      <div id="live-current" class="notice" style="display:none"></div>
      <div id="live-controls" style="margin:10px 0"></div>
      <div id="live-matrix-host"></div>
      <div class="divider"></div>
      <div class="event-list" id="live-events"></div>
    </div>`;
    shell = host.querySelector('#live-shell');
  }

  shell.querySelector('#live-model-title').textContent = status.model_id || 'Run';
  shell.querySelector('#live-sub').textContent = `${status.dataset || ''} · ${status.lang || ''} · ${status.run_id || ''}`;
  shell.querySelector('#live-status-badge').innerHTML = tag(status.status || 'idle');
  shell.querySelector('#live-bar').style.width = `${pctWidth}%`;
  const eta = ['running', 'paused'].includes(status.status) ? estimateEtaText(status) : '';
  shell.querySelector('#live-counts').textContent = `${completed} of ${total} task runs completed · Known cost $${Number(status.known_cost_usd || 0).toFixed(4)}${eta}`;

  const curEl = shell.querySelector('#live-current');
  if (status.current) {
    curEl.style.display = 'block';
    curEl.textContent = `Current: ${status.current.task_id || ''} (${status.current.lang || ''}) · ${status.current.event || ''}${status.current.tool_name ? ` · ${status.current.tool_name}` : ''}`;
  } else {
    curEl.style.display = 'none';
  }

  const controlsEl = shell.querySelector('#live-controls');
  controlsEl.innerHTML = liveControlsHtml(status);
  controlsEl.querySelector('#live-open-results')?.addEventListener('click', (e) => {
    appState.selectedRunId = e.currentTarget.dataset.runId;
    navigate('results');
  });

  const matrixHost = shell.querySelector('#live-matrix-host');
  matrixHost.innerHTML = buildLiveMatrix(status);
  matrixHost.querySelectorAll('[data-matrix-file]').forEach((btn) => btn.addEventListener('click', () => {
    const fname = btn.dataset.matrixFile;
    const rid = btn.dataset.runId;
    if (fname && rid) openInspectorDrawer(fname, rid, status.dataset || null);
  }));

  const evList = shell.querySelector('#live-events');
  const prevScroll = evList.scrollTop;
  const rows = (status.events || []).slice(-35).reverse().map((e) => `<div class="event-row">
    <span class="event-time">${esc((e.time || '').slice(11, 19))}</span>
    <span>${esc(formatEventText(e))}</span>
  </div>`).join('');
  evList.innerHTML = rows || '<div class="quiet-text">Waiting for first event…</div>';
  evList.scrollTop = prevScroll;
}

export async function renderRun(main, navigate) {
  const [datasets, cfg, catalog, status] = await Promise.all([
    get('/api/datasets'),
    appState.configCache || get('/api/config'),
    appState.catalogCache || get('/api/catalog'),
    get('/api/run'),
  ]);
  appState.configCache = cfg;
  appState.catalogCache = catalog;

  const runnable = datasets.filter((d) => d.runnable);
  const blocked = datasets.filter((d) => !d.runnable);
  const defaultModel = catalog.models?.[0]?.model_id || 'nvidia:nvidia/nemotron-3.5-bolt-e4b';

  function lookupDefaultExtra(modelId) {
    const entry = (catalog.models || []).find((m) => m.model_id === modelId);
    if (entry && entry.default_extra_params && Object.keys(entry.default_extra_params).length) {
      return entry.default_extra_params;
    }
    const bare = modelId.startsWith('nvidia:') ? modelId.slice(7) : modelId.split('/').pop();
    return cfg.model_extra_params?.[modelId] || cfg.model_extra_params?.[bare] || {};
  }

  const initialExtra = lookupDefaultExtra(defaultModel);
  const formHtml = `<form id="run-form">
    ${blocked.length ? `<div class="notice warning" style="margin-bottom:13px">${blocked.length} dataset(s) excluded from launch (templates or validation errors). See Datasets.</div>` : ''}
    <div class="form-grid">
      <div class="field full">
        <label for="dataset-select">Dataset</label>
        <select id="dataset-select" name="dataset">${runnable.map((d) => `<option value="${esc(d.path)}" ${d.path === appState.selectedDataset ? 'selected' : ''}>${esc(d.path)} (${d.task_count} tasks)</option>`).join('')}</select>
      </div>
      <div class="field full">
        <label for="task-ids-input">Optional task ID subset (Prompt A/B Lab)</label>
        <input id="task-ids-input" name="task_ids" placeholder="Leave blank for all tasks, e.g. hb-cond-001, hb-temp-001">
      </div>
      <div class="field full">
        <label for="model-input">Model ID</label>
        <input id="model-input" name="model_id" list="model-options" value="${esc(defaultModel)}" required>
        <datalist id="model-options">${(catalog.models || []).map((m) => `<option value="${esc(m.model_id)}"></option>`).join('')}</datalist>
        <small>Type any provider route (<span class="mono">nvidia:...</span>, <span class="mono">openrouter/...</span>, <span class="mono">openai:...</span>, etc.).</small>
      </div>
      <div class="field">
        <label for="lang-select">Language mode</label>
        <select id="lang-select" name="lang">
          <option value="both" selected>Both (paired Hinglish + English)</option>
          <option value="hinglish">Hinglish only</option>
          <option value="english">English only</option>
        </select>
      </div>
      <div class="field">
        <label for="runs-input">Runs per task</label>
        <input id="runs-input" name="runs" type="number" min="1" max="1000" value="3">
      </div>
      <div class="field">
        <label for="budget-input">Soft budget cap (USD)</label>
        <input id="budget-input" name="budget_cap_usd" type="number" min="0" step="0.01" value="${esc(cfg.budget_cap_usd)}">
        <small>Checked after each finished trajectory; stops starting new runs above cap.</small>
      </div>
      <div class="field">
        <label for="rpm-input">Max requests / minute</label>
        <input id="rpm-input" name="max_requests_per_minute" type="number" min="0" step="0.5" value="${esc(cfg.max_requests_per_minute)}">
      </div>
      <div class="field">
        <label for="steps-input">Max steps</label>
        <input id="steps-input" name="max_steps" type="number" min="1" max="100" value="${esc(cfg.max_steps)}">
      </div>
      <div class="field">
        <label for="timeout-input">Timeout (seconds)</label>
        <input id="timeout-input" name="request_timeout_seconds" type="number" min="1" step="1" value="${esc(cfg.request_timeout_seconds)}">
      </div>
      <div class="field">
        <label for="retries-input">Transient retries</label>
        <input id="retries-input" name="max_retries" type="number" min="0" max="20" value="${esc(cfg.max_retries)}">
      </div>
      <div class="field">
        <label for="retry-base-input">Retry base wait (s)</label>
        <input id="retry-base-input" name="retry_base_wait_seconds" type="number" min="0" step="0.1" value="${esc(cfg.retry_base_wait_seconds)}">
      </div>
      <div class="field">
        <label for="rl-retries-input">429 retries</label>
        <input id="rl-retries-input" name="rate_limit_max_retries" type="number" min="0" max="50" value="${esc(cfg.rate_limit_max_retries)}">
      </div>
      <div class="field">
        <label for="rl-base-input">429 base wait (s)</label>
        <input id="rl-base-input" name="rate_limit_base_wait_seconds" type="number" min="0" step="0.5" value="${esc(cfg.rate_limit_base_wait_seconds)}">
      </div>
      <div class="field">
        <label for="rl-max-input">429 max wait (s)</label>
        <input id="rl-max-input" name="rate_limit_max_wait_seconds" type="number" min="0" step="1" value="${esc(cfg.rate_limit_max_wait_seconds)}">
      </div>
      <div class="field">
        <label for="cb-input">Circuit breaker threshold</label>
        <input id="cb-input" name="circuit_breaker_threshold" type="number" min="1" max="100" value="${esc(cfg.circuit_breaker_threshold)}">
      </div>
      <div class="field full">
        <label for="model-extra">
          <span>Model extra_body JSON</span>
          <span class="quiet-text" id="extra-default-hint">${Object.keys(initialExtra).length ? 'Config defaults loaded' : 'No model-specific defaults'}</span>
        </label>
        <textarea id="model-extra" name="model_extra_params_json">${esc(JSON.stringify(initialExtra, null, 2))}</textarea>
        <label class="check-row"><input type="checkbox" id="override-extra" name="override_model_extra_params"> Replace (instead of merging with) configured defaults for this model</label>
      </div>
    </div>
    <div class="form-actions">
      <button class="btn primary" type="submit" ${runnable.length ? '' : 'disabled'}>Start benchmark run</button>
    </div>
  </form>`;

  main.innerHTML = heading(
    'EXPERIMENT',
    'Run benchmark',
    'Execute benchmark tasks against frozen services with temperature 0, config parity, and live SSE progress.'
  )
    + `<div class="grid content-grid">
        ${panel('Launch configuration', 'Settings match CLI behavior and are captured verbatim in the run manifest.', formHtml)}
        ${panel('Live execution monitor', 'Streaming updates via SSE with cooperative pause, resume, and cancel.', '<div id="live-run"></div>')}
      </div>`;

  patchLivePanel(main, status, navigate);

  const modelInput = main.querySelector('#model-input');
  const extraArea = main.querySelector('#model-extra');
  const hint = main.querySelector('#extra-default-hint');
  modelInput.addEventListener('input', () => {
    const defaults = lookupDefaultExtra(modelInput.value.trim());
    extraArea.value = JSON.stringify(defaults, null, 2);
    hint.textContent = Object.keys(defaults).length ? 'Config defaults loaded' : 'No model-specific defaults';
  });

  main.querySelector('#run-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const payload = {};
    const numKeys = [
      'runs', 'max_steps', 'max_retries', 'rate_limit_max_retries', 'circuit_breaker_threshold',
      'budget_cap_usd', 'retry_base_wait_seconds', 'rate_limit_base_wait_seconds',
      'rate_limit_max_wait_seconds', 'request_timeout_seconds', 'max_requests_per_minute',
    ];
    for (const [k, v] of formData.entries()) {
      if (numKeys.includes(k)) {
        if (String(v).trim() !== '') payload[k] = Number(v);
      } else {
        payload[k] = v;
      }
    }
    payload.override_model_extra_params = Boolean(main.querySelector('#override-extra').checked);
    try {
      const started = await post('/api/run', payload);
      patchLivePanel(main, started, navigate);
      toast(`Started run ${started.run_id}`);
    } catch (err) {
      toast(err.message);
    }
  });
}
