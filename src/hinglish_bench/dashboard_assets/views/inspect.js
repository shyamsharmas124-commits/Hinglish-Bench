import { esc, fmtSec, get, post, queryString, tag, toast } from '../api.js';

let inspectorState = {
  filename: null,
  runId: null,
  dataset: null,
  queue: [],
  twinMode: false,
  openerEl: null,
};

function renderTelemetryPills(rec) {
  const pills = [
    ['Status', tag(rec.status)],
    ['Latency', fmtSec(rec.latency_seconds)],
    ['Model time', fmtSec(rec.model_seconds)],
    ['Retry wait', fmtSec(rec.retry_wait_seconds)],
    ['Pacing wait', fmtSec(rec.pacing_wait_seconds)],
    ['Paused', fmtSec(rec.paused_seconds)],
    ['Retries', String(rec.retry_count ?? 0)],
    ['Tokens', `${rec.input_tokens ?? 0} in / ${rec.output_tokens ?? 0} out`],
    ['Temp applied', rec.temperature_applied ? 'yes' : 'no'],
    ['Terminated', rec.terminated_reason || 'completed'],
  ];
  return `<div class="pill-bar">${pills.map(([k, v]) => `<span class="filter-pill">${esc(k)}: <strong>${v}</strong></span>`).join('')}</div>`;
}

function renderTimeline(messages) {
  if (!messages?.length) return '<div class="empty">No messages recorded.</div>';
  return `<div class="timeline">${messages.map((m, idx) => {
    const role = String(m.type || m.role || 'unknown').toLowerCase();
    const roleClass = role === 'human' ? 'human' : role === 'ai' ? 'ai' : role === 'tool' ? 'tool' : 'system';
    let parsedErr = null;
    let contentText = typeof m.content === 'string' ? m.content : JSON.stringify(m.content, null, 2);
    if (role === 'tool') {
      try {
        const obj = JSON.parse(m.content);
        if (obj && obj.ok === false && obj.error_type) {
          parsedErr = obj.error_type;
        }
        contentText = JSON.stringify(obj, null, 2);
      } catch {
        // leave plain text
      }
    }
    const callsHtml = Array.isArray(m.tool_calls) && m.tool_calls.length
      ? `<div class="pill-bar">${m.tool_calls.map((tc) => `<span class="tool-call-badge">${esc(tc.name)}(${esc(JSON.stringify(tc.args || {}))})</span>`).join('')}</div>`
      : '';
    const extraCls = parsedErr ? 'tool-error' : '';
    const labelSuffix = role === 'tool' && m.name ? ` · ${esc(m.name)}` : '';
    const errTag = parsedErr ? tag(parsedErr, 'error') : '';
    if (role === 'system') {
      return `<details class="msg-card system"><summary class="msg-role"><span>System prompt (#${idx + 1})</span><span>click to expand</span></summary><pre class="msg-content">${esc(contentText)}</pre></details>`;
    }
    return `<article class="msg-card ${roleClass} ${extraCls}">
      <div class="msg-role"><span>${esc(role)}${labelSuffix}</span><span>#${idx + 1} ${errTag}</span></div>
      ${callsHtml}
      ${contentText ? `<pre class="msg-content">${esc(contentText)}</pre>` : ''}
    </article>`;
  }).join('')}</div>`;
}

function renderStateDiffPane(data) {
  const diff = data.diff;
  const seed = data.state?.seed_state || {};
  const finalState = data.state?.final_state || {};
  const expected = data.task?.expected_final_state || {};
  const rec = (data.records || [])[0] || {};

  const outcomeHtml = diff
    ? `<div class="notice ${diff.passed ? 'success' : 'error'}">
        <strong>${diff.passed ? 'PASSED' : `FAILED · ${esc(diff.failure_cause || 'failed')}`}</strong>
        ${diff.failure_detail ? `<div class="mono">${esc(diff.failure_detail)}</div>` : ''}
        ${diff.mismatches?.length ? `<div>${diff.mismatches.map(esc).join('<br>')}</div>` : ''}
        ${diff.forbidden_actions_triggered?.length ? `<div>${diff.forbidden_actions_triggered.map(esc).join('<br>')}</div>` : ''}
        ${diff.reply_mention_failures?.length ? `<div>Reply heuristic: ${diff.reply_mention_failures.map(esc).join('<br>')}</div>` : ''}
      </div>`
    : '<div class="notice">No task oracle attached for live diff.</div>';

  const serviceTablesHtml = Object.keys({ ...seed, ...finalState }).map((svc) => {
    const sTables = seed[svc]?.tables || {};
    const fTables = finalState[svc]?.tables || {};
    const eTables = expected[svc]?.tables || {};
    const tableNames = Array.from(new Set([...Object.keys(sTables), ...Object.keys(fTables), ...Object.keys(eTables)])).sort();
    return tableNames.map((tbl) => {
      const sRows = Array.isArray(sTables[tbl]) ? sTables[tbl] : [];
      const fRows = Array.isArray(fTables[tbl]) ? fTables[tbl] : [];
      const eRows = Array.isArray(eTables[tbl]) ? eTables[tbl] : [];
      if (!sRows.length && !fRows.length && !eRows.length) return '';
      const changed = JSON.stringify(sRows) !== JSON.stringify(fRows);
      return `<details ${changed || eRows.length ? 'open' : ''}>
        <summary class="quiet-text" style="cursor:pointer;padding:4px 0">
          <strong>${esc(svc)}.${esc(tbl)}</strong> — seed: ${sRows.length}, actual: ${fRows.length}${eRows.length ? `, expected: ${eRows.length}` : ''}
          ${changed ? tag('changed', 'aborted') : ''}
        </summary>
        <div class="grid" style="gap:8px;margin-top:6px">
          ${sRows.length ? `<details class="diff-seed"><summary class="quiet-text" style="cursor:pointer">Seed baseline (${sRows.length})</summary><pre class="pre-box">${esc(JSON.stringify(sRows, null, 2))}</pre></details>` : ''}
          <div class="twin-inspector">
            <div><div class="quiet-text">Actual Final (${fRows.length})</div><pre class="pre-box ${changed && !diff?.passed ? 'diff-mismatch' : changed ? 'diff-added' : ''}">${esc(JSON.stringify(fRows, null, 2))}</pre></div>
            <div><div class="quiet-text">${eRows.length ? `Expected (${eRows.length})` : `Seed (${sRows.length})`}</div><pre class="pre-box">${esc(JSON.stringify(eRows.length ? eRows : sRows, null, 2))}</pre></div>
          </div>
        </div>
      </details>`;
    }).join('');
  }).join('');

  const triage = data.triage || {};
  const triageHtml = `<div class="panel" style="margin-top:12px">
    <h3 class="panel-title">Human error triage</h3>
    <p class="panel-subtitle">Audit or override the automated failure attribution locally.</p>
    <div class="form-grid" style="margin-top:10px">
      <div class="field"><label for="triage-cause">Human label</label>
        <select id="triage-cause">
          <option value="">(keep automated)</option>
          <option value="wrong_date" ${triage.human_cause === 'wrong_date' ? 'selected' : ''}>wrong_date</option>
          <option value="invented_args" ${triage.human_cause === 'invented_args' ? 'selected' : ''}>invented_args</option>
          <option value="wrong_state" ${triage.human_cause === 'wrong_state' ? 'selected' : ''}>wrong_state</option>
          <option value="must_not_do_violated" ${triage.human_cause === 'must_not_do_violated' ? 'selected' : ''}>must_not_do_violated</option>
          <option value="asked_instead_of_acting" ${triage.human_cause === 'asked_instead_of_acting' ? 'selected' : ''}>asked_instead_of_acting</option>
          <option value="reply_check_failed" ${triage.human_cause === 'reply_check_failed' ? 'selected' : ''}>reply_check_failed</option>
          <option value="task_bug" ${triage.human_cause === 'task_bug' ? 'selected' : ''}>task_bug</option>
          <option value="scorer_bug" ${triage.human_cause === 'scorer_bug' ? 'selected' : ''}>scorer_bug</option>
        </select>
      </div>
      <div class="field"><label for="triage-note">Audit note</label><input id="triage-note" value="${esc(triage.note || '')}" placeholder="Observed reasoning divergence..."></div>
    </div>
    <div class="form-actions"><button class="btn small primary" id="save-triage-button" type="button">Save triage note</button></div>
  </div>`;

  const fpText = rec.run_fingerprint ? rec.run_fingerprint.slice(0, 16) : 'none';
  return `<div class="grid">
    ${outcomeHtml}
    ${data.state_warning ? `<div class="notice warning">${esc(data.state_warning)}</div>` : ''}
    <div class="panel">
      <h3 class="panel-title">3-Way State Snapshot</h3>
      <p class="panel-subtitle">Fingerprint: <span class="mono">${esc(fpText)}</span> · Params: <span class="mono">${esc(JSON.stringify(rec.model_params || {}))}</span></p>
      <div class="divider"></div>
      ${serviceTablesHtml || '<div class="empty">No state tables captured.</div>'}
    </div>
    ${triageHtml}
  </div>`;
}

export async function openInspectorDrawer(filename, runId, dataset = null, queue = null) {
  const host = document.querySelector('#drawer-host');
  if (!host) return;
  if (Array.isArray(queue) && queue.length) {
    inspectorState.queue = queue;
  }
  inspectorState.openerEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  inspectorState.filename = filename;
  inspectorState.runId = runId;
  inspectorState.dataset = dataset;

  host.hidden = false;
  host.innerHTML = `<aside class="drawer-panel" role="dialog" aria-modal="true" aria-label="Trajectory inspector">
    <div class="drawer-head"><strong>Loading trajectory&#8230;</strong><button class="btn small" id="drawer-close">Close (Esc)</button></div>
    <div class="drawer-body"><div class="loading"><span class="spinner"></span>Loading messages and database state&#8230;</div></div>
  </aside>`;

  try {
    const data = await get('/api/trajectory?' + queryString({ name: filename, run_id: runId, dataset }));
    let twinData = null;
    if (inspectorState.twinMode && data.paired_twin_filename) {
      try {
        twinData = await get('/api/trajectory?' + queryString({ name: data.paired_twin_filename, run_id: runId, dataset }));
      } catch {
        twinData = null;
      }
    }
    const rec = (data.records || [])[0] || {};
    const idx = inspectorState.queue.findIndex((item) => item.filename === filename);
    const hasPrev = idx > 0;
    const hasNext = idx >= 0 && idx < inspectorState.queue.length - 1;
    const zipHref = '/api/export.trajectory.zip?' + queryString({ run_id: runId, name: filename });

    const bodyHtml = inspectorState.twinMode
      ? `<div class="twin-inspector">
          <div>
            <h3 class="panel-title">${esc(rec.lang)} (${esc(filename)})</h3>
            ${renderTelemetryPills(rec)}
            <div class="divider"></div>
            ${renderTimeline(rec.messages)}
          </div>
          <div>
            ${twinData
              ? `<h3 class="panel-title">${esc(twinData.records?.[0]?.lang || 'twin')} (${esc(twinData.filename)})</h3>
                ${renderTelemetryPills(twinData.records?.[0] || {})}
                <div class="divider"></div>
                ${renderTimeline(twinData.records?.[0]?.messages)}`
              : '<div class="empty">No opposite-language twin recorded in this run batch.</div>'}
          </div>
        </div>`
      : `<div class="split-inspector">
          <div>${renderTimeline(rec.messages)}</div>
          <div>${renderStateDiffPane(data)}</div>
        </div>`;

    host.innerHTML = `<aside class="drawer-panel" role="dialog" aria-modal="true" aria-label="Trajectory inspector">
      <div class="drawer-head">
        <div>
          <strong>${esc(rec.task_id || filename)}</strong> · <span class="mono">${esc(rec.model_id || '')}</span> · ${tag(rec.lang || '')} · run ${esc(rec.run_index ?? 0)}
          <div class="quiet-text">${esc(data.task ? (rec.lang === 'english' ? data.task.utterance_english : data.task.utterance_hinglish_roman) : filename)}</div>
        </div>
        <div class="button-row">
          ${data.paired_twin_filename ? `<button class="btn small ${inspectorState.twinMode ? 'primary' : ''}" id="drawer-twin">${inspectorState.twinMode ? 'Split state diff' : 'Compare twin'}</button>` : ''}
          ${inspectorState.queue.length > 1 ? `<button class="btn small" id="drawer-prev" ${hasPrev ? '' : 'disabled'}>&larr; Prev (k)</button><button class="btn small" id="drawer-next" ${hasNext ? '' : 'disabled'}>Next (j) &rarr;</button>` : ''}
          <a class="btn small" href="${esc(zipHref)}">Bundle .zip</a>
          <button class="btn small" id="drawer-close">Close (Esc)</button>
        </div>
      </div>
      <div class="drawer-body">
        ${twinData ? '' : renderTelemetryPills(rec)}
        ${bodyHtml}
      </div>
    </aside>`;

    host.querySelector('#drawer-close')?.addEventListener('click', closeInspectorDrawer);
    host.querySelector('#drawer-twin')?.addEventListener('click', () => {
      inspectorState.twinMode = !inspectorState.twinMode;
      openInspectorDrawer(filename, runId, dataset);
    });
    host.querySelector('#drawer-prev')?.addEventListener('click', () => stepInspector(-1));
    host.querySelector('#drawer-next')?.addEventListener('click', () => stepInspector(1));
    host.querySelector('#save-triage-button')?.addEventListener('click', async () => {
      try {
        await post('/api/trajectory/triage', {
          run_id: runId,
          filename,
          human_cause: host.querySelector('#triage-cause').value,
          note: host.querySelector('#triage-note').value,
        });
        toast('Saved trajectory triage note.');
      } catch (err) {
        toast(err.message);
      }
    });
  } catch (err) {
    host.innerHTML = `<aside class="drawer-panel"><div class="drawer-head"><strong>Inspector error</strong><button class="btn small" id="drawer-close">Close</button></div><div class="drawer-body"><div class="notice error">${esc(err.message)}</div></div></aside>`;
    host.querySelector('#drawer-close')?.addEventListener('click', closeInspectorDrawer);
  }
}

export function closeInspectorDrawer() {
  const host = document.querySelector('#drawer-host');
  if (host) {
    host.hidden = true;
    host.innerHTML = '';
  }
  inspectorState.filename = null;
  inspectorState.openerEl?.focus?.();
  inspectorState.openerEl = null;
}

export function stepInspector(delta) {
  if (!inspectorState.filename || !inspectorState.queue.length) return;
  const idx = inspectorState.queue.findIndex((item) => item.filename === inspectorState.filename);
  const next = inspectorState.queue[idx + delta];
  if (next) {
    openInspectorDrawer(next.filename, inspectorState.runId, inspectorState.dataset);
  }
}

export function isInspectorOpen() {
  const host = document.querySelector('#drawer-host');
  return Boolean(host && !host.hidden);
}
