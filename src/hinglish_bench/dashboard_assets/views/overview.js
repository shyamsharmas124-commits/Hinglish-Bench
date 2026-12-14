import { esc, fmtDiff, get, heading, panel, pct, queryString, tag } from '../api.js';
import { appState } from '../state.js';

export async function renderOverview(main, navigate) {
  const [datasets, runs, status, coverage] = await Promise.all([
    get('/api/datasets'),
    get('/api/runs'),
    get('/api/run'),
    get('/api/coverage?' + queryString({ dataset: appState.selectedDataset })).catch(() => null),
  ]);

  const active = ['running', 'paused', 'cancelling'].includes(status.status);
  const pendingReview = coverage?.pending_review ?? 0;

  const kpis = `<div class="metric-grid five">
    <div class="metric">
      <div class="metric-label">Latest Hinglish task pass</div>
      <div class="metric-value" id="ov-hi-rate">${runs.length ? '…' : 'n/a'}</div>
      <div class="metric-detail" id="ov-hi-detail">${esc(runs[0]?.model_id || 'No scored run')}</div>
    </div>
    <div class="metric">
      <div class="metric-label">Latest English task pass</div>
      <div class="metric-value" id="ov-en-rate">${runs.length ? '…' : 'n/a'}</div>
      <div class="metric-detail">${esc(runs[0]?.run_id || '-')}</div>
    </div>
    <div class="metric">
      <div class="metric-label">Paired Hinglish − English</div>
      <div class="metric-value" id="ov-gap">${runs.length ? '…' : 'n/a'}</div>
      <div class="metric-detail" id="ov-gap-detail">Loading latest summary…</div>
    </div>
    <div class="metric">
      <div class="metric-label">Recorded runs &amp; batches</div>
      <div class="metric-value">${runs.length}</div>
      <div class="metric-detail">${datasets.filter((d) => d.runnable).length} runnable dataset(s)</div>
    </div>
    <div class="metric">
      <div class="metric-label">Tasks pending review</div>
      <div class="metric-value">${pendingReview}</div>
      <div class="metric-detail">${esc(appState.selectedDataset)}</div>
    </div>
  </div>`;

  const runsRows = runs.slice(0, 12).map((r) => `<tr class="row-click">
    <td class="mono">${esc(r.run_id)}</td>
    <td class="mono">${esc(r.model_id || '-')}</td>
    <td>${esc(r.lang || '-')}</td>
    <td>${tag(r.status || 'unknown')}</td>
    <td>${r.trajectory_count ?? '-'}</td>
    <td><button class="btn small" data-open-run="${esc(r.run_id)}">Inspect</button></td>
  </tr>`).join('');

  const runsHtml = runs.length
    ? `<div class="table-scroll"><table class="data-table">
        <thead><tr><th>Run / Batch</th><th>Model(s)</th><th>Language(s)</th><th>Status</th><th>Files</th><th>Action</th></tr></thead>
        <tbody>${runsRows}</tbody>
      </table></div>`
    : '<div class="empty">No trajectories yet in runs/. Launch a run or run via CLI.</div>';

  const liveHtml = active
    ? `<div id="overview-live">
        <div class="live-head">
          <div><strong>${esc(status.model_id || 'Run')}</strong><div class="quiet-text">${esc(status.dataset || '')} · ${esc(status.lang || '')}</div></div>
          ${tag(status.status)}
        </div>
        <div class="divider"></div>
        <div class="progress"><span style="width:${status.total ? Math.min(100, (status.completed || 0) / status.total * 100) : 0}%"></span></div>
        <p class="quiet-text">${status.completed || 0} of ${status.total || 0} task runs completed · Known cost $${Number(status.known_cost_usd || 0).toFixed(4)}</p>
      </div>`
    : `<div id="overview-live" class="empty">No active run. All CLI runs under <span class="mono">runs/</span> are automatically indexed under <span class="mono">cli-root</span>.</div>`;

  main.innerHTML = heading(
    'WORKSPACE',
    'Overview',
    'Compare Roman Hinglish vs English agent behavior over deterministic mock UPI & Railway tools.',
    `<button class="btn" data-goto="tasks">Open tasks (${coverage?.task_count ?? 0})</button><button class="btn primary" data-goto="run">Launch benchmark</button>`
  )
    + kpis
    + `<div class="grid content-grid">
        ${panel('Recent benchmark runs & CLI batches', 'Includes dashboard directories, cli-root, and per-model CLI views.', runsHtml)}
        ${panel('Live execution state', active ? 'Streaming updates in real time.' : 'Idle.', liveHtml)}
      </div>`;

  main.querySelectorAll('[data-open-run]').forEach((btn) => btn.addEventListener('click', () => {
    appState.selectedRunId = btn.dataset.openRun;
    appState.selectedScoreDataset = '';
    navigate('results');
  }));

  // Hydrate latest statistical summary asynchronously so Overview renders instantaneously.
  if (runs.length) {
    get('/api/report?' + queryString({ run_id: runs[0].run_id })).then((rep) => {
      const m = rep?.models?.[0];
      const hiEl = main.querySelector('#ov-hi-rate');
      const enEl = main.querySelector('#ov-en-rate');
      const gapEl = main.querySelector('#ov-gap');
      const hiDet = main.querySelector('#ov-hi-detail');
      const gapDet = main.querySelector('#ov-gap-detail');
      if (!hiEl) return;
      hiEl.textContent = pct(m?.by_language?.hinglish?.task_pass_rate);
      enEl.textContent = pct(m?.by_language?.english?.task_pass_rate);
      gapEl.textContent = fmtDiff(m?.paired?.hinglish_minus_english);
      if (hiDet) hiDet.textContent = m?.model_id || 'No scored run';
      if (gapDet) gapDet.textContent = m ? `n=${m.paired.n_paired} paired` : 'Run both langs to pair';
    }).catch(() => {
      const gapDet = main.querySelector('#ov-gap-detail');
      if (gapDet) gapDet.textContent = 'Unavailable';
    });
  }
}
