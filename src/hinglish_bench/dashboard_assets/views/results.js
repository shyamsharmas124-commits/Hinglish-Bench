import { esc, fmtDiff, fmtSec, get, heading, panel, pct, queryString, tag, toast } from '../api.js';
import { appState, syncHashFromState } from '../state.js';
import { openInspectorDrawer } from './inspect.js';

function statusBadge(row) {
  if (row.status === 'error') return tag('ERROR', 'error');
  if (row.status === 'aborted') return tag('ABORTED', 'aborted');
  if (row.passed) return tag('PASS', 'pass');
  if (row.reply_mentions_only_failure) return tag('FAIL_REPLY_MENTIONS', 'fail_reply_mentions');
  return tag('FAIL', 'fail');
}

function formatCi(val, low, high) {
  if (typeof val !== 'number') return 'n/a';
  const ci = typeof low === 'number' && typeof high === 'number'
    ? ` (${(low * 100).toFixed(1)}–${(high * 100).toFixed(1)}%)`
    : '';
  return `${pct(val)}${ci}`;
}

function renderCategoryChart(categories) {
  if (!categories?.length) return '';
  const rowH = 34;
  const padTop = 26;
  const width = 640;
  const labelW = 165;
  const plotW = width - labelW - 55;
  const height = padTop + categories.length * rowH + 18;

  const gridTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => {
    const x = labelW + t * plotW;
    return `<line x1="${x}" y1="16" x2="${x}" y2="${height - 14}" stroke="#eceee8" stroke-dasharray="2 3"/>
      <text x="${x}" y="12" text-anchor="middle" font-size="9" fill="#889086">${Math.round(t * 100)}%</text>`;
  }).join('');

  const rowsSvg = categories.map((c, idx) => {
    const y = padTop + idx * rowH + 10;
    const hi = c.hinglish_task_pass_rate;
    const en = c.english_task_pass_rate;
    const xHi = typeof hi === 'number' ? labelW + hi * plotW : null;
    const xEn = typeof en === 'number' ? labelW + en * plotW : null;
    const line = xHi !== null && xEn !== null
      ? `<line x1="${xHi}" y1="${y}" x2="${xEn}" y2="${y}" stroke="${hi < en ? '#c5726b' : '#65a27d'}" stroke-width="2.5"/>`
      : '';
    return `<g>
      <text x="6" y="${y + 4}" font-size="11" fill="#3a4339">${esc(c.category)}</text>
      ${line}
      ${xEn !== null ? `<circle cx="${xEn}" cy="${y}" r="5" fill="#295a7a"><title>English: ${pct(en)}</title></circle>` : ''}
      ${xHi !== null ? `<circle cx="${xHi}" cy="${y}" r="5" fill="#286e4d"><title>Hinglish: ${pct(hi)}</title></circle>` : ''}
      <text x="${width - 4}" y="${y + 4}" text-anchor="end" font-size="10" fill="#5e675d">${esc(fmtDiff(c.hinglish_minus_english))}</text>
    </g>`;
  }).join('');

  return `<div class="chart-box">
    <div class="pill-bar" style="margin-bottom:8px">
      <span class="filter-pill"><span style="width:9px;height:9px;border-radius:50%;background:#286e4d;display:inline-block"></span> Hinglish</span>
      <span class="filter-pill"><span style="width:9px;height:9px;border-radius:50%;background:#295a7a;display:inline-block"></span> English</span>
    </div>
    <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Category Hinglish vs English pass rate gap">
      ${gridTicks}${rowsSvg}
    </svg>
  </div>`;
}

function renderReportView(report) {
  if (!report.models?.length) {
    return '<div class="empty">No scored trajectories found in this batch.</div>';
  }
  const metaHtml = `<div class="notice info" style="margin-bottom:14px">
    <strong>Metadata:</strong> dataset <span class="mono">${esc(report.task_file)}</span>
    (sha <span class="mono">${esc((report.task_file_hash || '').slice(0, 12))}</span>) ·
    commit <span class="mono">${esc((report.git_commit || '').slice(0, 10))}</span> ·
    scipy ${esc(report.scipy_version)} / numpy ${esc(report.numpy_version)} ·
    coverage ${report.task_count} tasks (${report.independently_reviewed_task_count} reviewed, ${report.unreviewed_task_count} pending)
  </div>`;

  const blocks = report.models.map((m) => {
    const hi = m.by_language?.hinglish;
    const en = m.by_language?.english;
    const p = m.paired;

    const effText = [
      m.avg_steps_per_ok_run !== null && m.avg_steps_per_ok_run !== undefined ? `${m.avg_steps_per_ok_run} steps/run` : null,
      m.avg_tokens_per_ok_run !== null && m.avg_tokens_per_ok_run !== undefined ? `${Math.round(m.avg_tokens_per_ok_run)} tok/run` : null,
      m.cost_per_100_passes_usd !== null && m.cost_per_100_passes_usd !== undefined ? `$${m.cost_per_100_passes_usd.toFixed(2)} / 100 passes` : null,
    ].filter(Boolean).join(' · ');

    const kpiHtml = `<div class="metric-grid">
      <div class="metric">
        <div class="metric-label">Hinglish task pass (majority vote)</div>
        <div class="metric-value">${esc(pct(hi?.task_pass_rate))}</div>
        <div class="metric-detail">${hi ? `${hi.n_passed}/${hi.n_tasks} tasks · per-run ${formatCi(hi.per_run_pass_rate, hi.per_run_ci_low, hi.per_run_ci_high)}` : 'No Hinglish runs'}</div>
      </div>
      <div class="metric">
        <div class="metric-label">English task pass (majority vote)</div>
        <div class="metric-value">${esc(pct(en?.task_pass_rate))}</div>
        <div class="metric-detail">${en ? `${en.n_passed}/${en.n_tasks} tasks · per-run ${formatCi(en.per_run_pass_rate, en.per_run_ci_low, en.per_run_ci_high)}` : 'No English runs'}</div>
      </div>
      <div class="metric">
        <div class="metric-label">Paired Hinglish − English</div>
        <div class="metric-value">${esc(fmtDiff(p?.hinglish_minus_english))}</div>
        <div class="metric-detail">${p ? `CI (${fmtDiff(p.diff_ci_low)} .. ${fmtDiff(p.diff_ci_high)}) · McNemar p=${p.mcnemar_p_value !== null ? p.mcnemar_p_value.toFixed(4) : 'n/a'}` : '-'}</div>
      </div>
      <div class="metric">
        <div class="metric-label">Runs, cost &amp; efficiency</div>
        <div class="metric-value">${m.ok_count} ok</div>
        <div class="metric-detail">err=${m.error_count}, ab=${m.aborted_count} · ${esc(m.cost_display)}${effText ? ` · ${esc(effText)}` : ''}</div>
      </div>
    </div>`;

    const passPowRows = ['hinglish', 'english']
      .filter((l) => m.by_language?.[l])
      .map((l) => {
        const s = m.by_language[l];
        const pk = [1, 2, 3].map((k) => {
          const entry = s.pass_pow_k?.[String(k)] || s.pass_pow_k?.[k];
          return `<td>${entry && entry.value !== null ? `${entry.value.toFixed(3)} (n=${entry.n_tasks})` : `n/a (n=${entry?.n_tasks ?? 0})`}</td>`;
        }).join('');
        return `<tr>
          <td>${tag(l)}</td>
          <td>${esc(formatCi(s.task_pass_rate, s.ci_low, s.ci_high))}</td>
          <td>${esc(formatCi(s.per_run_pass_rate, s.per_run_ci_low, s.per_run_ci_high))}</td>
          ${pk}
        </tr>`;
      }).join('');

    const passPowHtml = `<div class="table-scroll"><table class="data-table">
      <thead><tr><th>Language</th><th>Task Pass Rate (Majority Vote, 95% CI)</th><th>Per-Run Pass Rate (Cluster CI)</th><th>pass^1</th><th>pass^2</th><th>pass^3</th></tr></thead>
      <tbody>${passPowRows}</tbody>
    </table></div>`;

    const q = appState.mcnemarQuadrant;
    const mcnemarHtml = p ? `<div>
      ${p.underpowered && p.warning ? `<div class="notice warning" style="margin-bottom:10px">${esc(p.warning)}</div>` : ''}
      <div class="mcnemar-grid">
        <button type="button" class="mcnemar-cell ${q === 'both' ? 'active' : ''}" data-quadrant="both"><span>Both pass</span><strong>${p.both_pass}</strong></button>
        <button type="button" class="mcnemar-cell ${q === 'en_only' ? 'active' : ''}" data-quadrant="en_only"><span>English only (HI failed)</span><strong>${p.english_only}</strong></button>
        <button type="button" class="mcnemar-cell ${q === 'hi_only' ? 'active' : ''}" data-quadrant="hi_only"><span>Hinglish only (EN failed)</span><strong>${p.hinglish_only}</strong></button>
        <button type="button" class="mcnemar-cell ${q === 'neither' ? 'active' : ''}" data-quadrant="neither"><span>Neither passes</span><strong>${p.neither}</strong></button>
      </div>
      <div class="divider"></div>
      <div class="quiet-text">
        Paired tasks: <strong>${p.n_paired}</strong> · Exact McNemar p-value: <strong>${p.mcnemar_p_value !== null ? p.mcnemar_p_value.toFixed(4) : 'n/a'}</strong> ·
        Paired per-run diff: <strong>${esc(fmtDiff(p.per_run_hinglish_minus_english))}</strong>
        (95% CI ${esc(fmtDiff(p.per_run_diff_ci_low))} .. ${esc(fmtDiff(p.per_run_diff_ci_high))})
        ${q ? ' · <button type="button" class="btn small quiet" data-quadrant="">Clear quadrant filter</button>' : ''}
      </div>
    </div>` : '<div class="empty">Paired stats require runs in both Hinglish and English.</div>';

    const causesSet = new Set([
      ...Object.keys(m.failure_causes?.hinglish || {}),
      ...Object.keys(m.failure_causes?.english || {}),
    ]);
    const causeRows = Array.from(causesSet).map((cause) => {
      const hiC = m.failure_causes?.hinglish?.[cause] ?? 0;
      const enC = m.failure_causes?.english?.[cause] ?? 0;
      return `<tr>
        <td><button class="filter-pill" data-cause-jump="${esc(cause)}">${esc(cause)}</button></td>
        <td>${hiC}</td>
        <td>${enC}</td>
        <td><strong>${hiC + enC}</strong></td>
      </tr>`;
    }).join('');
    const causesHtml = causeRows
      ? `<div class="table-scroll"><table class="data-table"><thead><tr><th>Failure Cause (click to filter runs)</th><th>Hinglish</th><th>English</th><th>Total</th></tr></thead><tbody>${causeRows}</tbody></table></div>`
      : '<div class="notice success">Zero failures recorded for this model.</div>';

    const catRows = (m.by_category || []).map((c) => `<tr>
      <td>${esc(c.category)}</td>
      <td>${pct(c.hinglish_task_pass_rate)} (${c.hinglish_passed}/${c.hinglish_n})</td>
      <td>${pct(c.english_task_pass_rate)} (${c.english_passed}/${c.english_n})</td>
      <td>${c.paired_n}</td>
      <td>${esc(fmtDiff(c.hinglish_minus_english))}</td>
    </tr>`).join('');
    const catHtml = `${renderCategoryChart(m.by_category)}
      <div class="table-scroll"><table class="data-table">
        <thead><tr><th>Category</th><th>Hinglish</th><th>English</th><th>Paired n</th><th>Gap (HI − EN)</th></tr></thead>
        <tbody>${catRows}</tbody>
      </table></div>`;

    const filteredByTask = (m.by_task || []).filter((t) => {
      if (!q) return true;
      const hiM = t.hinglish.majority_passed;
      const enM = t.english.majority_passed;
      if (hiM === null || enM === null) return false;
      if (q === 'both') return hiM && enM;
      if (q === 'en_only') return !hiM && enM;
      if (q === 'hi_only') return hiM && !enM;
      if (q === 'neither') return !hiM && !enM;
      return true;
    });

    const taskRows = filteredByTask.map((t) => {
      const hiCell = t.hinglish.ok_runs ? `${t.hinglish.ok_passes}/${t.hinglish.ok_runs}` : '-';
      const enCell = t.english.ok_runs ? `${t.english.ok_passes}/${t.english.ok_runs}` : '-';
      const hiMaj = t.hinglish.majority_passed;
      const enMaj = t.english.majority_passed;
      const asym = hiMaj === false && enMaj === true ? tag('HI-only fail', 'fail_reply_mentions')
        : t.flipping ? tag('flipping', 'aborted') : '';
      return `<tr class="row-click">
        <td><button type="button" class="btn small quiet mono" data-task-jump="${esc(t.task_id)}">${esc(t.task_id)}</button></td>
        <td>${esc(t.category)}</td>
        <td>${esc(hiCell)} ${hiMaj !== null ? tag(hiMaj ? 'PASS' : 'FAIL', hiMaj ? 'pass' : 'fail') : ''}</td>
        <td>${esc(enCell)} ${enMaj !== null ? tag(enMaj ? 'PASS' : 'FAIL', enMaj ? 'pass' : 'fail') : ''}</td>
        <td>${asym}</td>
      </tr>`;
    }).join('');
    const taskBreakdownHtml = `<div class="table-scroll"><table class="data-table">
      <thead><tr><th>Task ID (click to view runs)</th><th>Category</th><th>Hinglish (passes/ok)</th><th>English (passes/ok)</th><th>Signal</th></tr></thead>
      <tbody>${taskRows || '<tr><td colspan="5">No tasks match the active McNemar quadrant filter.</td></tr>'}</tbody>
    </table></div>`;

    return panel(`Model: ${m.model_id}`, report.collapse_rule || '', kpiHtml + passPowHtml)
      + `<div class="grid equal-grid">
          ${panel('Paired McNemar breakdown', 'Click any quadrant to filter the task table below.', mcnemarHtml)}
          ${panel('Failure causes by language', 'Click any cause pill to jump to matching trajectories.', causesHtml)}
        </div>`
      + panel('Category breakdown & language gap', 'Dumbbell chart shows Hinglish (green) vs English (blue).', catHtml)
      + panel('Per-task consistency & flips', 'Surfaces inconsistent runs and Hinglish-specific regressions.', taskBreakdownHtml);
  }).join('');

  return metaHtml + blocks;
}

export async function renderResults(main) {
  const [runs, datasets] = await Promise.all([get('/api/runs'), get('/api/datasets')]);
  if (!runs.length) {
    main.innerHTML = heading('RESULTS', 'Results & report', 'Inspect scored runs, statistical reports, and multi-model comparisons.')
      + panel('No recorded runs', '', '<div class="empty">No trajectories found under <span class="mono">runs/</span>.</div>');
    return;
  }

  if (!appState.selectedRunId || !runs.some((r) => r.run_id === appState.selectedRunId)) {
    appState.selectedRunId = runs[0].run_id;
  }
  syncHashFromState();

  const currentRun = runs.find((r) => r.run_id === appState.selectedRunId);
  const effectiveDataset = appState.selectedScoreDataset || currentRun?.task_file || appState.selectedDataset;
  const exportQuery = queryString({ run_id: appState.selectedRunId, dataset: effectiveDataset });

  let tabBody = '';
  if (appState.resultsTab === 'scores') {
    const score = await get('/api/score?' + exportQuery);
    const allRuns = score.runs || [];
    const causes = Array.from(new Set(allRuns.map((r) => r.failure_cause).filter(Boolean))).sort();
    const filtered = allRuns.filter((r) => {
      if (appState.taskFilterText && !r.task_id.toLowerCase().includes(appState.taskFilterText.toLowerCase())) return false;
      if (appState.causeFilter === '__reply_only__') return r.reply_mentions_only_failure;
      if (appState.causeFilter) return r.failure_cause === appState.causeFilter;
      return true;
    });

    const summaryCards = Object.entries(score.pass_at_1 || {}).map(([label, rate]) => {
      const counts = score.model_lang_status_counts?.[label];
      return `<div class="metric">
        <div class="metric-label">${esc(label)} · Task pass rate (majority vote)</div>
        <div class="metric-value">${esc(pct(rate))}</div>
        <div class="metric-detail">${counts ? `ok=${counts.ok}, error=${counts.error}, aborted=${counts.aborted}` : ''}</div>
      </div>`;
    }).join('');

    const filterPills = `<div class="pill-bar" style="margin-bottom:12px">
      <button class="filter-pill ${!appState.causeFilter ? 'active' : ''}" data-cause="">All (${allRuns.length})</button>
      <button class="filter-pill ${appState.causeFilter === '__reply_only__' ? 'active' : ''}" data-cause="__reply_only__">Reply heuristic only (${allRuns.filter((r) => r.reply_mentions_only_failure).length})</button>
      ${causes.map((c) => `<button class="filter-pill ${appState.causeFilter === c ? 'active' : ''}" data-cause="${esc(c)}">${esc(c)} (${allRuns.filter((r) => r.failure_cause === c).length})</button>`).join('')}
      ${appState.taskFilterText ? `<button class="filter-pill active" data-task-jump="">Task: ${esc(appState.taskFilterText)} &times;</button>` : ''}
    </div>`;

    const queue = filtered.map((r) => ({ filename: r.trajectory_path.split(/[\\/]/).pop() }));
    const rowsHtml = filtered.map((r, idx) => {
      const fname = queue[idx].filename;
      const causeText = r.failure_cause
        ? `${r.failure_cause}${r.failure_detail ? ` (${r.failure_detail})` : ''}`
        : '—';
      return `<tr class="row-click">
        <td class="mono">${esc(r.model_id)}</td>
        <td>${esc(r.lang)}</td>
        <td class="mono">${esc(r.task_id)}</td>
        <td>${r.run_index}</td>
        <td>${statusBadge(r)}</td>
        <td class="mono">${esc(causeText)}</td>
        <td>${fmtSec(r.latency_seconds)}</td>
        <td>${fmtSec(r.model_seconds)}</td>
        <td>${fmtSec(r.retry_wait_seconds)} / ${fmtSec(r.pacing_wait_seconds)}</td>
        <td>${r.paused_seconds ? fmtSec(r.paused_seconds) : '0.00s'}</td>
        <td><button class="btn small" data-inspect-file="${esc(fname)}">Inspect</button></td>
      </tr>`;
    }).join('');

    tabBody = (score.fingerprint_warnings?.length
      ? `<div class="notice warning" style="margin-bottom:14px">${score.fingerprint_warnings.slice(0, 5).map(esc).join('<br>')}</div>`
      : '')
      + `<div class="metric-grid">${summaryCards || '<div class="metric"><div class="metric-label">Runs</div><div class="metric-value">0</div></div>'}</div>`
      + panel(
        `Trajectories (${filtered.length} shown)`,
        `Scored against ${score.task_file}. Use j / k inside inspector to step cleanly.`,
        filterPills + `<div class="table-scroll"><table class="data-table">
          <thead><tr><th>Model</th><th>Lang</th><th>Task</th><th>Run</th><th>Outcome</th><th>Failure Cause &amp; Detail</th><th>Latency</th><th>Model</th><th>Retry / Pacing</th><th>Paused</th><th>Action</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table></div>`
      );

    main._inspectQueue = queue;
  } else if (appState.resultsTab === 'report') {
    const report = await get('/api/report?' + exportQuery);
    tabBody = renderReportView(report);
  } else if (appState.resultsTab === 'matrix') {
    const matrix = await get('/api/compare-matrix?' + queryString({ dataset: effectiveDataset }));
    const mRows = (matrix.rows || []).map((r) => `<tr>
      <td class="mono">${esc(r.run_id)}</td>
      <td class="mono">${esc(r.model_id)}</td>
      <td>${pct(r.hinglish_task_pass_rate)} <span class="quiet-text">(${pct(r.hinglish_per_run_rate)} run)</span></td>
      <td>${pct(r.english_task_pass_rate)} <span class="quiet-text">(${pct(r.english_per_run_rate)} run)</span></td>
      <td>${esc(fmtDiff(r.hinglish_minus_english))}</td>
      <td>${r.mcnemar_p_value !== null ? r.mcnemar_p_value.toFixed(4) : 'n/a'} (n=${r.n_paired})</td>
      <td class="mono">${esc(r.dominant_cause || '—')}</td>
      <td>${r.ok_count} ok / ${r.error_count} err / ${r.aborted_count} ab</td>
      <td>${esc(r.cost_display)}</td>
    </tr>`).join('');
    tabBody = panel(
      'Multi-model comparison matrix',
      'Compares recent runs & CLI batches under a shared dataset rubric.',
      `<div class="table-scroll"><table class="data-table">
        <thead><tr><th>Run Batch</th><th>Model</th><th>Hinglish Task (Per-Run)</th><th>English Task (Per-Run)</th><th>HI − EN Gap</th><th>McNemar p</th><th>Top Cause</th><th>Status</th><th>Cost</th></tr></thead>
        <tbody>${mRows || '<tr><td colspan="9">No comparable runs.</td></tr>'}</tbody>
      </table></div>`
    );
  } else if (appState.resultsTab === 'compare') {
    if (!appState.compareLeft) appState.compareLeft = runs[0].run_id;
    if (!appState.compareRight) appState.compareRight = (runs[1] || runs[0]).run_id;
    const cmp = await get('/api/compare?' + queryString({
      left: appState.compareLeft,
      right: appState.compareRight,
      dataset: effectiveDataset,
    }));
    const flipRows = (cmp.flips || []).map((f) => `<tr>
      <td class="mono">${esc(f.task_id)}</td>
      <td>${esc(f.lang)}</td>
      <td>${f.run_index}</td>
      <td>${tag(f.left_passed ? 'PASS' : 'FAIL', f.left_passed ? 'pass' : 'fail')} <span class="quiet-text">${esc(f.left_cause || '')}</span></td>
      <td>${tag(f.right_passed ? 'PASS' : 'FAIL', f.right_passed ? 'pass' : 'fail')} <span class="quiet-text">${esc(f.right_cause || '')}</span></td>
    </tr>`).join('');
    const cfgRows = (cmp.changed_fields || []).map((c) => `<tr>
      <td class="mono">${esc(c.field)}</td>
      <td class="mono">${esc(JSON.stringify(c.left))}</td>
      <td class="mono">${esc(JSON.stringify(c.right))}</td>
    </tr>`).join('');
    tabBody = panel(
      'Pairwise run comparison',
      'Compare pass rate deltas, configuration drift, and individual PASS ↔ FAIL flips.',
      `<div class="form-grid" style="margin-bottom:14px">
        <div class="field"><label for="cmp-left">Left (baseline)</label><select id="cmp-left">${runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === appState.compareLeft ? 'selected' : ''}>${esc(r.run_id)} (${esc(r.model_id || '')})</option>`).join('')}</select></div>
        <div class="field"><label for="cmp-right">Right (candidate)</label><select id="cmp-right">${runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === appState.compareRight ? 'selected' : ''}>${esc(r.run_id)} (${esc(r.model_id || '')})</option>`).join('')}</select></div>
      </div>
      <div class="table-scroll"><table class="data-table"><thead><tr><th>Label</th><th>Left</th><th>Right</th><th>Diff</th></tr></thead><tbody>${(cmp.comparisons || []).map((c) => `<tr><td>${esc(c.label)}</td><td>${pct(c.left)}</td><td>${pct(c.right)}</td><td>${esc(fmtDiff(c.difference))}</td></tr>`).join('')}</tbody></table></div>`
    )
      + panel('Task flips (PASS ↔ FAIL)', `${(cmp.flips || []).length} run(s) changed outcome.`, `<div class="table-scroll"><table class="data-table"><thead><tr><th>Task</th><th>Lang</th><th>Run</th><th>Left</th><th>Right</th></tr></thead><tbody>${flipRows || '<tr><td colspan="5">No outcome flips between matching runs.</td></tr>'}</tbody></table></div>`)
      + panel('Manifest & configuration differences', `${(cmp.changed_fields || []).length} differing manifest field(s).`, `<div class="table-scroll"><table class="data-table"><thead><tr><th>Field</th><th>Left</th><th>Right</th></tr></thead><tbody>${cfgRows || '<tr><td colspan="3">Manifest fields match.</td></tr>'}</tbody></table></div>`);
  }

  const controlsBar = panel(
    'Scope & exports',
    'Dataset selection drives scoring, statistical report generation, and all downloads consistently.',
    `<div class="form-grid">
      <div class="field">
        <label for="run-picker">Run directory / CLI batch</label>
        <select id="run-picker">${runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === appState.selectedRunId ? 'selected' : ''}>${esc(r.run_id)} · ${esc(r.model_id || '')} (${esc(r.lang || '')})</option>`).join('')}</select>
      </div>
      <div class="field">
        <label for="score-dataset">Scoring task dataset</label>
        <select id="score-dataset">
          <option value="">(Use run default: ${esc(currentRun?.task_file || 'data/pilot/tasks.jsonl')})</option>
          ${datasets.filter((d) => d.valid).map((d) => `<option value="${esc(d.path)}" ${appState.selectedScoreDataset === d.path ? 'selected' : ''}>${esc(d.path)} (${d.task_count})</option>`).join('')}
        </select>
      </div>
    </div>
    <div class="form-actions">
      <div class="segmented">
        <button class="tab ${appState.resultsTab === 'scores' ? 'active' : ''}" data-tab="scores">Scores &amp; runs</button>
        <button class="tab ${appState.resultsTab === 'report' ? 'active' : ''}" data-tab="report">Statistical report</button>
        <button class="tab ${appState.resultsTab === 'matrix' ? 'active' : ''}" data-tab="matrix">Model matrix</button>
        <button class="tab ${appState.resultsTab === 'compare' ? 'active' : ''}" data-tab="compare">Run diff &amp; flips</button>
      </div>
      <div class="button-row" style="margin-left:auto">
        <a class="btn small" href="/api/export.csv?${esc(exportQuery)}">CSV</a>
        <a class="btn small" href="/api/export.report.md?${esc(exportQuery)}">Report .md</a>
        <a class="btn small" href="/api/export.report.json?${esc(exportQuery)}">Report .json</a>
        <a class="btn small" href="/api/export.redacted?${esc(exportQuery)}" target="_blank" rel="noreferrer">Redacted JSON</a>
      </div>
    </div>`
  );

  main.innerHTML = heading(
    'ANALYSIS',
    'Results & report',
    'Evaluate majority-vote task pass rate, cluster CIs, pass^k, McNemar pairing, and root-cause attribution.'
  ) + controlsBar + tabBody;

  main.querySelector('#run-picker')?.addEventListener('change', (e) => {
    appState.selectedRunId = e.target.value;
    appState.selectedScoreDataset = '';
    renderResults(main);
  });
  main.querySelectorAll('[data-quadrant]').forEach((btn) => btn.addEventListener('click', () => {
    const val = btn.dataset.quadrant;
    appState.mcnemarQuadrant = appState.mcnemarQuadrant === val ? '' : val;
    renderResults(main);
  }));
  main.querySelectorAll('[data-task-jump]').forEach((btn) => btn.addEventListener('click', () => {
    appState.taskFilterText = btn.dataset.taskJump || '';
    appState.resultsTab = 'scores';
    renderResults(main);
  }));
  main.querySelector('#score-dataset')?.addEventListener('change', (e) => {
    appState.selectedScoreDataset = e.target.value;
    renderResults(main);
  });
  main.querySelectorAll('[data-tab]').forEach((btn) => btn.addEventListener('click', () => {
    appState.resultsTab = btn.dataset.tab;
    renderResults(main);
  }));
  main.querySelectorAll('[data-cause]').forEach((btn) => btn.addEventListener('click', () => {
    appState.causeFilter = btn.dataset.cause;
    renderResults(main);
  }));
  main.querySelectorAll('[data-cause-jump]').forEach((btn) => btn.addEventListener('click', () => {
    appState.causeFilter = btn.dataset.causeJump;
    appState.resultsTab = 'scores';
    renderResults(main);
  }));
  main.querySelectorAll('[data-inspect-file]').forEach((btn) => btn.addEventListener('click', () => {
    openInspectorDrawer(btn.dataset.inspectFile, appState.selectedRunId, effectiveDataset, main._inspectQueue || []);
  }));
  main.querySelector('#cmp-left')?.addEventListener('change', (e) => {
    appState.compareLeft = e.target.value;
    renderResults(main);
  });
  main.querySelector('#cmp-right')?.addEventListener('change', (e) => {
    appState.compareRight = e.target.value;
    renderResults(main);
  });
}
