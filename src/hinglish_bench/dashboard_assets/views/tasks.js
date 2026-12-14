import { canonicalEqual, canonicalStringify, esc, get, heading, panel, post, queryString, tag, toast } from '../api.js';
import { appState, syncHashFromState } from '../state.js';

function blankTask(existingTasks = []) {
  const ids = new Set((existingTasks || []).map((t) => t.id));
  let idx = 1;
  while (ids.has(`draft-${String(idx).padStart(3, '0')}`)) idx += 1;
  return {
    id: `draft-${String(idx).padStart(3, '0')}`,
    category: 'upi_transfer',
    difficulty: 'easy',
    services: ['upi'],
    tags: [],
    utterance_hinglish_roman: '',
    utterance_english: '',
    follow_up_turns: [],
    seed_state_id: 'upi_default',
    seed_state_ids: {},
    expected_final_state: { upi: { tables: { upi_transactions: [] } } },
    allow_extra_rows: [],
    gold_tool_calls: [],
    must_not_do: [],
    expect_no_state_change: false,
    expect_clarification: false,
    expect_reply_mentions: [],
    expected_date: null,
    notes: '',
    annotator_id: 'ann-01',
    reviewer_id: null,
  };
}

function extractEntities(text) {
  const s = String(text || '');
  const nums = s.match(/\b\d[\d,.]*\b/g) || [];
  const codes = s.match(/\bMK[A-Z0-9]+\b/g) || [];
  const vpas = s.match(/[a-z0-9._-]+@[a-z0-9._-]+/gi) || [];
  return {
    numbers: Array.from(new Set(nums)),
    codes: Array.from(new Set(codes)),
    vpas: Array.from(new Set(vpas)),
  };
}

function checkEntityParity(hiText, enText) {
  const hi = extractEntities(hiText);
  const en = extractEntities(enText);
  const warnings = [];
  for (const kind of ['numbers', 'codes', 'vpas']) {
    const missingInEn = hi[kind].filter((x) => !en[kind].includes(x));
    const missingInHi = en[kind].filter((x) => !hi[kind].includes(x));
    if (missingInEn.length) warnings.push(`Present in Hinglish but not English (${kind}): ${missingInEn.join(', ')}`);
    if (missingInHi.length) warnings.push(`Present in English but not Hinglish (${kind}): ${missingInHi.join(', ')}`);
  }
  return warnings;
}

const ALLOW_EXTRA_TABLES = ['upi_transactions', 'upi_collect_requests', 'railway_bookings'];

export async function renderTasks(main) {
  const datasets = await get('/api/datasets');
  if (!datasets.some((d) => d.path === appState.selectedDataset)) {
    appState.selectedDataset = datasets[0]?.path || 'data/pilot/tasks.jsonl';
  }
  const data = await get('/api/coverage?' + queryString({ dataset: appState.selectedDataset })).catch(() => ({
    tasks: [],
    reviews: {},
  }));
  const tasks = data.tasks || [];
  if (!appState.selectedTaskId || !tasks.some((t) => t.id === appState.selectedTaskId)) {
    appState.selectedTaskId = tasks[0]?.id || null;
  }
  syncHashFromState();

  const current = tasks.find((t) => t.id === appState.selectedTaskId) || blankTask(tasks);
  const review = data.reviews?.[current.id] || {};
  const isAuthoring = appState.selectedDataset.startsWith('data/authoring/');

  const diffRows = (() => {
    if (!review.approved_task_snapshot) return '';
    const prev = review.approved_task_snapshot;
    const keys = Object.keys(current);
    const changed = keys.filter((k) => !canonicalEqual(prev[k], current[k]));
    if (!changed.length) return '';
    return `<div class="panel" style="margin:0">
      <h3 class="panel-title">Changes since approved snapshot</h3>
      <div class="settings-list" style="margin-top:8px">${changed.map((k) => `<div class="setting-row">
        <div class="setting-key">${esc(k)}</div>
        <div class="setting-value">
          <div class="quiet-text">Approved:</div><pre class="pre-box">${esc(canonicalStringify(prev[k]))}</pre>
          <div class="quiet-text">Current:</div><pre class="pre-box">${esc(canonicalStringify(current[k]))}</pre>
        </div>
      </div>`).join('')}</div>
    </div>`;
  })();

  const parityWarnings = checkEntityParity(current.utterance_hinglish_roman, current.utterance_english);

  const listHtml = `<div>
    <div class="field" style="margin-bottom:10px">
      <label for="task-dataset-select">Dataset</label>
      <select id="task-dataset-select">${datasets.map((d) => `<option value="${esc(d.path)}" ${d.path === appState.selectedDataset ? 'selected' : ''}>${esc(d.path)} (${d.task_count})</option>`).join('')}</select>
    </div>
    <div class="task-list">${tasks.map((t) => {
      const r = data.reviews?.[t.id] || {};
      const st = r.stale ? 'stale' : (r.status || 'needs-review');
      return `<button class="task-item ${t.id === current.id ? 'selected' : ''}" data-task-id="${esc(t.id)}">
        <strong>${esc(t.id)}</strong>
        <small>${esc(t.category)} · ${esc(st)}</small>
      </button>`;
    }).join('')}</div>
    <div class="form-actions">
      <button class="btn small" id="new-task-button">+ New task</button>
    </div>
  </div>`;

  const editorHtml = `<form id="task-form" class="task-editor">
    <div class="notice info" id="parity-box" style="${parityWarnings.length ? '' : 'display:none'}">${parityWarnings.map(esc).join('<br>')}</div>
    ${review.stale ? '<div class="notice warning">This task changed after approval and requires fresh independent review.</div>' : ''}
    ${diffRows}
    <div class="form-grid">
      <div class="field"><label for="task-id">Task ID</label><input id="task-id" value="${esc(current.id)}" required></div>
      <div class="field"><label for="category">Category</label><input id="category" value="${esc(current.category)}" required></div>
      <div class="field"><label for="difficulty">Difficulty</label><select id="difficulty">${['easy', 'medium', 'hard'].map((d) => `<option value="${d}" ${current.difficulty === d ? 'selected' : ''}>${d}</option>`).join('')}</select></div>
      <div class="field"><label for="expected-date">Expected ISO date (railway)</label><input id="expected-date" value="${esc(current.expected_date || '')}" placeholder="YYYY-MM-DD (optional)"></div>
      <div class="field"><label for="services">Services (comma-separated)</label><input id="services" value="${esc((current.services || []).join(', '))}" required></div>
      <div class="field"><label for="tags">Phenomenon &amp; task tags</label><input id="tags" value="${esc((current.tags || []).join(', '))}" placeholder="temporal_relative, negation"></div>
      <div class="field"><label for="seed-id">Primary seed state ID</label><input id="seed-id" value="${esc(current.seed_state_id)}" required></div>
      <div class="field"><label for="seed-overrides">Per-service seed overrides JSON</label><input id="seed-overrides" value="${esc(JSON.stringify(current.seed_state_ids || {}))}"></div>
    </div>

    <div class="paired-fields">
      <div class="field"><label for="hi-utt">Roman Hinglish utterance</label><textarea id="hi-utt">${esc(current.utterance_hinglish_roman)}</textarea></div>
      <div class="field"><label for="en-utt">English twin utterance</label><textarea id="en-utt">${esc(current.utterance_english)}</textarea></div>
    </div>

    <div class="form-grid">
      <div class="field full"><label for="follow-up-turns">Follow-up turns JSON (array of Hinglish/English pairs)</label><textarea id="follow-up-turns">${esc(JSON.stringify(current.follow_up_turns || [], null, 2))}</textarea></div>
      <div class="field">
        <label for="gold-calls"><span>Gold tool calls JSON</span><button class="btn small quiet" type="button" id="add-gold-call-btn">+ Add tool call</button></label>
        <textarea id="gold-calls">${esc(JSON.stringify(current.gold_tool_calls || [], null, 2))}</textarea>
      </div>
      <div class="field"><label for="expected-state">Expected final state JSON (delta semantics)</label><textarea id="expected-state">${esc(JSON.stringify(current.expected_final_state || {}, null, 2))}</textarea></div>
      <div class="field"><label for="must-not-do">MustNotDo rules JSON</label><textarea id="must-not-do">${esc(JSON.stringify(current.must_not_do || [], null, 2))}</textarea></div>
      <div class="field">
        <label for="reply-mentions"><span>expect_reply_mentions JSON</span><button class="btn small quiet" type="button" id="add-mention-group-btn">+ Add alt group</button></label>
        <textarea id="reply-mentions">${esc(JSON.stringify(current.expect_reply_mentions || [], null, 2))}</textarea>
      </div>
    </div>

    <div class="field">
      <span class="field-label">Allowed extra rows (tables permitting extra non-seed rows)</span>
      <div class="check-group">${ALLOW_EXTRA_TABLES.map((tbl) => `<label class="check-row"><input type="checkbox" class="allow-extra-cb" value="${tbl}" ${(current.allow_extra_rows || []).includes(tbl) ? 'checked' : ''}> <span class="mono">${tbl}</span></label>`).join('')}</div>
    </div>

    <div class="check-group">
      <label class="check-row"><input type="checkbox" id="expect-no-change" ${current.expect_no_state_change ? 'checked' : ''}> Expect no state change</label>
      <label class="check-row"><input type="checkbox" id="expect-clarification" ${current.expect_clarification ? 'checked' : ''}> Expect clarification</label>
    </div>

    <div class="form-grid">
      <div class="field"><label for="annotator-id">Annotator ID</label><input id="annotator-id" value="${esc(current.annotator_id)}" required></div>
      <div class="field"><label for="reviewer-id">Reviewer ID</label><input id="reviewer-id" value="${esc(review.reviewer_id || current.reviewer_id || '')}"></div>
      <div class="field full"><label for="task-notes">Notes (not scored)</label><input id="task-notes" value="${esc(current.notes || '')}"></div>
    </div>

    <div id="authoring-feedback"></div>
    <div id="replay-preview-box"></div>

    <div class="form-actions">
      <button class="btn small" type="button" id="validate-task-button">Validate schema</button>
      <button class="btn small" type="button" id="replay-preview-button">Replay gold &amp; preview delta</button>
      <button class="btn primary" type="submit">${isAuthoring ? 'Save in authoring dataset' : 'Save authoring copy'}</button>
    </div>

    <div class="divider"></div>
    <h3 class="panel-title">Independent review sign-off</h3>
    <div class="form-grid" style="margin-top:8px">
      <div class="field"><label for="review-status">Status</label><select id="review-status">${['needs-review', 'approved', 'rejected', 'draft'].map((s) => `<option value="${s}" ${(review.status || 'needs-review') === s ? 'selected' : ''}>${s}</option>`).join('')}</select></div>
      <div class="field"><label for="review-notes">Review notes</label><input id="review-notes" value="${esc(review.notes || '')}"></div>
    </div>
    <label class="check-row" style="margin-top:6px"><input type="checkbox" id="sync-jsonl" checked> Sync approved <span class="mono">reviewer_id</span> into dataset JSONL file</label>
    <div class="form-actions">
      <button class="btn small primary" type="button" id="submit-review-button">Save review decision</button>
    </div>
  </form>`;

  main.innerHTML = heading(
    'AUTHORING',
    'Tasks & review',
    'Author paired Hinglish/English tasks, verify entity parity, preview gold state deltas, and approve reviews.',
    `<label class="btn small">Import JSONL<input id="import-tasks-file" type="file" accept=".jsonl" hidden></label>`
  )
    + `<div class="task-layout">
        ${panel('Tasks', `${tasks.length} items`, listHtml)}
        ${panel(`Editing: ${current.id}`, `Source: ${appState.selectedDataset}`, editorHtml)}
      </div>`;

  function buildPayload() {
    main.querySelectorAll('.field-error').forEach((el) => el.classList.remove('field-error'));
    const parseJson = (id, label, fallback) => {
      const el = main.querySelector('#' + id);
      try {
        return JSON.parse(el.value || fallback);
      } catch (err) {
        el.classList.add('field-error');
        throw new Error(`${label} JSON is invalid: ${err.message}`);
      }
    };
    const expDate = main.querySelector('#expected-date').value.trim();
    const revVal = main.querySelector('#reviewer-id').value.trim();
    const allowExtra = Array.from(main.querySelectorAll('.allow-extra-cb:checked')).map((el) => el.value);
    return {
      ...current,
      id: main.querySelector('#task-id').value.trim(),
      category: main.querySelector('#category').value.trim(),
      difficulty: main.querySelector('#difficulty').value,
      services: main.querySelector('#services').value.split(',').map((s) => s.trim()).filter(Boolean),
      tags: main.querySelector('#tags').value.split(',').map((s) => s.trim()).filter(Boolean),
      utterance_hinglish_roman: main.querySelector('#hi-utt').value,
      utterance_english: main.querySelector('#en-utt').value,
      follow_up_turns: parseJson('follow-up-turns', 'Follow-up turns', '[]'),
      seed_state_id: main.querySelector('#seed-id').value.trim(),
      seed_state_ids: parseJson('seed-overrides', 'Seed overrides', '{}'),
      expected_final_state: parseJson('expected-state', 'Expected final state', '{}'),
      allow_extra_rows: allowExtra,
      gold_tool_calls: parseJson('gold-calls', 'Gold tool calls', '[]'),
      must_not_do: parseJson('must-not-do', 'MustNotDo', '[]'),
      expect_reply_mentions: parseJson('reply-mentions', 'expect_reply_mentions', '[]'),
      expect_no_state_change: main.querySelector('#expect-no-change').checked,
      expect_clarification: main.querySelector('#expect-clarification').checked,
      expected_date: expDate || null,
      notes: main.querySelector('#task-notes').value,
      annotator_id: main.querySelector('#annotator-id').value.trim(),
      reviewer_id: revVal || null,
    };
  }

  function showFeedback(msg, ok) {
    const box = main.querySelector('#authoring-feedback');
    box.innerHTML = `<div class="notice ${ok ? 'success' : 'error'}">${esc(msg)}</div>`;
  }

  main.querySelector('#task-dataset-select')?.addEventListener('change', (e) => {
    appState.selectedDataset = e.target.value;
    appState.selectedTaskId = null;
    renderTasks(main);
  });
  main.querySelectorAll('[data-task-id]').forEach((b) => b.addEventListener('click', () => {
    appState.selectedTaskId = b.dataset.taskId;
    renderTasks(main);
  }));
  main.querySelector('#new-task-button')?.addEventListener('click', () => {
    appState.selectedTaskId = '__new__';
    renderTasks(main);
  });

  ['#hi-utt', '#en-utt'].forEach((sel) => main.querySelector(sel)?.addEventListener('input', () => {
    const warns = checkEntityParity(main.querySelector('#hi-utt').value, main.querySelector('#en-utt').value);
    const box = main.querySelector('#parity-box');
    if (warns.length) {
      box.style.display = 'block';
      box.innerHTML = warns.map(esc).join('<br>');
    } else {
      box.style.display = 'none';
    }
  }));

  main.querySelector('#add-gold-call-btn')?.addEventListener('click', () => {
    try {
      const el = main.querySelector('#gold-calls');
      const arr = JSON.parse(el.value || '[]');
      arr.push({ tool: 'get_balance', args: {}, turn: 1 });
      el.value = JSON.stringify(arr, null, 2);
    } catch {
      toast('Fix existing Gold tool calls JSON first.');
    }
  });
  main.querySelector('#add-mention-group-btn')?.addEventListener('click', () => {
    try {
      const el = main.querySelector('#reply-mentions');
      const arr = JSON.parse(el.value || '[]');
      arr.push(['keyword_en', 'keyword_hi']);
      el.value = JSON.stringify(arr, null, 2);
    } catch {
      toast('Fix existing expect_reply_mentions JSON first.');
    }
  });

  main.querySelector('#validate-task-button')?.addEventListener('click', async () => {
    try {
      const res = await post('/api/tasks/validate', { task: buildPayload() });
      showFeedback(res.valid ? 'Schema & tool arguments are valid.' : res.errors.join(' | '), res.valid);
    } catch (err) {
      showFeedback(err.message, false);
    }
  });

  main.querySelector('#replay-preview-button')?.addEventListener('click', async () => {
    try {
      const preview = await post('/api/tasks/replay-preview', { task: buildPayload() });
      const res = preview.results?.[0] || {};
      const suggested = JSON.stringify(preview.suggested_expected_state || {}, null, 2);
      const box = main.querySelector('#replay-preview-box');
      box.innerHTML = `<div class="notice ${res.passed ? 'success' : 'warning'}">
        <strong>Gold replay: ${res.passed ? 'PASSED' : 'DIFF DETECTED'}</strong>
        <div>${esc((res.reasons || []).join(' · ') || 'State matches.')}</div>
        <div class="quiet-text" style="margin-top:6px">Suggested <span class="mono">expected_final_state</span> delta:</div>
        <pre class="pre-box">${esc(suggested)}</pre>
        <div class="form-actions"><button class="btn small primary" type="button" id="apply-delta-btn">Apply suggested delta to form</button></div>
      </div>`;
      box.querySelector('#apply-delta-btn')?.addEventListener('click', () => {
        main.querySelector('#expected-state').value = suggested;
        toast('Applied gold replay delta to expected_final_state.');
      });
    } catch (err) {
      showFeedback(err.message, false);
    }
  });

  main.querySelector('#task-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const payload = buildPayload();
      const res = await post('/api/tasks/save', {
        task: payload,
        target_dataset: isAuthoring ? appState.selectedDataset : null,
        source_dataset: appState.selectedDataset,
      });
      appState.selectedDataset = res.dataset;
      appState.selectedTaskId = res.task_id;
      toast(`Saved ${res.task_id} to ${res.dataset}`);
      renderTasks(main);
    } catch (err) {
      showFeedback(err.message, false);
    }
  });

  main.querySelector('#submit-review-button')?.addEventListener('click', async () => {
    try {
      const res = await post('/api/tasks/review', {
        task_id: main.querySelector('#task-id').value.trim(),
        dataset: appState.selectedDataset,
        status: main.querySelector('#review-status').value,
        reviewer_id: main.querySelector('#reviewer-id').value.trim(),
        notes: main.querySelector('#review-notes').value,
        sync_to_dataset: main.querySelector('#sync-jsonl').checked,
      });
      toast(`Review saved (${res.status}).`);
      renderTasks(main);
    } catch (err) {
      showFeedback(err.message, false);
    }
  });

  main.querySelector('#import-tasks-file')?.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const res = await post('/api/tasks/import', { filename: file.name, jsonl: await file.text() });
      appState.selectedDataset = res.dataset;
      appState.selectedTaskId = null;
      toast(`Imported ${res.task_count} tasks to ${res.dataset}`);
      renderTasks(main);
    } catch (err) {
      toast(`Import failed: ${err.message}`);
    } finally {
      e.target.value = '';
    }
  });
}
