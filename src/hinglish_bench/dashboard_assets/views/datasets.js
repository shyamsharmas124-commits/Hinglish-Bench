import { bars, esc, get, heading, panel, post, queryString, tag, toast } from '../api.js';
import { appState } from '../state.js';

export async function renderDatasets(main) {
  const items = await get('/api/datasets');
  const selected = items.find((d) => d.path === appState.selectedDataset) || items[0];
  if (selected && !items.some((d) => d.path === appState.selectedDataset)) {
    appState.selectedDataset = selected.path;
  }
  const cov = selected?.valid
    ? await get('/api/coverage?' + queryString({ dataset: appState.selectedDataset })).catch(() => null)
    : null;

  const tableHtml = `<div class="table-scroll"><table class="data-table">
    <thead><tr><th>Dataset</th><th>Tasks</th><th>Preflight</th><th>Review</th><th>Issues</th><th>Action</th></tr></thead>
    <tbody>${items.map((d) => {
      const isSelected = d.path === appState.selectedDataset;
      return `<tr>
        <td class="mono">${esc(d.path)}${d.is_template_collection ? ' · templates' : ''}</td>
        <td>${d.task_count}</td>
        <td>${tag(d.valid ? 'valid' : 'invalid')}</td>
        <td>${d.runnable ? tag('runnable', 'ok') : tag(d.is_template_collection ? 'template' : 'blocked', 'aborted')}</td>
        <td>${d.errors?.length ? esc(d.errors.join(' · ')) : '—'}</td>
        <td><button class="btn small ${isSelected ? 'primary' : ''}" data-pick-dataset="${esc(d.path)}">${isSelected ? 'Selected' : 'Inspect'}</button></td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>`;

  const importHtml = `<div class="form-grid">
    <div class="field full">
      <label for="import-jsonl-file">JSONL task file</label>
      <input id="import-jsonl-file" type="file" accept=".jsonl,application/json">
      <small>Validates schema, unique IDs, seed files, and gold arg schemas, then saves under <span class="mono">data/authoring/imports/</span>.</small>
    </div>
  </div>
  <div class="form-actions"><button class="btn primary" id="import-jsonl-button">Validate &amp; import JSONL</button></div>`;

  main.innerHTML = heading(
    'DATA',
    'Datasets',
    'Preflight validation, dataset imports, and linguistic / operational coverage breakdowns.'
  )
    + panel('Datasets in data/', `${items.length} JSONL files discovered.`, tableHtml)
    + panel('Import validated JSONL', 'Single canonical dataset import workflow.', importHtml)
    + (cov
      ? `<div class="grid equal-grid">
          ${panel('Service coverage', appState.selectedDataset, bars(cov.services))}
          ${panel('Difficulty coverage', appState.selectedDataset, bars(cov.difficulties))}
          ${panel('Phenomenon & task tags', appState.selectedDataset, bars(cov.tags))}
          ${panel('Gold tool operations', appState.selectedDataset, bars(cov.operations))}
          ${panel('Action mode', appState.selectedDataset, bars(cov.action_modes))}
          ${panel('Ambiguity & review', appState.selectedDataset, bars({
            clarification_required: cov.ambiguity?.clarification_required ?? 0,
            ambiguity_tagged: cov.ambiguity?.ambiguity_tagged ?? 0,
            independently_reviewed: cov.independently_reviewed ?? 0,
            pending_review: cov.pending_review ?? 0,
          }))}
        </div>`
      : '');

  main.querySelectorAll('[data-pick-dataset]').forEach((btn) => btn.addEventListener('click', () => {
    appState.selectedDataset = btn.dataset.pickDataset;
    renderDatasets(main);
  }));

  main.querySelector('#import-jsonl-button')?.addEventListener('click', async () => {
    try {
      const file = main.querySelector('#import-jsonl-file').files?.[0];
      if (!file) {
        toast('Choose a JSONL file first.');
        return;
      }
      const res = await post('/api/tasks/import', { filename: file.name, jsonl: await file.text() });
      appState.selectedDataset = res.dataset;
      toast(`Imported ${res.task_count} task(s) to ${res.dataset}`);
      renderDatasets(main);
    } catch (err) {
      toast(err.message);
    }
  });
}
