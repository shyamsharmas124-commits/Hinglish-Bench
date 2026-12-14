import { esc, get, heading, panel } from '../api.js';

export async function renderSettings(main) {
  const [cfg, catalog] = await Promise.all([get('/api/config'), get('/api/catalog')]);

  const secretRows = Object.entries(cfg)
    .filter(([k]) => k.endsWith('_key_configured'))
    .map(([k, v]) => `<div class="setting-row">
      <div class="setting-key">${esc(k.replace('_key_configured', ''))} API key</div>
      <div class="setting-value"><span class="key-state ${v ? 'ready' : ''}"><i></i>${v ? 'configured' : 'not configured'}</span></div>
    </div>`).join('');

  const configRows = Object.entries(cfg)
    .filter(([k]) => !k.endsWith('_key_configured'))
    .map(([k, v]) => `<div class="setting-row">
      <div class="setting-key">${esc(k)}</div>
      <div class="setting-value">${esc(typeof v === 'object' ? JSON.stringify(v) : v)}</div>
    </div>`).join('');

  const catalogRows = (catalog.models || []).map((m) => `<tr>
    <td class="mono">${esc(m.model_id)}</td>
    <td>${m.input_per_1m ?? 'unknown'}</td>
    <td>${m.output_per_1m ?? 'unknown'}</td>
    <td class="mono">${esc(Object.keys(m.default_extra_params || {}).length ? JSON.stringify(m.default_extra_params) : '—')}</td>
    <td>${esc(m.source)}</td>
    <td>${esc(m.pricing_checked_at || 'user override')}</td>
  </tr>`).join('');

  main.innerHTML = heading(
    'WORKSPACE',
    'Settings & provider catalog',
    'Effective configuration from environment and .env. Secret keys are never exposed in responses or manifests.'
  )
    + `<div class="grid equal-grid">
        ${panel('Provider credential status', 'Edit .env or shell environment variables and restart to pick up new keys.', `<div class="settings-list">${secretRows}</div>`)}
        ${panel('Effective defaults', 'Captured in every run manifest (benign params like max_tokens are preserved cleanly).', `<div class="settings-list">${configRows}</div><div class="divider"></div><a class="help-link" href="/docs/configuration.md" target="_blank" rel="noreferrer">Configuration reference</a>`)}
      </div>`
    + panel(
      'Local provider catalog',
      catalog.source,
      `<div class="table-scroll"><table class="data-table">
        <thead><tr><th>Model ID</th><th>Input / 1M</th><th>Output / 1M</th><th>Default extra_params</th><th>Source</th><th>Checked</th></tr></thead>
        <tbody>${catalogRows}</tbody>
      </table></div>`
    );
}
