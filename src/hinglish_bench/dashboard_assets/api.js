export function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[ch]));
}

export function tag(value, customClass = '') {
  const raw = String(value ?? 'unknown');
  const cls = (customClass || raw).toLowerCase().replace(/[^a-z0-9_-]+/g, '-');
  return `<span class="status-tag ${esc(cls)}">${esc(raw)}</span>`;
}

export function pct(value) {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : 'n/a';
}

export function fmtDiff(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'n/a';
  const sign = value > 0 ? '+' : '';
  return `${sign}${(value * 100).toFixed(1)} pp`;
}

export function fmtSec(value) {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)}s` : '-';
}

export function num(value) {
  return Number(value || 0).toLocaleString();
}

export function panel(title, subtitle, body, actions = '') {
  return `<section class="panel">
    <div class="panel-header">
      <div>
        <h2 class="panel-title">${esc(title)}</h2>
        ${subtitle ? `<p class="panel-subtitle">${esc(subtitle)}</p>` : ''}
      </div>
      ${actions ? `<div class="button-row">${actions}</div>` : ''}
    </div>
    ${body}
  </section>`;
}

export function heading(eyebrow, title, description, actions = '') {
  return `<div class="page-heading">
    <div>
      <p class="eyebrow">${esc(eyebrow)}</p>
      <h1>${esc(title)}</h1>
      ${description ? `<p>${esc(description)}</p>` : ''}
    </div>
    ${actions ? `<div class="button-row">${actions}</div>` : ''}
  </div>`;
}

export function bars(map) {
  const entries = Object.entries(map || {});
  if (!entries.length) return '<div class="empty">No items recorded.</div>';
  const max = Math.max(1, ...entries.map(([, count]) => Number(count) || 0));
  return `<div class="coverage-list">${entries.map(([name, count]) => {
    const val = Number(count) || 0;
    return `<div class="coverage-row">
      <div class="coverage-name" title="${esc(name)}">${esc(name)}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(val / max) * 100}%"></div></div>
      <div class="coverage-count">${val}</div>
    </div>`;
  }).join('')}</div>`;
}

export function canonicalSort(value) {
  if (Array.isArray(value)) return value.map(canonicalSort);
  if (value && typeof value === 'object') {
    const out = {};
    for (const key of Object.keys(value).sort()) {
      out[key] = canonicalSort(value[key]);
    }
    return out;
  }
  return value;
}

export function canonicalStringify(value) {
  return JSON.stringify(canonicalSort(value), null, 2);
}

export function canonicalEqual(a, b) {
  return JSON.stringify(canonicalSort(a)) === JSON.stringify(canonicalSort(b));
}

let toastTimer = null;
export function toast(message) {
  const el = document.querySelector('#toast');
  if (!el) return;
  el.textContent = String(message ?? '');
  el.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('visible'), 3600);
}

export async function get(url) {
  const res = await fetch(url, { cache: 'no-store' });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

export async function post(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

export function queryString(params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== undefined && v !== null && String(v) !== '') q.set(k, String(v));
  }
  return q.toString();
}
