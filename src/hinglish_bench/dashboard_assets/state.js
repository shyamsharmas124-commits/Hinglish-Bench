export const VIEW_TITLES = {
  overview: 'Overview',
  run: 'Run benchmark',
  results: 'Results & report',
  tasks: 'Tasks & review',
  datasets: 'Datasets',
  settings: 'Settings',
};

export const appState = {
  view: 'overview',
  selectedDataset: 'data/pilot/tasks.jsonl',
  selectedTaskId: null,
  selectedRunId: null,
  selectedScoreDataset: '',
  resultsTab: 'scores', // scores | report | compare | matrix
  causeFilter: '',
  mcnemarQuadrant: '',
  taskFilterText: '',
  compareLeft: '',
  compareRight: '',
  configCache: null,
  catalogCache: null,
  lastRunStatus: null,
};

export function syncHashFromState() {
  const parts = [appState.view];
  if (appState.view === 'results' && appState.selectedRunId) {
    parts.push(encodeURIComponent(appState.selectedRunId));
  } else if (appState.view === 'tasks' && appState.selectedTaskId) {
    parts.push(encodeURIComponent(appState.selectedTaskId));
  }
  const next = '#' + parts.join('/');
  if (window.location.hash !== next) {
    history.replaceState(null, '', next);
  }
}

export function readStateFromHash() {
  const raw = window.location.hash.replace(/^#/, '');
  if (!raw) return;
  const [view, arg] = raw.split('/');
  if (VIEW_TITLES[view]) {
    appState.view = view;
    if (view === 'results' && arg) appState.selectedRunId = decodeURIComponent(arg);
    if (view === 'tasks' && arg) appState.selectedTaskId = decodeURIComponent(arg);
  }
}
