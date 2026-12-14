"""Asset loader for the unbundled local web dashboard."""

from __future__ import annotations

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "dashboard_assets"

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


def load_dashboard_asset(relative_path: str) -> tuple[bytes, str]:
    """Read an asset under `dashboard_assets/` with path-traversal protection."""
    clean = relative_path.lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise FileNotFoundError(f"Invalid dashboard asset path: {relative_path}")
    target = (ASSETS_DIR / clean).resolve()
    root = ASSETS_DIR.resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError(f"Dashboard asset not found: {relative_path}")
    content_type = _MIME_TYPES.get(target.suffix.casefold(), "application/octet-stream")
    return target.read_bytes(), content_type


def get_app_html() -> str:
    """Return the main dashboard HTML entrypoint."""
    return (ASSETS_DIR / "index.html").read_text(encoding="utf-8")
