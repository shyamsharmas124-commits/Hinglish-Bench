"""Smoke tests for hinglish-bench package imports and harness construction."""

from __future__ import annotations

import importlib


def test_package_imports() -> None:
    """Verify all core hinglish_bench modules import without error."""
    modules = [
        "hinglish_bench",
        "hinglish_bench.cli",
        "hinglish_bench.config",
        "hinglish_bench.harness",
        "hinglish_bench.harness.graph",
        "hinglish_bench.harness.models",
        "hinglish_bench.harness.trajectory",
        "hinglish_bench.scoring",
        "hinglish_bench.scoring.metrics",
        "hinglish_bench.scoring.state_diff",
        "hinglish_bench.services",
        "hinglish_bench.services.base",
        "hinglish_bench.services.railway",
        "hinglish_bench.services.railway.db",
        "hinglish_bench.services.railway.models",
        "hinglish_bench.services.railway.tools",
        "hinglish_bench.services.upi",
        "hinglish_bench.services.upi.db",
        "hinglish_bench.services.upi.models",
        "hinglish_bench.services.upi.tools",
        "hinglish_bench.tasks",
        "hinglish_bench.tasks.loader",
        "hinglish_bench.tasks.schema",
    ]
    for module_name in modules:
        mod = importlib.import_module(module_name)
        assert mod is not None
