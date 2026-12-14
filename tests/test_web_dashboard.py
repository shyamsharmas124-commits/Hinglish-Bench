"""Tests for dashboard backend APIs, RunControl pause isolation, authoring sync, and CLI root."""

from __future__ import annotations

import http.client
import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from tests.fakes import ScriptedChatModel
from typer.testing import CliRunner

from hinglish_bench.cli import app
from hinglish_bench.config import BenchmarkConfig
from hinglish_bench.harness.control import RunControl
from hinglish_bench.harness.graph import RequestPacer
from hinglish_bench.harness.runner import _redact_public_value, replay_gold_tasks, run_benchmark
from hinglish_bench.harness.trajectory import (
    StateDumpRecord,
    TrajectoryRecord,
    load_trajectory,
    write_state_dump,
    write_trajectory,
)
from hinglish_bench.scoring.report import generate_report
from hinglish_bench.tasks.loader import load_tasks
from hinglish_bench.tasks.schema import Task
from hinglish_bench.web import create_dashboard_server


def _setup_workspace(tmp_path: Path) -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    shutil.copytree(repo_root / "data" / "seeds", tmp_path / "data" / "seeds")
    (tmp_path / "data" / "pilot").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        repo_root / "data" / "pilot" / "tasks.jsonl", tmp_path / "data" / "pilot" / "tasks.jsonl"
    )
    return tmp_path


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw)


def test_run_control_pause_excludes_pause_from_pacer_slept() -> None:
    """Pause intervals are tracked separately and never inflate RequestPacer slept time."""
    control = RunControl()
    pacer = RequestPacer(max_requests_per_minute=120.0)  # 0.5s interval
    assert pacer.acquire(control=control) == 0.0

    def pause_briefly() -> None:
        time.sleep(0.05)
        control.pause()
        time.sleep(0.18)
        control.resume()

    t = threading.Thread(target=pause_briefly)
    t.start()
    t0 = time.monotonic()
    slept = pacer.acquire(control=control)
    wall = time.monotonic() - t0
    t.join()

    assert pacer.last_paused_seconds >= 0.10
    assert slept < wall
    assert 0.30 <= slept <= 0.65

    control.cancel()
    ok, _ = control.wait_timed(5.0)
    assert ok is False


def test_redact_public_value_preserves_max_tokens_and_scrubs_urls() -> None:
    """Benign token parameters survive redaction while secret keys and URLs are scrubbed."""
    cleaned = _redact_public_value(
        {
            "max_tokens": 1024,
            "max_completion_tokens": 512,
            "stop_token": "<|end|>",
            "api_key": "secret-123",
            "access_token": "tok-xyz",
            "custom_endpoint": "https://user:pass@example.com/v1?api_key=k1&ok=1#token=frag",
        }
    )
    assert cleaned["max_tokens"] == 1024
    assert cleaned["max_completion_tokens"] == 512
    assert cleaned["stop_token"] == "<|end|>"
    assert cleaned["api_key"] == "<redacted>"
    assert cleaned["access_token"] == "<redacted>"
    assert "pass" not in cleaned["custom_endpoint"]
    assert "k1" not in cleaned["custom_endpoint"]
    assert "frag" not in cleaned["custom_endpoint"]


def test_multi_turn_gold_replay_and_max_steps_follow_up_flag(tmp_path: Path) -> None:
    """Gold replay respects `GoldToolCall.turn` and `follow_up_turns` flags truncation."""
    ws = _setup_workspace(tmp_path)
    multi_task = Task.model_validate(
        {
            "id": "multi-turn-001",
            "category": "upi_transfer",
            "difficulty": "medium",
            "services": ["upi"],
            "utterance_hinglish_roman": "Priya ko 100 rupaye bhej do lunch ke liye.",
            "utterance_english": "Send 100 rupees to Priya for lunch.",
            "follow_up_turns": [
                {
                    "utterance_hinglish_roman": "Ab Rohit ko bhi 200 rupaye bhej dena.",
                    "utterance_english": "Now also send 200 rupees to Rohit.",
                }
            ],
            "seed_state_id": "upi_default",
            "expected_final_state": {
                "upi": {
                    "tables": {
                        "upi_transactions": [
                            {"receiver_upi": "priya.nair@mockupi", "amount_paise": 10_000},
                            {"receiver_upi": "rohit.sharma@mockupi", "amount_paise": 20_000},
                        ]
                    }
                }
            },
            "gold_tool_calls": [
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "priya.nair@mockupi", "amount": 100},
                    "turn": 1,
                },
                {
                    "tool": "send_money",
                    "args": {"payee_vpa": "rohit.sharma@mockupi", "amount": 200},
                    "turn": 2,
                },
            ],
            "annotator_id": "ann-01",
            "reviewer_id": "rev-01",
        }
    )
    task_file = ws / "data" / "multi.jsonl"
    task_file.write_text(multi_task.model_dump_json() + "\n", encoding="utf-8")

    replay = replay_gold_tasks(task_file, seeds_dir=ws / "data" / "seeds")
    assert len(replay) == 1
    assert replay[0].passed is True

    # If turn 1 hits max_steps=1 with tool calls, turn 2 is skipped with an explicit reason.
    loop_model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "get_balance", "args": {}, "id": "t1"}]),
        ]
    )
    out_paths = run_benchmark(
        task_file=task_file,
        model_name="fake-model",
        runs=1,
        lang="hinglish",
        output_dir=ws / "runs",
        seeds_dir=ws / "data" / "seeds",
        config=BenchmarkConfig(max_steps=1, max_requests_per_minute=0),
        model_factory=lambda *_: loop_model,
    )
    rec = load_trajectory(out_paths[0])[0]
    assert rec.terminated_reason == "max_steps_reached_follow_up_skipped"


def test_dashboard_cli_root_authoring_exports_and_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end test of the local dashboard HTTP API, CLI runs discovery, and exports."""
    ws = _setup_workspace(tmp_path)
    monkeypatch.chdir(ws)

    # Seed flat CLI trajectories directly into runs/ (no manifest.json)
    tasks = load_tasks(ws / "data" / "pilot" / "tasks.jsonl", skip_templates_in_pilot=True)
    pilot_upi = next(t for t in tasks if t.id == "pilot-upi-001")
    for lang, passed in (("hinglish", True), ("english", False)):
        stem = f"demo-model__{pilot_upi.id}__{lang}__run0"
        write_trajectory(
            TrajectoryRecord(
                model_id="demo-model",
                task_id=pilot_upi.id,
                lang=lang,
                run_index=0,
                status="ok",
                latency_seconds=1.25,
                model_seconds=1.10,
                retry_wait_seconds=0.10,
                pacing_wait_seconds=0.05,
                paused_seconds=2.50,
                messages=[
                    {"type": "ai", "content": "Where should I send?" if not passed else "Done."}
                ],
            ),
            ws / "runs" / f"{stem}.jsonl",
            overwrite=True,
        )
        write_state_dump(
            StateDumpRecord(
                model_id="demo-model",
                task_id=pilot_upi.id,
                lang=lang,
                run_index=0,
                seed_state={
                    "upi": {
                        "tables": {
                            "upi_accounts": [
                                {"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_200_000}
                            ],
                            "upi_transactions": [],
                        }
                    }
                },
                final_state=(
                    {
                        "upi": {
                            "tables": {
                                "upi_accounts": [
                                    {"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_150_000}
                                ],
                                "upi_transactions": [
                                    {
                                        "tx_id": "TX001",
                                        "sender_upi": "aarav.mehta@mockupi",
                                        "receiver_upi": "priya.nair@mockupi",
                                        "amount_paise": 50_000,
                                        "status": "completed",
                                    }
                                ],
                            }
                        }
                    }
                    if passed
                    else {
                        "upi": {
                            "tables": {
                                "upi_accounts": [
                                    {"upi_id": "aarav.mehta@mockupi", "balance_paise": 1_200_000}
                                ],
                                "upi_transactions": [],
                            }
                        }
                    }
                ),
            ),
            ws / "runs" / f"{stem}.state.json",
        )

    server, manager = create_dashboard_server(port=0, workspace=ws)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
    )
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Static asset delivery & traversal guard
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            assert "/assets/app.js" in resp.read().decode("utf-8")
        status_bad, _ = _http_json(f"{base}/assets/../web.py")
        assert status_bad == 400

        # 2. Cross-origin guard
        status_cors, _ = _http_json(
            f"{base}/api/health", headers={"Origin": "https://evil.example"}
        )
        assert status_cors == 403

        # 3. Malformed Content-Length returns clean 400 (does not crash worker)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/tasks/save", body="{}", headers={"Content-Length": "abc"})
        bad_len_resp = conn.getresponse()
        assert bad_len_resp.status == 400
        conn.close()

        # 4. Config exposes DEFAULT_MODEL_EXTRA_PARAMS and preserves on start_run defaults
        _, cfg = _http_json(f"{base}/api/config")
        assert cfg["model_extra_params"]["nvidia/nemotron-3.5-bolt-e4b"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }

        monkeypatch.setattr(
            "hinglish_bench.web.run_benchmark",
            lambda **kwargs: [],
        )
        status_start, started = _http_json(
            f"{base}/api/run",
            method="POST",
            payload={
                "dataset": "data/pilot/tasks.jsonl",
                "model_id": "nvidia:nvidia/nemotron-3.5-bolt-e4b",
                "lang": "both",
                "runs": 1,
                "model_extra_params_json": "{}",
            },
        )
        assert status_start == 202
        assert started["manifest"]["run_config"]["model_extra_params"][
            "nvidia/nemotron-3.5-bolt-e4b"
        ] == {"chat_template_kwargs": {"enable_thinking": False}}
        assert manager._thread is not None
        manager._thread.join(timeout=5)

        # 5. CLI root batch visible & scorable & reportable & CSV exports include new wait columns
        _, runs_list = _http_json(f"{base}/api/runs")
        assert any(r["run_id"] == "cli-root" for r in runs_list)

        _, score = _http_json(f"{base}/api/score?run_id=cli-root")
        assert len(score["runs"]) == 2
        with urllib.request.urlopen(
            f"{base}/api/export.csv?run_id=cli-root", timeout=5
        ) as csv_resp:
            csv_text = csv_resp.read().decode("utf-8")
            assert "retry_wait_seconds" in csv_text
            assert "pacing_wait_seconds" in csv_text
            assert "paused_seconds" in csv_text
            assert "failure_detail" in csv_text

        _, rep = _http_json(f"{base}/api/report?run_id=cli-root&dataset=data/pilot/tasks.jsonl")
        assert rep["models"][0]["model_id"] == "demo-model"
        _, mat = _http_json(f"{base}/api/compare-matrix?run_ids=cli-root")
        assert any(row["run_id"] == "cli-root" for row in mat["rows"])

        # 6. Trajectory wildcard rejection, diff computation, twin pairing, and triage save
        bad_traj_status, _ = _http_json(f"{base}/api/trajectory?name=*.jsonl")
        assert bad_traj_status == 400
        _, traj = _http_json(
            f"{base}/api/trajectory?run_id=cli-root&name=demo-model__pilot-upi-001__english__run0.jsonl"
        )
        assert traj["paired_twin_filename"] == "demo-model__pilot-upi-001__hinglish__run0.jsonl"
        assert traj["diff"]["failure_cause"] == "wrong_state"
        triage_status, triage = _http_json(
            f"{base}/api/trajectory/triage",
            method="POST",
            payload={
                "run_id": "cli-root",
                "filename": "demo-model__pilot-upi-001__english__run0.jsonl",
                "human_cause": "asked_instead_of_acting",
                "note": "Verified manually",
            },
        )
        assert triage_status == 200
        assert triage["note"] == "Verified manually"

        # 7. Authoring save preserves allow_extra_rows & review sync updates JSONL
        modified = dict(pilot_upi.model_dump(mode="json"))
        modified["allow_extra_rows"] = ["upi_transactions"]
        save_status, saved = _http_json(
            f"{base}/api/tasks/save",
            method="POST",
            payload={"task": modified, "source_dataset": "data/pilot/tasks.jsonl"},
        )
        assert save_status == 200
        saved_dataset = ws / saved["dataset"]
        saved_tasks = {t.id: t for t in load_tasks(saved_dataset)}
        assert len(saved_tasks) == len(tasks)  # Sibling tasks preserved!
        assert saved_tasks[pilot_upi.id].allow_extra_rows == ["upi_transactions"]

        rev_status, _ = _http_json(
            f"{base}/api/tasks/review",
            method="POST",
            payload={
                "task_id": pilot_upi.id,
                "dataset": saved["dataset"],
                "status": "approved",
                "reviewer_id": "independent-rev-99",
                "sync_to_dataset": True,
            },
        )
        assert rev_status == 200
        updated_tasks = {t.id: t for t in load_tasks(saved_dataset)}
        assert updated_tasks[pilot_upi.id].reviewer_id == "independent-rev-99"

        # 8. Gold replay preview returns suggested delta
        prev_status, prev = _http_json(
            f"{base}/api/tasks/replay-preview",
            method="POST",
            payload={"task": modified},
        )
        assert prev_status == 200
        assert prev["results"][0]["passed"] is True
        assert "upi" in prev["suggested_expected_state"]

        # 9. All frontend ES module assets load cleanly
        for rel_asset in (
            "/assets/styles.css",
            "/assets/app.js",
            "/assets/api.js",
            "/assets/state.js",
            "/assets/views/overview.js",
            "/assets/views/run.js",
            "/assets/views/results.js",
            "/assets/views/inspect.js",
            "/assets/views/tasks.js",
            "/assets/views/datasets.js",
            "/assets/views/settings.js",
        ):
            with urllib.request.urlopen(f"{base}{rel_asset}", timeout=5) as asset_resp:
                assert asset_resp.status == 200

        # 10. manager.close() wakes wait_for_snapshot_after immediately
        woke = threading.Event()

        def waiter() -> None:
            manager.wait_for_snapshot_after(manager.run_snapshot()["seq"], timeout=10.0)
            woke.set()

        wt = threading.Thread(target=waiter, daemon=True)
        wt.start()
        time.sleep(0.05)
        manager.close()
        wt.join(timeout=1.5)
        assert woke.is_set()
    finally:
        manager.close()
        server.shutdown()
        server.server_close()


def test_report_reviews_resolution_for_imports_and_cli_task_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `generate_report` review paths for `imports/`, inline reviewers, and `--task-ids`."""
    ws = _setup_workspace(tmp_path)
    monkeypatch.chdir(ws)
    imports_dir = ws / "data" / "authoring" / "imports"
    imports_dir.mkdir(parents=True, exist_ok=True)
    pilot_tasks = load_tasks(ws / "data" / "pilot" / "tasks.jsonl", skip_templates_in_pilot=True)
    subset = pilot_tasks[:2]
    # Mark task 1 as independently reviewed inline (different reviewer_id != annotator_id)
    subset[1] = subset[1].model_copy(update={"reviewer_id": "independent-alice"})
    imported_file = imports_dir / "batch.jsonl"
    imported_file.write_text(
        "\n".join(t.model_dump_json() for t in subset) + "\n", encoding="utf-8"
    )

    out_dir = ws / "runs_subset"
    ok_model = ScriptedChatModel(responses=[AIMessage(content="Done.")] * 4)
    monkeypatch.setenv("HINGLISH_BENCH_MAX_REQUESTS_PER_MINUTE", "0")
    monkeypatch.setattr("hinglish_bench.harness.runner.create_chat_model", lambda *_: ok_model)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--task-file",
            str(imported_file),
            "--model",
            "fake-model",
            "--runs",
            "1",
            "--lang",
            "hinglish",
            "--output-dir",
            str(out_dir),
            "--task-ids",
            subset[1].id,
        ],
    )
    assert res.exit_code == 0, res.output
    assert f"Starting task={subset[1].id}" in res.output
    assert f"Finished task={subset[1].id}" in res.output
    assert subset[0].id not in res.output

    rep = generate_report(out_dir, imported_file, seeds_dir=ws / "data" / "seeds")
    assert rep.independently_reviewed_task_count == 1
    assert rep.models[0].avg_steps_per_ok_run == 1.0
