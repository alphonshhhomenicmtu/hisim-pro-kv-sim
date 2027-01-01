"""Tests for Track 3.2 parity evaluator, trace normalizer, unified CLI, and offline demo."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from benchmarks.build_demo_dashboard import build_dashboard
from src.hisim_pro.cli import main as cli_main
from src.hisim_pro.engine import run_hisim_pro
from src.hisim_pro.parity import (
    classify_rubric_verdict,
    evaluate_parity_cell,
    evaluate_parity_matrix,
    normalize_agentic_trace,
)
from src.hisim_pro.schema import HiSimConfig, HiSimPolicy


def test_normalize_strips_server_observations_and_supports_aliases() -> None:
    rows = [
        {
            "request_id": "r1",
            "conversation_id": "s1",
            "turn_id": 0,
            "timestamp_ms": 0.0,
            "input_len": 32,
            "output_len": 4,
            "token_ids": list(range(32)),
            "output_token_ids": [100, 101, 102, 103],
            "cached_tokens": 0,
            "ttft_ms": 12.5,
        },
        {
            "request_id": "r2",
            "conversation_id": "s1",
            "turn_id": 1,
            "timestamp_ms": 50.0,
            "input_len": 48,
            "output_len": 0,
            "token_ids": list(range(32)) + [100, 101, 102, 103] + list(range(200, 212)),
            "cached_tokens": 32,
            "session_end": True,
        },
    ]
    bundle = normalize_agentic_trace(rows)
    assert len(bundle.records) == 2
    assert bundle.observed_cached_tokens == {"r1": 0, "r2": 32}
    assert "cached_tokens" in bundle.dropped_observation_fields
    assert "ttft_ms" in bundle.dropped_observation_fields
    # Ensure simulator records carry zero observed target fields.
    for rec in bundle.records:
        d = rec.to_dict()
        assert "cached_tokens" not in d
        assert "ttft_ms" not in d


def test_normalize_rejects_contradictory_records() -> None:
    with pytest.raises(ValueError, match="duplicate request_id"):
        normalize_agentic_trace(
            [
                {"request_id": "dup", "session_id": "s", "turn_index": 0, "arrival_ms": 0, "prompt_tokens": 16, "output_tokens": 0},
                {"request_id": "dup", "session_id": "s", "turn_index": 1, "arrival_ms": 10, "prompt_tokens": 16, "output_tokens": 0},
            ]
        )

    with pytest.raises(ValueError, match="session_end=True before final turn"):
        normalize_agentic_trace(
            [
                {"request_id": "a", "session_id": "s", "turn_index": 0, "arrival_ms": 0, "prompt_tokens": 16, "output_tokens": 0, "session_end": True},
                {"request_id": "b", "session_id": "s", "turn_index": 1, "arrival_ms": 10, "prompt_tokens": 16, "output_tokens": 0},
            ]
        )

    with pytest.raises(ValueError, match="exceeds prompt_tokens"):
        normalize_agentic_trace(
            [
                {"request_id": "bad", "session_id": "s", "turn_index": 0, "arrival_ms": 0, "prompt_tokens": 16, "output_tokens": 0, "cached_tokens": 32},
            ]
        )


def test_parity_rubric_verdicts_and_zero_double_count() -> None:
    assert classify_rubric_verdict(0.5, 1.2) == "EXCELLENT"
    assert classify_rubric_verdict(1.5, 4.9) == "PASS"
    assert classify_rubric_verdict(0.8, 5.1) == "FAIL"
    assert classify_rubric_verdict(2.1, 3.0) == "FAIL"

    bundle = normalize_agentic_trace(
        [
            {
                "request_id": "t0",
                "session_id": "s1",
                "turn_index": 0,
                "arrival_ms": 0.0,
                "prompt_tokens": 24,
                "output_tokens": 9,
                "token_ids": list(range(24)),
                "output_token_ids": list(range(24, 33)),
                "cached_tokens": 0,
            },
            {
                "request_id": "t1",
                "session_id": "s1",
                "turn_index": 1,
                "arrival_ms": 100.0,
                "prompt_tokens": 35,
                "output_tokens": 0,
                "token_ids": list(range(35)),
                "cached_tokens": 32,
                "session_end": True,
            },
        ]
    )
    configs = [
        HiSimConfig(l1_capacity_blocks=16, policy=pol)
        for pol in (HiSimPolicy.LRU, HiSimPolicy.SLRU, HiSimPolicy.TLRU, HiSimPolicy.PRIORITY)
    ]
    report = evaluate_parity_matrix(bundle, configs, metric_mode="l1")
    assert report.verdict == "EXCELLENT"
    assert report.mae_pp == 0.0
    assert report.max_abs_error_pp == 0.0
    assert len(report.cells) == 4
    for cell in report.cells:
        assert cell.matched_requests == 2
        assert cell.sim_cached_tokens == 32
        assert cell.total_prompt_tokens == 59


def test_cli_run_and_parity_manifest(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    rows = [
        {
            "request_id": "r0",
            "session_id": "s0",
            "turn_index": 0,
            "arrival_ms": 0.0,
            "prompt_tokens": 32,
            "output_tokens": 0,
            "token_ids": list(range(32)),
            "cached_tokens": 0,
        },
        {
            "request_id": "r1",
            "session_id": "s0",
            "turn_index": 1,
            "arrival_ms": 40.0,
            "prompt_tokens": 48,
            "output_tokens": 0,
            "token_ids": list(range(48)),
            "cached_tokens": 32,
            "session_end": True,
        },
    ]
    trace_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    rc = cli_main(
        [
            "run",
            "--trace",
            str(trace_file),
            "--policies",
            "lru,tlru,s3_radix",
            "--l1",
            "32",
            "--json-out",
            str(manifest_path),
        ]
    )
    assert rc == 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "hisim-pro-manifest-v1"
    assert len(manifest["runs"]) == 3
    assert len(manifest["manifest_sha256"]) == 64

    parity_path = tmp_path / "parity.json"
    rc2 = cli_main(
        [
            "parity",
            "--trace",
            str(trace_file),
            "--policies",
            "lru,slru,tlru,priority",
            "--l1-caps",
            "16,32",
            "--json-out",
            str(parity_path),
        ]
    )
    assert rc2 == 0
    par = json.loads(parity_path.read_text(encoding="utf-8"))
    assert par["verdict"] == "EXCELLENT"
    assert len(par["cells"]) == 8


def test_dashboard_builder_is_offline_self_contained(tmp_path: Path) -> None:
    report_path = Path(__file__).resolve().parent.parent / "benchmarks" / "hisim_pro_v030_6regime_report_20261223.json"
    out_html = tmp_path / "dash.html"
    build_dashboard(report_path, out_html)
    html_text = out_html.read_text(encoding="utf-8")
    assert "HiSim-Pro" in html_text
    assert "high_concurrency_chat" in html_text
    assert "https://" not in html_text
    assert "http://" not in html_text
