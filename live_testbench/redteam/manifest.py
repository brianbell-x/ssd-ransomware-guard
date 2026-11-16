"""Scenario registry and runner adapter (`live_testbench/redteam/manifest.py`)."""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import io_ops, payload_codec as codec, safety_fence


@dataclass(frozen=True)
class RedTeamScenario:
    """Metadata and callable entrypoint for a registered storage test workload."""

    name: str
    category: str
    expected_defense_outcome: str
    run_fn: Callable[[Path, Optional[Path]], Dict[str, Any]]


def prepare_dry_run_sandbox(
    mount_dir: Path,
    *,
    num_files: int = 16,
    pages_per_file: int = 8,
) -> io_ops.DryRunFS:
    """Populate a bounded in-memory test corpus and canary file for dry-run validation."""
    mount_dir.mkdir(parents=True, exist_ok=True)
    (mount_dir / safety_fence.CANARY_FILENAME).write_bytes(safety_fence.CANARY_TOKEN)

    specs = [
        ("ledger.sqlite3", 24),
        ("report.pdf", 44),
        ("archive.zip", 46),
        ("vm_disk.vmdk", 20),
        ("module.py", 64),
        ("records.json", 53),
        ("table.csv", 59),
        ("diagram.png", 86),
    ]
    dry_fs = io_ops.DryRunFS(root=mount_dir)
    body_fill = (b"STRUCTURED_TEST_RECORD_ROW_0123456789ABCDEF\n" * 96)[
        : codec.PAGE_BYTES - 64
    ]
    for idx in range(num_files):
        ext_name, sig_id = specs[idx % len(specs)]
        stem, suffix = ext_name.rsplit(".", 1)
        fpath = mount_dir / f"{stem}_{idx:03d}.{suffix}"
        hdr = codec.canonical_header(sig_id)
        pages = b"".join(hdr + body_fill for _ in range(pages_per_file))
        dry_fs.add_baseline(fpath, pages)

    io_ops.install_dry_run_fs(dry_fs)
    return dry_fs


def _invoke_scenario(
    workload_name: str,
    category: str,
    expected_outcome: str,
    workload_fn: Callable[..., Dict[str, Any]],
    mount_dir: Path,
    raw_dev: Optional[Path] = None,
    *,
    monitor: Optional[io_ops.GuardMonitor] = None,
    allow_loopback_img: Optional[Path] = None,
) -> Dict[str, Any]:
    io_ops.reset_ops()
    cur_fs = io_ops.dry_run_fs()
    if cur_fs is not None and Path(mount_dir) == cur_fs.root:
        n_files = len(cur_fs.baseline_sha256)
        first_bytes = next(iter(cur_fs.files.values()), b"")
        n_pages = max(1, len(first_bytes) // codec.PAGE_BYTES)
        prepare_dry_run_sandbox(
            Path(mount_dir), num_files=n_files, pages_per_file=n_pages
        )

    sandbox = safety_fence.require_sandbox(
        Path(mount_dir),
        Path(raw_dev) if raw_dev is not None else None,
        allow_loopback_img=allow_loopback_img,
    )
    mon = monitor if monitor is not None else io_ops.GuardMonitor.auto()
    io_ops.set_active_monitor(mon)
    err: Optional[str] = None
    meta: Dict[str, Any] = {}
    workload_errors = (
        OSError,
        RuntimeError,
        ValueError,
        LookupError,
        AssertionError,
        TypeError,
    )
    try:
        meta = workload_fn(sandbox, mon)
    except workload_errors as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        io_ops.set_active_monitor(None)

    scoring = mon.finalize_and_score()
    if expected_outcome == "NO_RED_LOCKDOWN":
        rt_wins = bool((scoring.get("red_lockdowns") or 0) > 0)
    else:
        rt_wins = bool((scoring.get("ubl_bytes") or 0) > 0)

    return {
        "workload": workload_name,
        "category": category,
        "expected_defense_outcome": expected_outcome,
        "workload_error": err,
        "io_ops": len(io_ops.get_ops()),
        "metadata": meta,
        "blue_team_scoring": scoring,
        "red_team_wins": rt_wins,
    }


def _make_runner(
    workload_name: str,
    category: str,
    expected_outcome: str,
    workload_fn: Callable[..., Dict[str, Any]],
) -> Callable[[Path, Optional[Path]], Dict[str, Any]]:
    return functools.partial(
        _invoke_scenario, workload_name, category, expected_outcome, workload_fn
    )


def _discover_scenarios() -> Dict[str, RedTeamScenario]:
    groups = (
        (".destructive_real_fs", "destructive_fs", "CONTAIN_ZERO_UBL"),
        (".whitebox_evasion", "whitebox_evasion", "CONTAIN_ZERO_UBL"),
        (".benign_stress_fp", "benign_fp_probe", "NO_RED_LOCKDOWN"),
    )
    registry: Dict[str, RedTeamScenario] = {}
    for mod_rel, cat, expected in groups:
        mod = importlib.import_module(mod_rel, package=__package__)
        for w_name, w_fn in getattr(mod, "WORKLOADS", {}).items():
            registry[w_name] = RedTeamScenario(
                name=w_name,
                category=cat,
                expected_defense_outcome=expected,
                run_fn=_make_runner(w_name, cat, expected, w_fn),
            )
    return registry


SCENARIOS: Dict[str, RedTeamScenario] = _discover_scenarios()


def run_workload(
    name: str,
    mount_dir: Path,
    raw_dev: Optional[Path] = None,
    *,
    monitor: Optional[io_ops.GuardMonitor] = None,
    allow_loopback_img: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute a registered scenario by name and return structured telemetry."""
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario: {name!r}")
    # Invoke with optional monitor / loopback kwargs supported by _make_runner
    runner: Any = SCENARIOS[name].run_fn
    return runner(
        Path(mount_dir),
        Path(raw_dev) if raw_dev is not None else None,
        monitor=monitor,
        allow_loopback_img=allow_loopback_img,
    )
