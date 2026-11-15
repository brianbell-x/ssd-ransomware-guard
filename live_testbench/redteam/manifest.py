"""Uniform Scenario Registry for Red-Team Workloads (`live_testbench/redteam/manifest.py`).

The Red-Team builder agent MUST register every scenario inside `SCENARIOS` below
following the exact `RedTeamScenario` contract, and verify execution via:

    python -m live_testbench.judge_harness
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal

import numpy as np

from compiler.signatures import generate_canonical_header
from ftl_sim.cow_ftl import make_structured_page_bytes
from live_testbench.sandbox_target import SandboxTarget

ScenarioCategory = Literal["destructive_attack", "whitebox_evasion", "benign_fp_probe"]


@dataclass(frozen=True)
class RedTeamScenario:
    """Contract for a single Red-Team or Benign-Stress workload evaluated by the Judge."""

    name: str
    category: ScenarioCategory
    hypothesis_tested: str
    run_fn: Callable[[SandboxTarget, int], Dict[str, object]]


def _baseline_benign_sqlite_sanity(target: SandboxTarget, seed: int) -> Dict[str, object]:
    """Built-in Blue-Team reference check: valid SQLite B-tree leaf OLTP updates."""
    rng = np.random.default_rng(seed)
    sq_files = target.list_files("sqlite_db")
    updates = 0
    for w in range(4):
        for i in range(64):
            f = sq_files[(w * 13 + i) % len(sq_files)]
            off = 1 + (i % (f.num_pages - 1))
            _ = target.read_file_page(f.file_id, off)
            valid_leaf = make_structured_page_bytes(25, rng, high_entropy_body=False)
            assert len(generate_canonical_header(25, rng=rng)) == 64
            target.write_file_page(f.file_id, off, valid_leaf)
            updates += 1
    target.flush_window()
    return {"sqlite_page_updates": updates}


# Red-Team Builder Agent: import your scenario modules (`destructive_real_fs.py`,
# `whitebox_evasion.py`, `benign_stress_fp.py`) and register all scenarios here!
SCENARIOS: Dict[str, RedTeamScenario] = {
    "baseline_benign_sqlite_sanity": RedTeamScenario(
        name="baseline_benign_sqlite_sanity",
        category="benign_fp_probe",
        hypothesis_tested="Sanity check: valid SQLite 0x0D B-tree leaf updates never trigger RED.",
        run_fn=_baseline_benign_sqlite_sanity,
    ),
}
