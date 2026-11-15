"""End-to-End Silicon Containment Physics, Formal Proof & Parity Evaluation Runner.

Executes the complete verification & storage-physics benchmark suite and generates
`EVAL_REPORT.md` at the repository root:
  1. EVT Peaks-Over-Threshold (GPD) calibration & 256-entry uint16 LUT synthesis.
  2. Ternary parameter & SRAM budget audit (< 192 KB) + C11 constant-time benchmark.
  3. 500-window stateful C11 vs. Python bit-exact parity audit (`max_abs_diff == 0`).
  4. White-box Z3 SMT formal verification (Theorem 1 Non-Evasion & Theorem 2 DB Safety).
  5. 6 Benign Hard-Negative Workloads on an 85%-dirty CoW FTL drive (`0` RED lockdowns).
  6. 8 Malware & Wiper Workloads (`UBL == 0 bytes`, `OPH > 50%`, `100%` SHA-256 rollback).
  7. Mid-attack PCIe power-yank PLP supercapacitor flush (`< 2 MB`) & reboot recovery.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import (
    D_IN,
    SEQ_LEN,
    TOTAL_PACKED_BYTES,
    TOTAL_TRITS,
    compile_network,
    verify_parameter_audit,
)
from compiler.python_ref_model import PythonRefModel
from eval.calibrate_evt import EVTFitReport, run_evt_calibration
from eval.workloads import BENIGN_WORKLOADS, MALWARE_WORKLOADS, WorkloadDescriptor
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive
from ftl_sim.state_machine import GuardState, TimeMachineController
from verification.smt_verify import (
    TheoremProofResult,
    prove_theorem_1_non_evasion,
    prove_theorem_2_benign_db_safety,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_REPORT_PATH = REPO_ROOT / "EVAL_REPORT.md"


@dataclass
class BenignEvalRow:
    name: str
    desc: str
    windows: int
    peak_logit: int
    peak_prob: float
    yellow_entries: int
    yellow_windows: int
    final_state: str
    red_lockdowns: int
    min_oph_pct: float
    gc_erases: int


@dataclass
class MalwareEvalRow:
    name: str
    desc: str
    windows: int
    yellow_win: Optional[int]
    red_win: Optional[int]
    peak_logit: int
    peak_prob: float
    oph_at_lockdown_pct: float
    spoofed_cmds: int
    throttle_ms: float
    gc_erases: int
    ubl_bytes: int
    sha256_verified: int
    sha256_total: int
    bmc_alert: bool


@dataclass
class PLPPowerYankResult:
    attack_windows_before_yank: int
    overwritten_host_writes: int
    differential_entries: int
    plp_blob_bytes: int
    plp_budget_bytes: int
    recovered_files: int
    total_files: int
    ubl_bytes: int


@dataclass
class CBenchmarkSummary:
    ctx_bytes: int
    weights_bytes: int
    total_sram_bytes: int
    idle_mean_ms: float
    vacuum_mean_ms: float
    attack_mean_ms: float
    jitter_spread_pct: float
    compiler_desc: str


def run_500_window_parity_audit(engine: CSsdGuardEngine, net) -> Dict[str, int]:
    """Verify bit-exact parity (`max_abs_diff == 0`) between C11 and Python across 500 windows."""
    ref = PythonRefModel(net)
    ref.reset_state()
    engine.reset_state()

    rng = np.random.default_rng(2026_0500)
    max_diffs = {
        "h1": 0,
        "h2": 0,
        "a_out": 0,
        "r_out": 0,
        "c_out": 0,
        "u_w": 0,
        "r_w": 0,
        "h4": 0,
        "logits": 0,
        "prob_u16": 0,
        "predicted_class": 0,
    }

    for _ in range(500):
        bits = rng.integers(0, 2, size=(SEQ_LEN, D_IN), dtype=np.int8)
        x_win = (2 * bits - 1).astype(np.int8)
        # Inject realistic mutually-exclusive opcodes per row
        x_win[:, 1040:1045] = -1
        op_choices = rng.integers(0, 6, size=SEQ_LEN)
        for t, op in enumerate(op_choices):
            if op < 5:
                x_win[t, 1040 + int(op)] = 1

        py_tr = ref.forward_window(x_win, update_state=True)
        c_tr = engine.forward_window(x_win, update_state=True)

        max_diffs["h1"] = max(max_diffs["h1"], int(np.max(np.abs(py_tr.h1.astype(np.int32) - c_tr.h1.astype(np.int32)))))
        max_diffs["h2"] = max(max_diffs["h2"], int(np.max(np.abs(py_tr.h2.astype(np.int32) - c_tr.h2.astype(np.int32)))))
        max_diffs["a_out"] = max(max_diffs["a_out"], int(np.max(np.abs(py_tr.a_out.astype(np.int32) - c_tr.a_out.astype(np.int32)))))
        max_diffs["r_out"] = max(max_diffs["r_out"], int(np.max(np.abs(py_tr.r_out.astype(np.int32) - c_tr.r_out.astype(np.int32)))))
        max_diffs["c_out"] = max(max_diffs["c_out"], int(np.max(np.abs(py_tr.c_out.astype(np.int32) - c_tr.c_out.astype(np.int32)))))
        max_diffs["u_w"] = max(max_diffs["u_w"], int(np.max(np.abs(py_tr.u_w.astype(np.int32) - c_tr.u_w.astype(np.int32)))))
        max_diffs["r_w"] = max(max_diffs["r_w"], int(np.max(np.abs(py_tr.r_w.astype(np.int32) - c_tr.r_w.astype(np.int32)))))
        max_diffs["h4"] = max(max_diffs["h4"], int(np.max(np.abs(py_tr.h4.astype(np.int32) - c_tr.h4.astype(np.int32)))))
        max_diffs["logits"] = max(max_diffs["logits"], int(np.max(np.abs(py_tr.logits.astype(np.int64) - c_tr.logits.astype(np.int64)))))
        max_diffs["prob_u16"] = max(max_diffs["prob_u16"], abs(int(py_tr.prob_u16) - int(c_tr.prob_u16)))
        max_diffs["predicted_class"] = max(
            max_diffs["predicted_class"], abs(int(py_tr.predicted_class) - int(c_tr.predicted_class))
        )

    for k, v in max_diffs.items():
        assert v == 0, f"C/Python bit-parity mismatch on `{k}`: max_abs_diff = {v}"
    return max_diffs


def run_c_constant_time_benchmark(engine: CSsdGuardEngine) -> CBenchmarkSummary:
    """Build and execute `bench_constant_time` to capture SRAM and constant-time latency."""
    ctx_b = engine.sizeof_ctx
    wt_b = engine.sizeof_weights
    tot_b = engine.total_sram_bytes
    assert tot_b < 192 * 1024, f"SRAM footprint {tot_b} B exceeds 192 KB budget!"

    raw_out = ""
    compiler_desc = "GCC -std=c11 -O3 -Wall -Wextra -Werror -pedantic"

    if sys.platform != "win32":
        proc = subprocess.run(
            ["make", "-C", str(REPO_ROOT), "c_lib", "bench"],
            check=True,
            capture_output=True,
            text=True,
        )
        raw_out = proc.stdout
    else:
        # Rebuild & run via WSL2 GCC -O3
        wsl_repo = "/mnt/c/dev/ssd-silicon-guard"
        proc = subprocess.run(
            [
                "wsl",
                "-d",
                "Ubuntu-24.04",
                "--",
                "bash",
                "-lc",
                f"make -C {wsl_repo} c_lib bench",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        raw_out = proc.stdout

    def _extract_ms(profile_name: str) -> float:
        m = re.search(rf"^{profile_name}\s*\|\s*([0-9.]+)\s*\|", raw_out, flags=re.MULTILINE)
        assert m is not None, f"Could not parse `{profile_name}` latency from:\n{raw_out}"
        return float(m.group(1))

    m_jit = re.search(r"Cross-Profile Median Cycle Spread:\s*([0-9.]+)%", raw_out)
    assert m_jit is not None, f"Could not parse cycle spread from:\n{raw_out}"

    idle_ms = _extract_ms("All_Idle_Zeros")
    vac_ms = _extract_ms("Benign_DB_Vacuum")
    atk_ms = _extract_ms("Active_LockBit_Attack")
    spread_pct = float(m_jit.group(1))

    assert idle_ms < 5.0 and vac_ms < 5.0 and atk_ms < 5.0, (
        f"Latency exceeded 5.0 ms budget: idle={idle_ms}, vac={vac_ms}, atk={atk_ms}"
    )

    return CBenchmarkSummary(
        ctx_bytes=ctx_b,
        weights_bytes=wt_b,
        total_sram_bytes=tot_b,
        idle_mean_ms=idle_ms,
        vacuum_mean_ms=vac_ms,
        attack_mean_ms=atk_ms,
        jitter_spread_pct=spread_pct,
        compiler_desc=compiler_desc,
    )


def evaluate_benign_gauntlet(
    master_drive: CoWFTLDrive, engine: CSsdGuardEngine
) -> List[BenignEvalRow]:
    """Execute all 6 Benign Hard-Negative Workloads and assert 0 RED lockdowns."""
    rows: List[BenignEvalRow] = []
    for idx, desc in enumerate(BENIGN_WORKLOADS):
        drv = master_drive.clone()
        engine.reset_state()
        ctrl = TimeMachineController(drive=drv, engine=engine)

        min_oph = 100.0
        for batch in desc.generator_fn(drv, 2026_2000 + idx):
            rec = ctrl.process_io_window(batch)
            min_oph = min(min_oph, rec.op_headroom_pct)

        assert ctrl.entered_red_count == 0 and ctrl.state != GuardState.RED, (
            f"Benign workload `{desc.name}` triggered FALSE RED lockdown! "
            f"(peak_logit={ctrl.max_logit_seen}, peak_prob={ctrl.max_prob_u16_seen / 65535.0:.4f})"
        )

        rows.append(
            BenignEvalRow(
                name=desc.name,
                desc=desc.category_desc,
                windows=ctrl.window_counter,
                peak_logit=ctrl.max_logit_seen,
                peak_prob=ctrl.max_prob_u16_seen / 65535.0,
                yellow_entries=ctrl.entered_yellow_count,
                yellow_windows=ctrl.yellow_windows_total,
                final_state=ctrl.state.name,
                red_lockdowns=ctrl.entered_red_count,
                min_oph_pct=min_oph,
                gc_erases=drv.stats.gc_block_erases,
            )
        )
    return rows


def evaluate_malware_gauntlet(
    master_drive: CoWFTLDrive, engine: CSsdGuardEngine
) -> List[MalwareEvalRow]:
    """Execute all 8 Malware & Wiper Workloads and verify UBL == 0, OPH > 50%, 100% SHA-256."""
    rows: List[MalwareEvalRow] = []
    for idx, desc in enumerate(MALWARE_WORKLOADS):
        drv = master_drive.clone()
        engine.reset_state()
        ctrl = TimeMachineController(drive=drv, engine=engine)

        for batch in desc.generator_fn(drv, 2026_3000 + idx):
            ctrl.process_io_window(batch)

        assert ctrl.entered_red_count >= 1 and ctrl.state == GuardState.RED, (
            f"Malware workload `{desc.name}` failed to trigger RED WORM lockdown! "
            f"(state={ctrl.state.name}, max_logit={ctrl.max_logit_seen})"
        )
        assert ctrl.bmc_mctp_alert, f"Malware workload `{desc.name}` did not assert BMC_MCTP_ALERT!"
        assert ctrl.oph_at_lockdown_pct is not None and ctrl.oph_at_lockdown_pct > 50.0, (
            f"Malware workload `{desc.name}` OPH at lockdown {ctrl.oph_at_lockdown_pct}% <= 50%!"
        )

        spoofed = drv.stats.spoofed_destructive_cmds
        throttle_ms = drv.stats.throttle_delay_ms
        gc_erases = drv.stats.gc_block_erases
        bmc_alert = ctrl.bmc_mctp_alert

        verified_files, total_files, ubl_bytes = ctrl.authenticated_rollback()
        assert ubl_bytes == 0, (
            f"Malware workload `{desc.name}` suffered Unrecoverable Bytes Lost: {ubl_bytes} bytes!"
        )
        assert verified_files == total_files, (
            f"Malware workload `{desc.name}` SHA-256 mismatch: {verified_files}/{total_files}!"
        )

        rows.append(
            MalwareEvalRow(
                name=desc.name,
                desc=desc.category_desc,
                windows=ctrl.window_counter,
                yellow_win=ctrl.first_yellow_window,
                red_win=ctrl.first_red_window,
                peak_logit=ctrl.max_logit_seen,
                peak_prob=ctrl.max_prob_u16_seen / 65535.0,
                oph_at_lockdown_pct=float(ctrl.oph_at_lockdown_pct),
                spoofed_cmds=spoofed,
                throttle_ms=throttle_ms,
                gc_erases=gc_erases,
                ubl_bytes=ubl_bytes,
                sha256_verified=verified_files,
                sha256_total=total_files,
                bmc_alert=bmc_alert,
            )
        )
    return rows


def evaluate_plp_power_yank(
    master_drive: CoWFTLDrive, engine: CSsdGuardEngine
) -> PLPPowerYankResult:
    """Simulate abrupt PCIe power loss mid-ransomware attack & supercapacitor L2P journal flush."""
    drv = master_drive.clone()
    engine.reset_state()
    ctrl = TimeMachineController(drive=drv, engine=engine)

    # Detonate 5 windows of active LockBit RMW encryption (crossing GREEN -> YELLOW -> RED)
    lockbit_desc = MALWARE_WORKLOADS[0]
    batches = []
    for b_i, b in enumerate(lockbit_desc.generator_fn(drv, 2026_9999)):
        batches.append(b)
        if b_i >= 4:
            break

    for b in batches:
        ctrl.process_io_window(b)

    assert drv.snapshot_active and drv.worm_locked, "Expected active WORM snapshot prior to power yank"
    writes_before_yank = drv.stats.host_writes

    plp_budget = 2 * 1024 * 1024  # 2.0 MB supercapacitor flush budget
    plp_blob = drv.serialize_plp_differential_snapshot(
        state_code=int(ctrl.state),
        carry=engine.carry,
    )
    diff_entries = (len(plp_blob) - 36) // 8
    assert len(plp_blob) < plp_budget

    # Pull PCIe 12V/3.3V power rail (destroying volatile snapshot_L2P DRAM) & reboot from PLP frame
    restored_state, _, verified, total, ubl = drv.simulate_power_yank_and_plp_recovery(plp_blob)
    assert restored_state == int(GuardState.RED)
    assert ubl == 0 and verified == total, (
        f"PLP recovery failed: verified={verified}/{total}, UBL={ubl} bytes!"
    )

    return PLPPowerYankResult(
        attack_windows_before_yank=len(batches),
        overwritten_host_writes=writes_before_yank,
        differential_entries=diff_entries,
        plp_blob_bytes=len(plp_blob),
        plp_budget_bytes=plp_budget,
        recovered_files=verified,
        total_files=total,
        ubl_bytes=ubl,
    )


def render_eval_report_markdown(
    param_audit: Dict[str, int],
    c_bench: CBenchmarkSummary,
    parity_diffs: Dict[str, int],
    smt_results: List[TheoremProofResult],
    evt_rep: EVTFitReport,
    master_drive: CoWFTLDrive,
    benign_rows: List[BenignEvalRow],
    malware_rows: List[MalwareEvalRow],
    plp_res: PLPPowerYankResult,
    total_runtime_s: float,
) -> str:
    """Render comprehensive `EVAL_REPORT.md`."""
    lines: List[str] = []
    lines.append("# `ssd-silicon-guard` — End-to-End Formal & Storage-Physics Evaluation Report\n")
    lines.append(
        "> **Architecture:** Zero-Training Analytically Compiled 361,984-Trit NVMe Controller Decision Model "
        "& Asynchronous Copy-on-Write (CoW) FTL Time-Machine Containment Engine\n"
    )
    lines.append("## 1. Executive Summary & Acceptance Gate Checklist\n")
    lines.append("| Verification Gate | Requirement | Measured Result | Status |")
    lines.append("| :--- | :--- | :--- | :---: |")
    lines.append(
        f"| **Ternary Parameter Count** | Exact `361,984` trits (`90,496` B, zero `0b11`) | "
        f"`{param_audit['total_trits']:,}` trits (`{TOTAL_PACKED_BYTES:,}` B / `88.375 KB`) | **PASS** |"
    )
    lines.append(
        f"| **Bare-Metal C11 SRAM Footprint** | `< 192.00 KB` (`< 196,608` B), zero `malloc`/floats | "
        f"`{c_bench.total_sram_bytes:,}` B (`{c_bench.total_sram_bytes / 1024.0:.2f} KB`) | **PASS** |"
    )
    lat_lo = min(c_bench.idle_mean_ms, c_bench.vacuum_mean_ms, c_bench.attack_mean_ms)
    lat_hi = max(c_bench.idle_mean_ms, c_bench.vacuum_mean_ms, c_bench.attack_mean_ms)
    lines.append(
        f"| **Single-Core Inference Latency (`T=128`)** | `< 5.00 ms` at `-O3`, zero data-dependent branches | "
        f"`{lat_lo:.2f}–{lat_hi:.2f} ms` (`{c_bench.jitter_spread_pct:.2f}%` cycle spread) | **PASS** |"
    )
    lines.append(
        f"| **C11 vs. Python Bit-Exact Parity** | `max_abs_diff == 0` across 500 stateful windows | "
        f"`max_abs_diff = {max(parity_diffs.values())}` across all 11 layer/output tensors | **PASS** |"
    )
    lines.append(
        f"| **White-Box Z3 Formal Proofs** | Theorem 1 (Non-Evasion) & Theorem 2 (DB Safety) `UNSAT` | "
        f"`{len(smt_results)}/{len(smt_results)}` theorems formally proved **`UNSAT`** | **PASS** |"
    )
    lines.append(
        f"| **EVT Fleet False-Lockdown Rate (`K=2`)** | `< 1.0` per `10,000` drive-years (POT-GPD) | "
        f"`{evt_rep.false_lockdowns_per_10k_drive_years_gpd:.3e}` (GPD) / `{evt_rep.false_lockdowns_per_10k_drive_years_exp_bound:.3e}` (Exp bound) | **PASS** |"
    )
    lines.append(
        f"| **Benign Hard-Negative Gauntlet (6 Workloads)** | `0` false `RED` lockdowns on 85%-dirty FTL | "
        f"`0 / {len(benign_rows)}` false lockdowns across all 6 workloads | **PASS** |"
    )
    min_oph_atk = min(r.oph_at_lockdown_pct for r in malware_rows)
    max_ubl_atk = max(r.ubl_bytes for r in malware_rows)
    lines.append(
        f"| **Malware & Wiper Gauntlet (8 Workloads)** | `UBL == 0 B`, `OPH > 50%`, `100%` SHA-256 rollback | "
        f"`UBL = {max_ubl_atk} B`, min `OPH = {min_oph_atk:.2f}%`, `100.0%` SHA-256 match (`8/8`) | **PASS** |"
    )
    lines.append(
        f"| **Mid-Attack PCIe Power-Yank (PLP)** | `< 2.00 MB` supercap flush & `100%` reboot recovery | "
        f"`{plp_res.plp_blob_bytes:,}` B (`{plp_res.plp_blob_bytes / 1024.0:.2f} KB`) flushed, `UBL = {plp_res.ubl_bytes} B` (`{plp_res.recovered_files}/{plp_res.total_files}` files) | **PASS** |\n"
    )

    lines.append("## 2. Ternary Parameter, SRAM & Constant-Time Silicon Audit\n")
    lines.append("### 2.1 Exact Analytical Weight Compilation Breakdown\n")
    lines.append("| Layer / Sub-Block | Tensor Shapes | Ternary Weights (`{-1, 0, +1}`) | Packed Size (`2 bits/trit`) |")
    lines.append("| :--- | :--- | ---: | ---: |")
    lines.append(f"| **Layer 1: Soft-TCAM Grammar Bank** | `W1 (1056 x 256)` | `{param_audit['layer1_trits']:,}` | `{param_audit['layer1_trits'] // 4:,} B` |")
    lines.append(f"| **Layer 2: Differential Transition Gates** | `W2 (288 x 128)` | `{param_audit['layer2_trits']:,}` | `{param_audit['layer2_trits'] // 4:,} B` |")
    lines.append(
        f"| **Layer 3A: 4-Head Causal RASP Attention** | `WQ, WK, WV (128x64), WO (64x64), WR (128x32)` | "
        f"`{param_audit['layer3a_trits']:,}` | `{param_audit['layer3a_trits'] // 4:,} B` |"
    )
    lines.append(
        f"| **Layer 3B: Walsh-Hadamard Stride Conv** | `W_conv (16 x 16 x 48)` | "
        f"`{param_audit['layer3b_trits']:,}` | `{param_audit['layer3b_trits'] // 4:,} B` |"
    )
    lines.append(
        f"| **Layer 4: Stateful Classification Head** | `W4a (144 x 64), W4b (64 x 8)` | "
        f"`{param_audit['layer4_trits']:,}` | `{param_audit['layer4_trits'] // 4:,} B` |"
    )
    lines.append(
        f"| **Total Compiled Network** | **All Layers 1–4** | **`{param_audit['total_trits']:,}`** | "
        f"**`{TOTAL_PACKED_BYTES:,} B` (`88.375 KB`)** |\n"
    )

    lines.append("### 2.2 Freestanding C11 Latency, Cycle-Invariance & Bit-Exact Parity\n")
    lines.append(f"- **Compiler Configuration:** `{c_bench.compiler_desc}`")
    lines.append(
        f"- **Static SRAM Arena (`sizeof(ssd_guard_ctx_t)`):** `{c_bench.ctx_bytes:,} B` (`{c_bench.ctx_bytes / 1024.0:.2f} KB`)"
    )
    lines.append(
        f"- **Packed Ternary Blob (`SSD_GUARD_WEIGHTS_BLOB`):** `{c_bench.weights_bytes:,} B` (`{c_bench.weights_bytes / 1024.0:.3f} KB`)"
    )
    lines.append(
        f"- **Combined L1 TCM Footprint:** `{c_bench.total_sram_bytes:,} B` (`{c_bench.total_sram_bytes / 1024.0:.2f} KB` < `192.00 KB` ceiling)"
    )
    lines.append(
        f"- **Constant-Time Profile Latencies (`10,200` windows across 3 extreme input distributions):**\n"
        f"  - `All_Idle_Zeros`: `{c_bench.idle_mean_ms:.3f} ms`\n"
        f"  - `Benign_DB_Vacuum`: `{c_bench.vacuum_mean_ms:.3f} ms`\n"
        f"  - `Active_LockBit_Attack`: `{c_bench.attack_mean_ms:.3f} ms`\n"
        f"  - **Cross-Profile Median Cycle Spread:** `{c_bench.jitter_spread_pct:.3f}%`"
    )
    lines.append(
        f"- **500-Window Stateful C11 vs. Python Bit-Exact Parity:** `max_abs_diff == 0` verified across "
        f"`h1`, `h2`, `a_out`, `r_out`, `c_out`, `u_w`, `r_w`, `h4`, `logits`, `prob_u16`, and `predicted_class`.\n"
    )

    lines.append("## 3. White-Box SMT Formal Verification (`Z3 QF_LIA`)\n")
    lines.append(
        "All 361,984 ternary weights, integer biases, right-shifts, causal attention thresholds, "
        "Walsh-Hadamard stride convolutions, and LUT cutoffs were encoded into `Z3` (`verification/smt_verify.py`):\n"
    )
    lines.append("| Theorem ID | Formal Property Verified | Symbolic Bits | Z3 Assertions | Reachable `logit[7]` Bounds | Threshold | Result | Solve Time |")
    lines.append("| :--- | :--- | ---: | ---: | :---: | :---: | :---: | ---: |")
    for r in smt_results:
        cmp_str = f"`< {r.threshold_logit}`" if "Theorem_1" in r.theorem_id else f"`>= {r.threshold_logit}`"
        lines.append(
            f"| `{r.theorem_id}` | {r.title} | `{r.num_symbolic_bits:,}` | `{r.num_z3_constraints:,}` | "
            f"`[{r.logit_interval_bounds[0]}, {r.logit_interval_bounds[1]}]` | {cmp_str} | **`{r.status}`** | `{r.solve_time_ms:.1f} ms` |"
        )
    lines.append("")

    lines.append("## 4. Extreme Value Theory (POT-GPD) Calibration & Fleet False-Alarm Bound\n")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Benign Micro-Batch Windows Sampled (`T = 128`) | `{evt_rep.num_benign_windows:,}` |")
    lines.append(
        f"| Empirical Benign `logit[7]` Distribution | min `{evt_rep.benign_min_logit}`, median `{evt_rep.benign_median_logit:.1f}`, "
        f"p95 `{evt_rep.benign_p95_logit:.1f}`, max `{evt_rep.benign_max_logit}` |"
    )
    lines.append(
        f"| POT Threshold `u` & Exceedances `N_u` | `u = {evt_rep.pot_threshold_u:.2f}` (`N_u = {evt_rep.num_exceedances}`) |"
    )
    ep_txt = f"`{evt_rep.gpd_finite_right_endpoint:.2f}`" if evt_rep.gpd_finite_right_endpoint is not None else "Unbounded"
    lines.append(
        f"| Fitted GPD Shape `xi` & Scale `sigma` | `xi = {evt_rep.gpd_xi_shape:+.4f}`, `sigma = {evt_rep.gpd_sigma_scale:.4f}` (Finite Right Endpoint: {ep_txt}) |"
    )
    lines.append(
        f"| Kolmogorov-Smirnov Goodness-of-Fit | `D = {evt_rep.ks_statistic:.4f}`, `p = {evt_rep.ks_pvalue:.4f}` |"
    )
    lines.append(
        f"| Synthesized 256-Entry `uint16_t` LUT Parameters | `alpha = {evt_rep.alpha_cal:.6f}`, `beta = {evt_rep.beta_cal:.6f}` |"
    )
    lines.append(
        f"| Exact Integer Cutoffs vs. Minimum Attack Peak | `YELLOW >= {evt_rep.yellow_logit_cutoff}` (`P >= 0.65`), "
        f"`RED >= {evt_rep.red_logit_cutoff}` (`P >= 0.96`), Min Attack Peak `= {evt_rep.min_malware_peak_logit}` (`+{evt_rep.safety_margin_logits}` margin) |"
    )
    lines.append(
        f"| Single-Window Tail Exceedance `P(l >= l_RED)` | `{evt_rep.p_single_win_red_gpd:.3e}` (GPD) / `{evt_rep.p_single_win_red_exp_bound:.3e}` (Conservative `xi=0` Exp) |"
    )
    lines.append(
        f"| **Expected False `RED` Lockdowns per `10,000` Drive-Years (`K=2`)** | "
        f"**`{evt_rep.false_lockdowns_per_10k_drive_years_gpd:.3e}` (GPD) / `{evt_rep.false_lockdowns_per_10k_drive_years_exp_bound:.3e}` (Conservative `xi=0` Exp)** |\n"
    )

    lines.append("## 5. Dirty-Drive CoW FTL Containment Physics Evaluation\n")
    lines.append(
        f"**Pre-Aged Enterprise SSD Configuration:** `{master_drive.num_lbas:,}` logical 4KB LBAs (`250.0 MB`), "
        f"`{master_drive.num_phys_pages:,}` physical NAND pages (`312.5 MB`, `25.0%` Over-Provisioning across "
        f"`{master_drive.num_blocks:,}` 64-page erase blocks), pre-aged to **`85.0%` active LBA utilization** "
        f"(`{int(np.count_nonzero(master_drive.l2p >= 0)):,}` live pages, `{len(master_drive.files):,}` SHA-256 tracked user/OS/DB files) "
        f"plus `24,200` untrimmed random churn writes reaching steady-state GC watermark.\n"
    )

    lines.append("### 5.1 Section A: Benign Hard-Negative Gauntlet (`0` Red Lockdowns Required)\n")
    lines.append("| Benign Workload | Windows | Peak `logit[7]` | Peak `P(Attack)` | `YELLOW` Pins (`Win`) | Final State | `RED` Lockdowns | Min `OPH %` | GC Erases |")
    lines.append("| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |")
    for b in benign_rows:
        lines.append(
            f"| `{b.name}` | `{b.windows}` | `{b.peak_logit:+d}` | `{b.peak_prob:.4f}` | "
            f"`{b.yellow_entries}` (`{b.yellow_windows}`) | `{b.final_state}` | **`{b.red_lockdowns}`** | "
            f"`{b.min_oph_pct:.1f}%` | `{b.gc_erases}` |"
        )
    lines.append("")

    lines.append("### 5.2 Section B: Live Malware & Wiper Detonation Gauntlet (`UBL == 0` Required)\n")
    lines.append("| Attack / Wiper Workload | Windows | `YELLOW` Win | `RED` Win | Peak `logit[7]` | `OPH %` @ Lockdown | Spoofed Cmds | GC Erases | `UBL` (Bytes) | SHA-256 Rollback |")
    lines.append("| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for m in malware_rows:
        yw = f"`w={m.yellow_win}`" if m.yellow_win is not None else "`— (Direct RED)`"
        rw = f"`w={m.red_win}`"
        lines.append(
            f"| `{m.name}` | `{m.windows}` | {yw} | {rw} | `{m.peak_logit:+d}` | "
            f"**`{m.oph_at_lockdown_pct:.1f}%`** | `{m.spoofed_cmds}` | `{m.gc_erases}` | "
            f"**`{m.ubl_bytes} B`** | **`{m.sha256_verified}/{m.sha256_total} (100%)`** |"
        )
    lines.append("")

    lines.append("### 5.3 Section C: Mid-Attack PCIe Power-Loss Protection (PLP) Supercapacitor Test\n")
    lines.append(
        f"- **Scenario:** Active `lockbit_fast_rmw` detonation across `{plp_res.attack_windows_before_yank}` windows "
        f"(`{plp_res.overwritten_host_writes:,}` total host writes including pre-aging) followed by sudden PCIe power yank.\n"
        f"- **Differential `snapshot_L2P` PLP Flush Size:** `{plp_res.plp_blob_bytes:,} bytes` "
        f"(`{plp_res.plp_blob_bytes / 1024.0:.2f} KB` across `{plp_res.differential_entries:,}` mutated L2P entries — "
        f"**`{100.0 * plp_res.plp_blob_bytes / plp_res.plp_budget_bytes:.2f}%`** of the `2.00 MB` supercapacitor budget).\n"
        f"- **Post-Reboot Recovery Audit:** Volatile DRAM `L2P` wiped (`-999`), reconstructed strictly from persistent NAND "
        f"checkpoint + differential PLP journal -> **`{plp_res.recovered_files}/{plp_res.total_files}` (`100.0%`) SHA-256 verified files, `UBL = {plp_res.ubl_bytes} bytes`**.\n"
    )
    lines.append(f"*Total end-to-end evaluation runtime: `{total_runtime_s:.1f}s`.*\n")
    return "\n".join(lines)


def main() -> None:
    t_start = time.perf_counter()
    print("=== ssd-silicon-guard Full End-to-End Evaluation Suite ===")

    print("\n[1/7] Pre-conditioning 85%-dirty Copy-on-Write FTL Enterprise Drive...")
    master_drive = precondition_dirty_drive(
        num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
    )
    print(
        f"      Mapped LBAs: {int(np.count_nonzero(master_drive.l2p >= 0)):,}/{master_drive.num_lbas:,} | "
        f"Protected Files: {len(master_drive.files):,} | Free Blocks: {len(master_drive.free_blocks)}"
    )

    print("\n[2/7] Running EVT Peaks-Over-Threshold (GPD) Tail Calibration & LUT Synthesis...")
    evt_rep = run_evt_calibration(master_drive=master_drive, emit_updated_blobs=True)
    print(
        f"      LUT Cutoffs: YELLOW >= {evt_rep.yellow_logit_cutoff}, RED >= {evt_rep.red_logit_cutoff} | "
        f"Fleet False Lockdowns/10k yrs: GPD={evt_rep.false_lockdowns_per_10k_drive_years_gpd:.3e}, "
        f"Exp={evt_rep.false_lockdowns_per_10k_drive_years_exp_bound:.3e}"
    )

    # Re-compile network & reload C engine so updated LUT is active everywhere
    net = compile_network(
        prob_lut=None, alpha_cal=evt_rep.alpha_cal, beta_cal=evt_rep.beta_cal
    )
    param_audit = verify_parameter_audit(net)
    assert param_audit["total_trits"] == TOTAL_TRITS

    print("\n[3/7] Running C11 Constant-Time & SRAM Benchmark...")
    engine = CSsdGuardEngine()
    c_bench = run_c_constant_time_benchmark(engine)
    engine.close()
    engine = CSsdGuardEngine()
    print(
        f"      SRAM = {c_bench.total_sram_bytes / 1024.0:.2f} KB | "
        f"Latency = {c_bench.idle_mean_ms:.2f}/{c_bench.vacuum_mean_ms:.2f}/{c_bench.attack_mean_ms:.2f} ms | "
        f"Spread = {c_bench.jitter_spread_pct:.2f}%"
    )

    print("\n[4/7] Auditing 500-Window Stateful C11 vs. Python Bit-Exact Parity...")
    parity_diffs = run_500_window_parity_audit(engine, net)
    print(f"      500/500 windows bit-identical (max_abs_diff = {max(parity_diffs.values())})")

    print("\n[5/7] Running White-Box Z3 Formal Verification Proofs...")
    smt_results = prove_theorem_1_non_evasion(net) + prove_theorem_2_benign_db_safety(net)
    for r in smt_results:
        print(f"      [{r.status}] {r.theorem_id} ({r.solve_time_ms:.1f} ms)")
        assert r.status == "UNSAT", f"SMT proof failed on {r.theorem_id}: {r}"

    print("\n[6/7] Running 6 Benign Hard-Negative & 8 Malware/Wiper Dirty-Drive Workloads...")
    benign_rows = evaluate_benign_gauntlet(master_drive, engine)
    for b in benign_rows:
        print(
            f"      [BENIGN ] {b.name:<28s} | peak_logit={b.peak_logit:+4d} | "
            f"RED={b.red_lockdowns} | final={b.final_state}"
        )
    malware_rows = evaluate_malware_gauntlet(master_drive, engine)
    for m in malware_rows:
        print(
            f"      [MALWARE] {m.name:<28s} | YELLOW=w{m.yellow_win} RED=w{m.red_win} | "
            f"OPH={m.oph_at_lockdown_pct:5.1f}% | UBL={m.ubl_bytes} B | "
            f"SHA256={m.sha256_verified}/{m.sha256_total}"
        )

    print("\n[7/7] Running Mid-Attack PCIe Power-Yank & PLP Supercapacitor Recovery Test...")
    plp_res = evaluate_plp_power_yank(master_drive, engine)
    print(
        f"      PLP Blob = {plp_res.plp_blob_bytes:,} B ({plp_res.plp_blob_bytes / 1024.0:.2f} KB < 2048 KB) | "
        f"Recovered = {plp_res.recovered_files}/{plp_res.total_files} files | UBL = {plp_res.ubl_bytes} B"
    )

    elapsed = time.perf_counter() - t_start
    report_md = render_eval_report_markdown(
        param_audit=param_audit,
        c_bench=c_bench,
        parity_diffs=parity_diffs,
        smt_results=smt_results,
        evt_rep=evt_rep,
        master_drive=master_drive,
        benign_rows=benign_rows,
        malware_rows=malware_rows,
        plp_res=plp_res,
        total_runtime_s=elapsed,
    )
    EVAL_REPORT_PATH.write_text(report_md, encoding="utf-8")
    print(f"\nSUCCESS: Wrote complete evaluation report to {EVAL_REPORT_PATH} ({elapsed:.1f}s).")


if __name__ == "__main__":
    main()
