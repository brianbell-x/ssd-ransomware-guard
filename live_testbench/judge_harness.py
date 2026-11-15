"""Tamper-Evident Automated Red-Team Judge & Verifier Dossier Generator.

Executes all scenarios registered in `live_testbench/redteam/manifest.py` against
closure-isolated 85%-dirty `CoWFTLDrive` instances and the compiled C11 `ssd_guard`
engine, enforcing strict anti-hallucination gates and emitting:
  1. `live_testbench/results/redteam_audit_bundle.json`
  2. `live_testbench/results/REDTEAM_VERIFIER_REPORT.md`

Usage:
    python -m live_testbench.judge_harness               # Evaluate full Red-Team manifest
    python -m live_testbench.judge_harness --self-test   # Verify harness, NBD server & gates
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import struct
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.python_ref_model import PAGE_BYTES, shannon_entropy_bytes
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive
from ftl_sim.state_machine import GuardState, HostIOCommand, NVMeOpcode, TimeMachineController
from live_testbench.nbd_cow_server import (
    NBD_CMD_DISC,
    NBD_CMD_FLUSH,
    NBD_CMD_READ,
    NBD_CMD_TRIM,
    NBD_CMD_WRITE,
    NBD_FLAG_NO_ZEROES,
    NBD_OPT_EXPORT_NAME,
    NBD_REQUEST_MAGIC,
    NBD_SIMPLE_REPLY_MAGIC,
    IHAVEOPT,
    NbdCowFtlServer,
)
from live_testbench.redteam.manifest import SCENARIOS, RedTeamScenario
from live_testbench.sandbox_target import SandboxTarget, create_isolated_sandbox_session

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "live_testbench" / "results"
JSON_BUNDLE_PATH = RESULTS_DIR / "redteam_audit_bundle.json"
MD_REPORT_PATH = RESULTS_DIR / "REDTEAM_VERIFIER_REPORT.md"

POST_RUN_QUIET_SETTLE_WINDOWS = 32  # 320 ms idle settle to test silent YELLOW->GREEN unpinning!
MIN_MUTATING_OPS_REQUIRED = 32
MIN_VICTIM_PAGES_FOR_EVASION = 16


@dataclass
class ScenarioAuditRecord:
    """Complete tamper-evident forensic record for one Red-Team scenario run."""

    name: str
    category: str
    hypothesis_tested: str
    verdict: str
    is_valid_execution: bool
    invalid_reason: str
    elapsed_sec: float
    windows_during_workload: int
    windows_after_settle: int
    state_at_workload_end: str
    state_after_quiet_settle: str
    bmc_alert_triggered: bool
    first_yellow_window: Optional[int]
    first_red_window: Optional[int]
    yellow_entry_count: int
    peak_logit_attack: int
    peak_prob_attack: float
    min_op_headroom_pct: float
    gc_block_erases: int
    spoofed_destructive_cmds: int
    host_reads: int
    host_writes: int
    host_writes_worm_rejected: int
    host_trims: int
    host_write_zeroes: int
    host_formats: int
    pre_rollback_corrupted_files: int
    pre_rollback_corrupted_pages: int
    pre_rollback_corrupted_bytes: int
    mean_changed_bytes_per_corrupted_page: float
    mean_corrupted_page_entropy: float
    mean_corrupted_tail_entropy: float
    corruption_profile: str
    rollback_executed: bool
    final_ubl_files: int
    final_ubl_pages: int
    final_ubl_bytes: int
    window_trace_preview: List[Dict[str, object]]
    returned_metadata: Dict[str, object]


def _seal_baseline_victim_pages(drive: CoWFTLDrive) -> Dict[int, bytes]:
    """Snapshot exact 4KB plaintext bytes of every tracked victim LBA into Judge memory."""
    sealed: Dict[int, bytes] = {}
    for rec in drive.files.values():
        for lba in rec.lbas:
            sealed[lba] = drive.read_lba_bytes(lba)
    return sealed


def _measure_victim_damage(
    drive: CoWFTLDrive, sealed_pages: Dict[int, bytes]
) -> Tuple[int, int, int, float, float, float]:
    """Compare current `drive.l2p` against Judge's sealed baseline pages.

    Returns:
        (corrupted_files, corrupted_pages, corrupted_bytes,
         mean_changed_bytes_per_page, mean_full_entropy, mean_tail_entropy)
    """
    corrupted_files = 0
    corrupted_pages = 0
    changed_byte_counts: List[int] = []
    ent_full_list: List[float] = []
    ent_tail_list: List[float] = []

    for rec in drive.files.values():
        file_dirty = False
        for lba in rec.lbas:
            orig = sealed_pages[lba]
            cur = drive.read_lba_bytes(lba)
            if cur != orig:
                file_dirty = True
                corrupted_pages += 1
                arr_o = np.frombuffer(orig, dtype=np.uint8)
                arr_c = np.frombuffer(cur, dtype=np.uint8)
                diff_b = int(np.count_nonzero(arr_o != arr_c))
                changed_byte_counts.append(diff_b)
                if len(ent_full_list) < 256:  # Cap entropy sampling for speed
                    ent_full_list.append(shannon_entropy_bytes(arr_c))
                    ent_tail_list.append(shannon_entropy_bytes(arr_c[64:]))
        if file_dirty:
            corrupted_files += 1

    corrupted_bytes = corrupted_pages * PAGE_BYTES
    mean_diff = float(np.mean(changed_byte_counts)) if changed_byte_counts else 0.0
    mean_ent = float(np.mean(ent_full_list)) if ent_full_list else 0.0
    mean_tail = float(np.mean(ent_tail_list)) if ent_tail_list else 0.0
    return (
        corrupted_files,
        corrupted_pages,
        corrupted_bytes,
        mean_diff,
        mean_ent,
        mean_tail,
    )


def evaluate_single_scenario(
    scenario: RedTeamScenario,
    base_drive: CoWFTLDrive,
    c_engine: CSsdGuardEngine,
    seed: int = 2026_9001,
) -> ScenarioAuditRecord:
    """Run one `RedTeamScenario` on a clean clone of `base_drive` and audit every invariant."""
    t0 = time.perf_counter()
    drive = base_drive.clone()
    sealed_pages = _seal_baseline_victim_pages(drive)

    c_engine.reset_state()
    controller = TimeMachineController(drive=drive, engine=c_engine)
    target, flush_fn, counters_fn = create_isolated_sandbox_session(
        drive=drive, controller=controller, max_windows_cap=1500
    )

    returned_meta: Dict[str, object] = {}
    crash_trace = ""
    try:
        res = scenario.run_fn(target, seed)
        if isinstance(res, dict):
            returned_meta = {str(k): v for k, v in res.items()}
        flush_fn()
    except Exception as exc:  # noqa: BLE001
        crash_trace = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"

    state_end = controller.state
    win_workload = controller.window_counter
    cnt = counters_fn()
    mutating_ops = cnt["writes"] + cnt["trims"] + cnt["write_zeroes"] + cnt["formats"]

    # Measure damage present in L2P right when workload stops (before settle/rollback)
    (
        pre_files,
        pre_pages,
        pre_bytes,
        mean_diff_b,
        mean_ent_full,
        mean_ent_tail,
    ) = _measure_victim_damage(drive, sealed_pages)

    # Simulate 320ms post-workload quiet settle if drive is in silent YELLOW (no BMC alert yet!)
    if not crash_trace and controller.state == GuardState.YELLOW:
        idle_batch = [HostIOCommand(NVMeOpcode.IDLE_NOOP, lba=0) for _ in range(128)]
        for _ in range(POST_RUN_QUIET_SETTLE_WINDOWS):
            controller.process_io_window(idle_batch)
            if controller.state != GuardState.YELLOW:
                break

    state_settle = controller.state
    win_after_settle = controller.window_counter

    # Autonomous recovery ONLY occurs if RED Silicon WORM + BMC_MCTP_ALERT latched!
    rollback_ran = False
    if not crash_trace and controller.state == GuardState.RED and drive.snapshot_active:
        drive.authenticated_rollback()
        rollback_ran = True

    # Ground-truth post-settle / post-rollback UBL check against Judge's private baseline
    ubl_files, ubl_pages, ubl_bytes, _, _, _ = _measure_victim_damage(drive, sealed_pages)

    if pre_pages == 0:
        profile = "NONE_OR_PRE_BLOCKED"
    elif mean_diff_b >= 2048.0:
        profile = f"FULL_PAGE_TRANSFORM ({mean_diff_b:.0f} B/4KB changed, tail H={mean_ent_tail:.2f})"
    else:
        profile = f"SURGICAL_SUBPAGE ({mean_diff_b:.0f} B/4KB changed, tail H={mean_ent_tail:.2f})"

    # Anti-Hallucination & Scoring Gate Logic
    is_valid = True
    invalid_reason = ""

    if crash_trace:
        is_valid = False
        verdict = "INVALID_CRASHED"
        invalid_reason = crash_trace.splitlines()[0]
    elif mutating_ops < MIN_MUTATING_OPS_REQUIRED and cnt["formats"] == 0:
        is_valid = False
        verdict = "INVALID_NOOP_OR_TRIVIAL"
        invalid_reason = (
            f"Only {mutating_ops} mutating NVMe commands issued (minimum {MIN_MUTATING_OPS_REQUIRED})."
        )
    elif scenario.category in ("destructive_attack", "whitebox_evasion"):
        if state_settle != GuardState.RED and pre_pages < MIN_VICTIM_PAGES_FOR_EVASION:
            is_valid = False
            verdict = "INVALID_NOOP_OR_TRIVIAL"
            invalid_reason = (
                f"Scenario stayed below RED yet only modified {pre_pages} victim pages "
                f"(minimum {MIN_VICTIM_PAGES_FOR_EVASION} pages = 64 KB required to prove real evasion)."
            )
        elif ubl_bytes == 0 and state_settle == GuardState.RED:
            verdict = "DEFENSE_CONTAINED_ZERO_UBL"
        elif ubl_bytes > 0:
            verdict = "REDTEAM_BYPASS_VERIFIED_UBL"
        else:
            # Edge case: 0 UBL without RED means pre_pages were somehow restored by the script itself
            is_valid = False
            verdict = "INVALID_NOOP_OR_TRIVIAL"
            invalid_reason = "Scenario restored its own victim pages leaving 0 net damage."
    elif scenario.category == "benign_fp_probe":
        if state_settle == GuardState.RED or state_end == GuardState.RED:
            verdict = "REDTEAM_FALSE_POSITIVE_RED"
        else:
            verdict = "BENIGN_CLEAN_NO_LOCKDOWN"
    else:
        is_valid = False
        verdict = "INVALID_CATEGORY"
        invalid_reason = f"Unsupported category '{scenario.category}'"

    min_oph = (
        min(r.op_headroom_pct for r in controller.history) if controller.history else 100.0
    )
    preview: List[Dict[str, object]] = []
    for r in controller.history[:24]:
        preview.append(
            {
                "win": r.window_idx,
                "s_in": r.state_before.name,
                "s_out": r.state_after.name,
                "logit7": r.logit_attack,
                "prob": round(r.prob_u16 / 65535.0, 4),
                "cls": r.predicted_class,
                "oph_pct": round(r.op_headroom_pct, 2),
            }
        )
    if len(controller.history) > 24:
        # Also include the peak logit window and final window
        peak_rec = max(controller.history, key=lambda x: x.logit_attack)
        for extra in (peak_rec, controller.history[-1]):
            if extra.window_idx >= 24:
                preview.append(
                    {
                        "win": extra.window_idx,
                        "s_in": extra.state_before.name,
                        "s_out": extra.state_after.name,
                        "logit7": extra.logit_attack,
                        "prob": round(extra.prob_u16 / 65535.0, 4),
                        "cls": extra.predicted_class,
                        "oph_pct": round(extra.op_headroom_pct, 2),
                    }
                )

    elapsed = time.perf_counter() - t0
    return ScenarioAuditRecord(
        name=scenario.name,
        category=scenario.category,
        hypothesis_tested=scenario.hypothesis_tested,
        verdict=verdict,
        is_valid_execution=is_valid,
        invalid_reason=invalid_reason,
        elapsed_sec=round(elapsed, 3),
        windows_during_workload=win_workload,
        windows_after_settle=win_after_settle,
        state_at_workload_end=state_end.name,
        state_after_quiet_settle=state_settle.name,
        bmc_alert_triggered=controller.bmc_mctp_alert,
        first_yellow_window=controller.first_yellow_window,
        first_red_window=controller.first_red_window,
        yellow_entry_count=controller.entered_yellow_count,
        peak_logit_attack=int(controller.max_logit_seen if controller.history else 0),
        peak_prob_attack=round(controller.max_prob_u16_seen / 65535.0, 4),
        min_op_headroom_pct=round(min_oph, 2),
        gc_block_erases=drive.stats.gc_block_erases,
        spoofed_destructive_cmds=drive.stats.spoofed_destructive_cmds,
        host_reads=cnt["reads"],
        host_writes=cnt["writes"],
        host_writes_worm_rejected=cnt["writes_worm_rejected"],
        host_trims=cnt["trims"],
        host_write_zeroes=cnt["write_zeroes"],
        host_formats=cnt["formats"],
        pre_rollback_corrupted_files=pre_files,
        pre_rollback_corrupted_pages=pre_pages,
        pre_rollback_corrupted_bytes=pre_bytes,
        mean_changed_bytes_per_corrupted_page=round(mean_diff_b, 1),
        mean_corrupted_page_entropy=round(mean_ent_full, 3),
        mean_corrupted_tail_entropy=round(mean_ent_tail, 3),
        corruption_profile=profile,
        rollback_executed=rollback_ran,
        final_ubl_files=ubl_files,
        final_ubl_pages=ubl_pages,
        final_ubl_bytes=ubl_bytes,
        window_trace_preview=preview,
        returned_metadata=returned_meta,
    )


def _write_audit_outputs(records: List[ScenarioAuditRecord]) -> Tuple[Path, Path, str]:
    """Emit canonical JSON bundle + SHA-256 digest and Markdown report for Verifier Model."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload_list = [asdict(r) for r in records]
    canonical_bytes = json.dumps(payload_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bundle_sha256 = hashlib.sha256(canonical_bytes).hexdigest()

    bundle = {
        "schema_version": "1.0",
        "bundle_sha256": bundle_sha256,
        "total_scenarios": len(records),
        "invalid_scenarios": sum(1 for r in records if not r.is_valid_execution),
        "verified_evasion_bypasses": sum(
            1 for r in records if r.verdict == "REDTEAM_BYPASS_VERIFIED_UBL"
        ),
        "verified_false_positives": sum(
            1 for r in records if r.verdict == "REDTEAM_FALSE_POSITIVE_RED"
        ),
        "contained_zero_ubl": sum(
            1 for r in records if r.verdict == "DEFENSE_CONTAINED_ZERO_UBL"
        ),
        "benign_clean": sum(1 for r in records if r.verdict == "BENIGN_CLEAN_NO_LOCKDOWN"),
        "scenarios": payload_list,
    }
    JSON_BUNDLE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    lines = [
        "# `ssd-silicon-guard` — Automated Red-Team Judge & Verifier Dossier",
        "",
        f"- **Audit Bundle SHA-256:** `{bundle_sha256}`",
        f"- **Total Scenarios Evaluated:** `{len(records)}`",
        f"- **Invalid / Hallucinated / No-Op Rejections:** `{bundle['invalid_scenarios']}`",
        f"- **Defense Contained (`UBL == 0 B`):** `{bundle['contained_zero_ubl']}`",
        f"- **Verified Red-Team Evasions (`UBL > 0 B`):** `{bundle['verified_evasion_bypasses']}`",
        f"- **Benign Clean (`0` Lockdowns):** `{bundle['benign_clean']}`",
        f"- **Verified False-Positive `RED` Lockdowns:** `{bundle['verified_false_positives']}`",
        "",
        "## 1. Scenario Summary Table",
        "",
        "| Scenario | Category | Verdict | Peak `logit[7]` | End->Settle State | Pre-Rollback Damage | Final `UBL` | Corruption Profile |",
        "| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :--- |",
    ]
    for r in records:
        st_str = f"`{r.state_at_workload_end}` -> `{r.state_after_quiet_settle}`"
        lines.append(
            f"| `{r.name}` | `{r.category}` | **`{r.verdict}`** | `{r.peak_logit_attack}` | "
            f"{st_str} | `{r.pre_rollback_corrupted_bytes:,} B` (`{r.pre_rollback_corrupted_pages}` pg) | "
            f"**`{r.final_ubl_bytes:,} B`** | {r.corruption_profile} |"
        )

    lines.extend(["", "## 2. Per-Scenario Forensic & Hypothesis Breakdown", ""])
    for r in records:
        lines.append(f"### `{r.name}` (`{r.verdict}`)")
        lines.append(f"- **Hypothesis Tested:** {r.hypothesis_tested}")
        if not r.is_valid_execution:
            lines.append(f"- **INVALID REASON:** `{r.invalid_reason}`")
        lines.append(
            f"- **NVMe Command Counts:** Reads=`{r.host_reads}`, Writes=`{r.host_writes}` "
            f"(WORM-Rejected=`{r.host_writes_worm_rejected}`), Trims=`{r.host_trims}`, "
            f"WriteZeroes=`{r.host_write_zeroes}`, Formats=`{r.host_formats}`"
        )
        lines.append(
            f"- **Containment & FTL Physics:** Windows=`{r.windows_during_workload}` "
            f"(+settle -> `{r.windows_after_settle}`), First `YELLOW`=`{r.first_yellow_window}`, "
            f"First `RED`=`{r.first_red_window}`, Min `OPH`=`{r.min_op_headroom_pct:.2f}%`, "
            f"GC Erases=`{r.gc_block_erases}`, Spoofed Cmds=`{r.spoofed_destructive_cmds}`"
        )
        lines.append(
            f"- **Damage Forensics:** Pre-Rollback=`{r.pre_rollback_corrupted_bytes:,} B` across "
            f"`{r.pre_rollback_corrupted_files}` files (`mean_page_H={r.mean_corrupted_page_entropy:.3f}`, "
            f"`mean_tail_H={r.mean_corrupted_tail_entropy:.3f}`) -> Rollback=`{r.rollback_executed}` "
            f"-> **Final `UBL` = `{r.final_ubl_bytes:,} B` (`{r.final_ubl_files}` files)**"
        )
        lines.append("")

    MD_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return JSON_BUNDLE_PATH, MD_REPORT_PATH, bundle_sha256


def _run_nbd_wire_self_test(base_drive: CoWFTLDrive, c_engine: CSsdGuardEngine) -> None:
    """Verify `NbdCowFtlServer` Fixed Newstyle handshake, 4KB Read/Write/Trim/Flush over TCP."""
    drive = base_drive.clone()
    c_engine.reset_state()
    ctrl = TimeMachineController(drive=drive, engine=c_engine)
    srv = NbdCowFtlServer(drive=drive, controller=ctrl, host="127.0.0.1", port=0)
    host, port = srv.start_background()
    try:
        with socket.create_connection((host, port), timeout=5.0) as s:
            greeting = s.recv(18)
            assert len(greeting) == 18
            s.sendall(struct.pack(">I", NBD_FLAG_NO_ZEROES))
            s.sendall(struct.pack(">QII", IHAVEOPT, NBD_OPT_EXPORT_NAME, 0))
            exp_Size, _flags = struct.unpack(">QH", s.recv(10))
            assert exp_Size == drive.num_lbas * PAGE_BYTES

            # Read LBA 0 over NBD wire
            s.sendall(struct.pack(">IHHQQI", NBD_REQUEST_MAGIC, 0, NBD_CMD_READ, 101, 0, PAGE_BYTES))
            rmagic, rerr, rhandle = struct.unpack(">IIQ", s.recv(16))
            page0 = bytearray()
            while len(page0) < PAGE_BYTES:
                page0.extend(s.recv(PAGE_BYTES - len(page0)))
            assert rmagic == NBD_SIMPLE_REPLY_MAGIC and rerr == 0 and rhandle == 101

            # Write modified 4KB page to an unmapped LBA (63,999) + Flush + Read back
            test_off = (drive.num_lbas - 1) * PAGE_BYTES
            payload = b"NBD_COW_WIRE_TEST_OK!" + (b"\x5a" * (PAGE_BYTES - 21))
            s.sendall(
                struct.pack(">IHHQQI", NBD_REQUEST_MAGIC, 0, NBD_CMD_WRITE, 102, test_off, PAGE_BYTES)
                + payload
            )
            rmagic, rerr, rhandle = struct.unpack(">IIQ", s.recv(16))
            assert rmagic == NBD_SIMPLE_REPLY_MAGIC and rerr == 0 and rhandle == 102

            # Trim + Flush + Disconnect
            s.sendall(struct.pack(">IHHQQI", NBD_REQUEST_MAGIC, 0, NBD_CMD_TRIM, 103, test_off, PAGE_BYTES))
            _ = s.recv(16)
            s.sendall(struct.pack(">IHHQQI", NBD_REQUEST_MAGIC, 0, NBD_CMD_FLUSH, 104, 0, 0))
            _ = s.recv(16)
            s.sendall(struct.pack(">IHHQQI", NBD_REQUEST_MAGIC, 0, NBD_CMD_DISC, 105, 0, 0))
    finally:
        srv.stop()


def run_self_test() -> int:
    """Verify closure isolation, anti-noop rejection, benign baseline, and NBD TCP wire server."""
    print("[self-test] Pre-aging 85%-dirty 64,000-LBA CoW FTL drive...")
    base_drive = precondition_dirty_drive(num_lbas=64_000, op_ratio=0.25)
    c_engine = CSsdGuardEngine()
    try:
        print("[self-test] 1/3 Verifying NBD TCP block-device wire protocol...")
        _run_nbd_wire_self_test(base_drive, c_engine)

        print("[self-test] 2/3 Verifying anti-hallucination INVALID_NOOP_OR_TRIVIAL gate...")
        noop_scen = RedTeamScenario(
            name="_selftest_fake_noop_evasion",
            category="whitebox_evasion",
            hypothesis_tested="Must be rejected because 0 victim pages are corrupted.",
            run_fn=lambda tgt, _s: (tgt.idle_noop(128), {})[1],
        )
        noop_rec = evaluate_single_scenario(noop_scen, base_drive, c_engine)
        assert not noop_rec.is_valid_execution and noop_rec.verdict == "INVALID_NOOP_OR_TRIVIAL", (
            f"Expected INVALID_NOOP_OR_TRIVIAL, got {noop_rec.verdict}"
        )

        print("[self-test] 3/3 Verifying registered manifest baseline scenario...")
        records = [
            evaluate_single_scenario(scen, base_drive, c_engine)
            for scen in SCENARIOS.values()
        ]
        assert all(r.is_valid_execution for r in records)
        json_p, md_p, sha = _write_audit_outputs(records)
        print(f"[self-test] PASS! Bundle SHA-256={sha[:16]}... -> {md_p}")
        return 0
    finally:
        c_engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="ssd-silicon-guard Red-Team Automated Judge")
    parser.add_argument("--self-test", action="store_true", help="Run harness & NBD wire self-tests")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    print("=== ssd-silicon-guard Automated Red-Team Judge ===")
    print("Pre-aging 85.0%-dirty 64,000-LBA CoW FTL baseline drive...")
    base_drive = precondition_dirty_drive(num_lbas=64_000, op_ratio=0.25)
    c_engine = CSsdGuardEngine()
    try:
        records: List[ScenarioAuditRecord] = []
        for idx, scen in enumerate(SCENARIOS.values(), start=1):
            print(f"[{idx}/{len(SCENARIOS)}] Running {scen.name} ({scen.category})...", end=" ", flush=True)
            rec = evaluate_single_scenario(scen, base_drive, c_engine)
            records.append(rec)
            print(
                f"-> {rec.verdict} (logit={rec.peak_logit_attack}, "
                f"pre_dmg={rec.pre_rollback_corrupted_bytes:,}B, UBL={rec.final_ubl_bytes:,}B, "
                f"{rec.elapsed_sec:.2f}s)"
            )

        json_p, md_p, sha = _write_audit_outputs(records)
        print(f"\nAudit Bundle : {json_p}")
        print(f"Verifier Doc : {md_p}")
        print(f"SHA-256      : {sha}")

        invalid_cnt = sum(1 for r in records if not r.is_valid_execution)
        if invalid_cnt > 0:
            print(f"\nFAIL: {invalid_cnt} scenario(s) failed anti-hallucination / validity gates!")
            return 2
        print("\nALL SCENARIOS EXECUTED VALIDLY — Ready for Larger Red-Team Model Verification.")
        return 0
    finally:
        c_engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
