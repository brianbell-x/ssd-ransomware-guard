"""Acceptance gate: benign in-place rewrites must not trigger containment.

This file is the test the published suite is missing. It is expected to FAIL against
the current weights, and that failure is the finding: the detector's signal
(structure collapse / incompressible replacement of live data) is shared by
legitimate lossless recompression, restore-over-existing and snapshot commits, so
"0 of 6 benign workloads locked down" is not evidence of a low false-positive rate.

Run it with `make gate-inplace`. It is deliberately separate from `make eval` so the
published suite keeps its own meaning; it is not a flaky test and must not be marked
xfail - a drive that locks down on `zstd --rm` is not shippable.
"""

from __future__ import annotations

import pytest

from compiler.c_bridge import CSsdGuardEngine
from compiler.python_ref_model import NVMeOpcode
from eval.workloads_inplace import BENIGN_INPLACE_WORKLOADS, WorkloadDescriptor
from ftl_sim.cow_ftl import CoWFTLDrive, precondition_dirty_drive
from ftl_sim.state_machine import GuardState, HostIOCommand, TimeMachineController

_MASTER: CoWFTLDrive | None = None
_NAMES = [w.name for w in BENIGN_INPLACE_WORKLOADS]


def _master() -> CoWFTLDrive:
    global _MASTER
    if _MASTER is None:
        _MASTER = precondition_dirty_drive(
            num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
        )
    return _MASTER


def _by_name(name: str) -> WorkloadDescriptor:
    for desc in BENIGN_INPLACE_WORKLOADS:
        if desc.name == name:
            return desc
    raise KeyError(name)


@pytest.mark.parametrize("name", _NAMES)
def test_benign_inplace_workload_does_not_lock_down(name: str) -> None:
    desc = _by_name(name)
    drive = _master().clone()
    engine = CSsdGuardEngine()
    try:
        engine.reset_state()
        ctrl = TimeMachineController(drive=drive, engine=engine)
        for batch in desc.generator_fn(drive, 2026_1203):
            ctrl.process_io_window(batch)

        if ctrl.entered_red_count:
            verified, total, ubl = ctrl.authenticated_rollback()
            pytest.fail(
                "FALSE LOCKDOWN on benign workload '%s' (%s): peak logit[7]=%+d, "
                "first RED window=%s, RED and writes locked after %d windows. "
                "WORM rollback then reverted the user's own work: "
                "%d/%d files verified, UBL=%d B. The signal that catches ransomware "
                "(live structured page -> incompressible page) is the same signal this "
                "benign operation produces; containment needs an explicit in-place "
                "compression allowance or a post-RED confirm/release instead of an "
                "unconditional rollback."
                % (
                    name,
                    desc.category_desc,
                    ctrl.max_logit_seen,
                    ctrl.first_red_window,
                    ctrl.window_counter,
                    verified,
                    total,
                    ubl,
                )
            )
    finally:
        engine.close()


@pytest.mark.parametrize("name", _NAMES)
def test_benign_inplace_workload_is_not_even_yellow(name: str) -> None:
    """Stricter: a benign workload should not pin GC for windows at a time either."""
    desc = _by_name(name)
    drive = _master().clone()
    engine = CSsdGuardEngine()
    try:
        engine.reset_state()
        ctrl = TimeMachineController(drive=drive, engine=engine)
        for batch in desc.generator_fn(drive, 2026_1203):
            ctrl.process_io_window(batch)
        assert ctrl.yellow_windows_total == 0, (
            "benign workload '%s' spent %d windows in YELLOW (peak logit[7]=%+d); "
            "GC was pinned against a legitimate compression job"
            % (name, ctrl.yellow_windows_total, ctrl.max_logit_seen)
        )
    finally:
        engine.close()


def test_confirmed_release_preserves_a_benign_job() -> None:
    """The mitigation: a quarantined benign job survives when the operator confirms it."""
    desc = _by_name("benign_inplace_recompression")
    drive = _master().clone()
    engine = CSsdGuardEngine()
    try:
        engine.reset_state()
        ctrl = TimeMachineController(drive=drive, engine=engine)
        for batch in desc.generator_fn(drive, 2026_1203):
            ctrl.process_io_window(batch)

        assert ctrl.entered_red_count > 0, "expected a quarantine to confirm"
        victim = sorted(drive.files.values(), key=lambda r: r.file_id)[0]
        digest_before = drive.compute_file_sha256(victim)

        ctrl.confirmed_release()

        assert drive.worm_locked is False, "confirmed release must drop the WORM lock"
        assert drive.snapshot_active is False, "confirmed release must drop the pre-image"
        assert drive.compute_file_sha256(victim) == digest_before, (
            "confirmed release must not revert the user's own writes"
        )

        # normal I/O resumes: a plain write is neither throttled nor spoofed
        spoofed_before = drive.stats.spoofed_destructive_cmds
        ctrl.process_io_window(
            [
                HostIOCommand(NVMeOpcode.READ, lba=victim.start_lba),
                HostIOCommand(
                    NVMeOpcode.WRITE,
                    lba=victim.start_lba,
                    payload_4k=b"AFTER-RELEASE" + bytes(4083),
                ),
            ]
        )
        assert drive.stats.spoofed_destructive_cmds == spoofed_before
        assert drive.read_lba_bytes(victim.start_lba).startswith(b"AFTER-RELEASE")
    finally:
        engine.close()
