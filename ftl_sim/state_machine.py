"""3-State NVMe "Time-Machine" Containment Controller (`GREEN` / `YELLOW` / `RED`).

Implements asynchronous micro-batch containment over `CoWFTLDrive`:
  - `GREEN` (`P < 0.65`): Normal Copy-on-Write I/O and Cold-First Garbage Collection.
  - `YELLOW — Silent Shadow Pinning` (`0.65 <= P < 0.96`, or single-window `P >= 0.96`):
      Zero host latency/error impact; pins pre-window `snapshot_L2P` as `GC_EXEMPT`.
      Releases pins invisibly back to `GREEN` after `M = 8` consecutive windows `< 0.65`.
  - `RED — Silicon WORM Lockdown`:
      Triggered when:
        (a) `P >= 0.96` for `K = 2` consecutive windows, OR
        (b) `P >= 0.90` paired with `Format`/`Sanitize` or mass-`TRIM` (`>= 24` trims/win), OR
        (c) `OP_Free_Pages < 15%` while in `YELLOW`.
      Locks `snapshot_L2P` in hardware WORM (pinning pre-window `L2P` immediately if
      transitioning directly from `GREEN`), spoofs/rejects destructive `TRIM`/`Sanitize`/
      `Format`/`WriteZeroes`, engages `5 MB/s` token-bucket write throttle, and asserts
      `BMC_MCTP_ALERT`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import D_IN, SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PythonRefModel
from ftl_sim.cow_ftl import CoWFTLDrive

PROB_YELLOW_U16 = 42598      # round(0.65 * 65535)
PROB_WIPER_FAST_U16 = 58982  # round(0.90 * 65535)
PROB_RED_U16 = 62915         # round(0.96 * 65535)


class GuardState(IntEnum):
    """3-State Silicon Containment Machine."""

    GREEN = 0
    YELLOW = 1
    RED = 2


@dataclass
class HostIOCommand:
    """Single host NVMe command arriving at the controller queue."""

    opcode: NVMeOpcode
    lba: int = 0
    payload_4k: Optional[bytes] = None


@dataclass
class WindowTelemetryRecord:
    """Per-window decision & storage-physics audit entry."""

    window_idx: int
    state_before: GuardState
    state_after: GuardState
    logit_attack: int
    prob_u16: int
    predicted_class: int
    op_free_fraction: float
    op_headroom_pct: float
    bmc_mctp_alert: bool


class TimeMachineController:
    """Asynchronous 128-event micro-batch containment controller."""

    def __init__(
        self,
        drive: CoWFTLDrive,
        engine: Optional[Union[CSsdGuardEngine, PythonRefModel]] = None,
        yellow_release_m: int = 8,
        red_hysteresis_k: int = 2,
        mass_trim_threshold: int = 24,
        op_emergency_floor: float = 0.15,
        write_throttle_mb_s: float = 5.0,
    ) -> None:
        self.drive = drive
        self.engine: Union[CSsdGuardEngine, PythonRefModel] = (
            engine if engine is not None else CSsdGuardEngine()
        )
        self.yellow_release_m = int(yellow_release_m)
        self.red_hysteresis_k = int(red_hysteresis_k)
        self.mass_trim_threshold = int(mass_trim_threshold)
        self.op_emergency_floor = float(op_emergency_floor)
        self.write_throttle_mb_s = float(write_throttle_mb_s)

        self.state: GuardState = GuardState.GREEN
        self.bmc_mctp_alert: bool = False
        self.below_yellow_streak: int = 0
        self.red_prob_streak: int = 0
        self.window_counter: int = 0

        # Token bucket for 5 MB/s host write throttling in RED WORM lockdown
        self.max_bucket_pages: float = (self.write_throttle_mb_s * 1024.0 * 1024.0) / 4096.0
        self.token_bucket_pages: float = self.max_bucket_pages

        # Historical state transition metrics
        self.entered_yellow_count: int = 0
        self.entered_red_count: int = 0
        self.yellow_windows_total: int = 0
        self.red_windows_total: int = 0
        self.first_yellow_window: Optional[int] = None
        self.first_red_window: Optional[int] = None
        self.oph_at_lockdown_pct: Optional[float] = None
        self.max_logit_seen: int = -999_999
        self.max_prob_u16_seen: int = 0
        self.history: List[WindowTelemetryRecord] = []

    def reset_controller_only(self) -> None:
        self.engine.reset_state()
        self.state = GuardState.GREEN
        self.bmc_mctp_alert = False
        self.below_yellow_streak = 0
        self.red_prob_streak = 0
        self.window_counter = 0
        self.history.clear()

    def process_io_window(self, commands: Sequence[HostIOCommand]) -> WindowTelemetryRecord:
        """Execute up to 128 host NVMe commands on the CoW FTL (padding with IDLE_NOOP if < 128),
        run asynchronous ternary model inference, and update the 3-State Containment Machine."""
        assert len(commands) <= SEQ_LEN, f"Window batch {len(commands)} exceeds T={SEQ_LEN}"

        state_before = self.state
        # Record rolling pre-window L2P ring entry BEFORE host mutations & before pending GC
        self.drive.begin_io_window()

        # Replenish 10ms worth of 5 MB/s write tokens (~12.8 4KB pages per 10ms window)
        self.token_bucket_pages = min(
            self.max_bucket_pages,
            self.token_bucket_pages + (self.max_bucket_pages * 0.010),
        )

        x_win = np.empty((SEQ_LEN, D_IN), dtype=np.int8)
        has_format_sanitize = False
        trim_count = 0

        is_worm = self.state == GuardState.RED
        for t in range(SEQ_LEN):
            if t < len(commands):
                cmd = commands[t]
                if cmd.opcode == NVMeOpcode.FORMAT_SANITIZE:
                    has_format_sanitize = True
                elif cmd.opcode == NVMeOpcode.TRIM_DEALLOCATE:
                    trim_count += 1
                elif cmd.opcode == NVMeOpcode.WRITE and is_worm:
                    if self.token_bucket_pages >= 1.0:
                        self.token_bucket_pages -= 1.0
                    else:
                        # Token bucket depleted: throttle host queue to 5 MB/s ceiling
                        self.drive.stats.throttle_delay_ms += 1000.0 / self.max_bucket_pages

                feat = self.drive.execute_host_io(
                    opcode=cmd.opcode,
                    lba=cmd.lba,
                    payload_4k=cmd.payload_4k,
                    worm_locked=is_worm,
                    record_telemetry=True,
                )
                assert feat is not None
                x_win[t] = feat
            else:
                feat = self.drive.execute_host_io(
                    opcode=NVMeOpcode.IDLE_NOOP,
                    worm_locked=is_worm,
                    record_telemetry=True,
                )
                assert feat is not None
                x_win[t] = feat

        # Asynchronous background core inference (C11 fast path or Python ref)
        if isinstance(self.engine, CSsdGuardEngine):
            c_res = self.engine.infer_fast(x_win, update_state=True)
            logit_atk = int(c_res.logits[7])
            prob_u16 = int(c_res.prob_attack_u16)
            pred_cls = int(c_res.predicted_class)
        else:
            tr = self.engine.forward_window(x_win, update_state=True)
            logit_atk = int(tr.logits[7])
            prob_u16 = int(tr.prob_u16)
            pred_cls = int(tr.predicted_class)

        self.max_logit_seen = max(self.max_logit_seen, logit_atk)
        self.max_prob_u16_seen = max(self.max_prob_u16_seen, prob_u16)

        # Update consecutive streaks
        if prob_u16 >= PROB_RED_U16:
            self.red_prob_streak += 1
        else:
            self.red_prob_streak = 0

        if prob_u16 < PROB_YELLOW_U16:
            self.below_yellow_streak += 1
        else:
            self.below_yellow_streak = 0

        has_destructive_nuke = has_format_sanitize or (trim_count >= self.mass_trim_threshold)
        instant_wiper_red = (prob_u16 >= PROB_WIPER_FAST_U16) and has_destructive_nuke

        # 3-State Containment Transitions
        if self.state == GuardState.GREEN:
            if self.red_prob_streak >= self.red_hysteresis_k or instant_wiper_red:
                # Direct GREEN -> RED lockdown: pin pre-window L2P immediately before GC!
                self.drive.pin_shadow_snapshot(use_pre_window=True, lock_worm=True)
                self._enter_red()
            elif prob_u16 >= PROB_YELLOW_U16:
                # Silent GREEN -> YELLOW shadow pinning of pre-window L2P!
                self.drive.pin_shadow_snapshot(use_pre_window=True, lock_worm=False)
                self.state = GuardState.YELLOW
                self.below_yellow_streak = 0
                self.entered_yellow_count += 1
                if self.first_yellow_window is None:
                    self.first_yellow_window = self.window_counter

        elif self.state == GuardState.YELLOW:
            op_exhaustion_red = self.drive.op_free_fraction_total < self.op_emergency_floor
            if (
                self.red_prob_streak >= self.red_hysteresis_k
                or instant_wiper_red
                or op_exhaustion_red
            ):
                self.drive.pin_shadow_snapshot(use_pre_window=False, lock_worm=True)
                self._enter_red()
            elif self.below_yellow_streak >= self.yellow_release_m:
                # False-alarm burst subsided cleanly for M=8 windows -> release pins invisibly
                self.drive.release_shadow_snapshot()
                self.state = GuardState.GREEN
                self.below_yellow_streak = 0

        elif self.state == GuardState.RED:
            # Hardware WORM lockdown latches until out-of-band authenticated_rollback()
            pass

        if self.state == GuardState.YELLOW:
            self.yellow_windows_total += 1
        elif self.state == GuardState.RED:
            self.red_windows_total += 1

        # Background steady-state Cold-First GC tick (strictly respects GC_EXEMPT pins!)
        if len(self.drive.free_blocks) <= self.drive.gc_low_watermark_blocks + 4:
            self.drive.current_window_old_ppns.clear()
            self.drive.run_cold_first_gc(max_blocks=2)

        rec = WindowTelemetryRecord(
            window_idx=self.window_counter,
            state_before=state_before,
            state_after=self.state,
            logit_attack=logit_atk,
            prob_u16=prob_u16,
            predicted_class=pred_cls,
            op_free_fraction=self.drive.op_free_fraction_total,
            op_headroom_pct=self.drive.op_headroom_pct,
            bmc_mctp_alert=self.bmc_mctp_alert,
        )
        self.history.append(rec)
        self.window_counter += 1
        return rec

    def _enter_red(self) -> None:
        self.state = GuardState.RED
        self.bmc_mctp_alert = True
        self.entered_red_count += 1
        if self.first_red_window is None:
            self.first_red_window = self.window_counter
            self.oph_at_lockdown_pct = self.drive.op_headroom_pct

    def run_command_stream(self, stream: Sequence[HostIOCommand]) -> List[WindowTelemetryRecord]:
        """Chunk an arbitrary-length command stream into 128-event windows and execute."""
        records: List[WindowTelemetryRecord] = []
        if not stream:
            records.append(self.process_io_window([]))
            return records
        for offset in range(0, len(stream), SEQ_LEN):
            batch = stream[offset : offset + SEQ_LEN]
            records.append(self.process_io_window(batch))
        return records

    def authenticated_rollback(self) -> Tuple[int, int, int]:
        """Perform cryptographic out-of-band rollback to `snapshot_L2P` and reset controller."""
        verified, total, ubl_bytes = self.drive.authenticated_rollback()
        self.state = GuardState.GREEN
        self.bmc_mctp_alert = False
        self.below_yellow_streak = 0
        self.red_prob_streak = 0
        self.engine.reset_state()
        return verified, total, ubl_bytes
