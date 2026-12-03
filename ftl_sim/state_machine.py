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

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import D_IN, SEQ_LEN
from compiler.python_ref_model import NVMeOpcode, PAGE_BYTES, PythonRefModel
from ftl_sim.cow_ftl import CoWFTLDrive

PROB_YELLOW_U16 = 42598
PROB_WIPER_FAST_U16 = 58982
PROB_RED_U16 = 62915
BYTES_PER_MB = 1024.0 * 1024.0
WINDOW_REPLENISH_FRAC = 0.010
MS_PER_SEC = 1000.0
GC_WATERMARK_PAD = 4
GC_BACKGROUND_BLOCKS = 2
ATTACK_LOGIT_INDEX = 7
INIT_MIN_LOGIT = -999_999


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

        self._clear_latches()
        self.window_counter: int = 0

        throttle_bytes_s = self.write_throttle_mb_s * BYTES_PER_MB
        self.max_bucket_pages: float = throttle_bytes_s / float(PAGE_BYTES)
        self.token_bucket_pages: float = self.max_bucket_pages

        self.entered_yellow_count: int = 0
        self.entered_red_count: int = 0
        self.yellow_windows_total: int = 0
        self.red_windows_total: int = 0
        self.first_yellow_window: Optional[int] = None
        self.first_red_window: Optional[int] = None
        self.oph_at_lockdown_pct: Optional[float] = None
        self.max_logit_seen: int = INIT_MIN_LOGIT
        self.max_prob_u16_seen: int = 0
        self.history: List[WindowTelemetryRecord] = []

    def _clear_latches(self) -> None:
        self.state: GuardState = GuardState.GREEN
        self.bmc_mctp_alert: bool = False
        self.below_yellow_streak: int = 0
        self.red_prob_streak: int = 0
        self.yellow_cold_tainted: bool = False
        self.yellow_strike_windows: int = 0

    def reset_controller_only(self) -> None:
        self.engine.reset_state()
        self._clear_latches()
        self.window_counter = 0
        self.history.clear()

    def advance_authenticated_checkpoint(self) -> None:
        """Advance authenticated Cold-Epoch checkpoint on quiescent GREEN drive."""
        self.drive.advance_authenticated_checkpoint()
        self.yellow_cold_tainted = False
        self.yellow_strike_windows = 0

    def _record_cmd_cold_impact(
        self,
        cmd: HostIOCommand,
        cold_trimmed: set[int],
        cold_mutated: set[int],
    ) -> bool:
        if cmd.opcode == NVMeOpcode.FORMAT_SANITIZE:
            cold_mutated.add(0)
            return True

        if not (0 <= cmd.lba < self.drive.num_lbas):
            return False
        if int(self.drive.l2p[cmd.lba]) < 0:
            return False
        if not self.drive.is_lba_cold_protected(cmd.lba):
            return False

        if cmd.opcode == NVMeOpcode.TRIM_DEALLOCATE:
            cold_trimmed.add(cmd.lba)
            cold_mutated.add(cmd.lba)
            return False

        if cmd.opcode == NVMeOpcode.WRITE_ZEROES:
            cold_mutated.add(cmd.lba)
            return False

        is_changed_write = (
            cmd.opcode == NVMeOpcode.WRITE
            and cmd.payload_4k is not None
            and cmd.payload_4k != self.drive.read_lba_bytes(cmd.lba)
        )
        if is_changed_write:
            cold_mutated.add(cmd.lba)
        return False

    def _charge_worm_bucket(self, cmd: HostIOCommand, is_worm: bool) -> None:
        if not is_worm or cmd.opcode != NVMeOpcode.WRITE:
            return
        if self.token_bucket_pages >= 1.0:
            self.token_bucket_pages -= 1.0
            return
        self.drive.stats.throttle_delay_ms += MS_PER_SEC / self.max_bucket_pages

    def _execute_slot(
        self,
        cmd: Optional[HostIOCommand],
        is_worm: bool,
        cold_trimmed: set[int],
        cold_mutated: set[int],
    ) -> Tuple[np.ndarray, bool]:
        if cmd is None:
            idle_feat = self.drive.execute_host_io(
                opcode=NVMeOpcode.IDLE_NOOP,
                worm_locked=is_worm,
                record_telemetry=True,
            )
            assert idle_feat is not None
            return idle_feat, False

        is_fmt = self._record_cmd_cold_impact(cmd, cold_trimmed, cold_mutated)
        self._charge_worm_bucket(cmd, is_worm)
        feat = self.drive.execute_host_io(
            opcode=cmd.opcode,
            lba=cmd.lba,
            payload_4k=cmd.payload_4k,
            worm_locked=is_worm,
            record_telemetry=True,
        )
        assert feat is not None
        return feat, is_fmt

    def _execute_window_batch(
        self, commands: Sequence[HostIOCommand]
    ) -> Tuple[np.ndarray, bool, int, int]:
        x_win = np.empty((SEQ_LEN, D_IN), dtype=np.int8)
        has_format_sanitize = False
        cold_trimmed: set[int] = set()
        cold_mutated: set[int] = set()
        is_worm = self.state == GuardState.RED
        num_cmds = len(commands)

        for step in range(SEQ_LEN):
            slot_cmd = commands[step] if step < num_cmds else None
            feat, is_fmt = self._execute_slot(
                slot_cmd, is_worm, cold_trimmed, cold_mutated
            )
            x_win[step] = feat
            if is_fmt:
                has_format_sanitize = True

        return x_win, has_format_sanitize, len(cold_trimmed), len(cold_mutated)

    def _infer_window_scores(self, x_win: np.ndarray) -> Tuple[int, int, int]:
        if isinstance(self.engine, CSsdGuardEngine):
            c_res = self.engine.infer_fast(x_win, update_state=True)
            logit_atk = int(c_res.logits[ATTACK_LOGIT_INDEX])
            prob_u16 = int(c_res.prob_attack_u16)
            pred_cls = int(c_res.predicted_class)
        else:
            py_res = self.engine.forward_window(x_win, update_state=True)
            logit_atk = int(py_res.logits[ATTACK_LOGIT_INDEX])
            prob_u16 = int(py_res.prob_u16)
            pred_cls = int(py_res.predicted_class)

        self.max_logit_seen = max(self.max_logit_seen, logit_atk)
        self.max_prob_u16_seen = max(self.max_prob_u16_seen, prob_u16)
        return logit_atk, prob_u16, pred_cls

    def _update_window_streaks(self, prob_u16: int, cold_mutated_count: int) -> None:
        at_red = prob_u16 >= PROB_RED_U16
        at_yellow = prob_u16 >= PROB_YELLOW_U16
        at_wiper_fast = prob_u16 >= PROB_WIPER_FAST_U16

        self.red_prob_streak = (self.red_prob_streak + 1) if at_red else 0
        self.below_yellow_streak = 0 if at_yellow else (self.below_yellow_streak + 1)
        if cold_mutated_count > 0 and at_yellow:
            self.yellow_cold_tainted = True
            self.yellow_strike_windows += int(at_wiper_fast)

    def _enter_yellow(self) -> None:
        self.drive.pin_shadow_snapshot(use_pre_window=True, lock_worm=False)
        self.state = GuardState.YELLOW
        self.below_yellow_streak = 0
        self.entered_yellow_count += 1
        if self.first_yellow_window is None:
            self.first_yellow_window = self.window_counter

    def _enter_red(self, use_pre_window: bool) -> None:
        self.drive.pin_shadow_snapshot(use_pre_window=use_pre_window, lock_worm=True)
        self.state = GuardState.RED
        self.bmc_mctp_alert = True
        self.entered_red_count += 1
        if self.first_red_window is None:
            self.first_red_window = self.window_counter
            self.oph_at_lockdown_pct = self.drive.op_headroom_pct

    def _advance_containment_state(
        self, prob_u16: int, instant_wiper_red: bool
    ) -> None:
        k_hit = self.red_prob_streak >= self.red_hysteresis_k
        if self.state == GuardState.GREEN:
            if k_hit or instant_wiper_red:
                self._enter_red(use_pre_window=True)
            elif prob_u16 >= PROB_YELLOW_U16:
                self._enter_yellow()
            return

        if self.state != GuardState.YELLOW:
            return

        op_low = self.drive.op_free_fraction_total < self.op_emergency_floor
        strikes_hit = self.yellow_strike_windows >= self.red_hysteresis_k
        if k_hit or strikes_hit or instant_wiper_red or op_low:
            self._enter_red(use_pre_window=False)
            return

        if self.below_yellow_streak >= self.yellow_release_m and not self.yellow_cold_tainted:
            self.drive.release_shadow_snapshot()
            self.state = GuardState.GREEN
            self.below_yellow_streak = 0
            self.yellow_strike_windows = 0

    def process_io_window(
        self, commands: Sequence[HostIOCommand]
    ) -> WindowTelemetryRecord:
        """Execute up to 128 host NVMe commands, infer attack risk, and update state."""
        assert len(commands) <= SEQ_LEN, f"Window batch {len(commands)} exceeds T={SEQ_LEN}"

        state_before = self.state
        self.drive.begin_io_window()

        replenish = self.max_bucket_pages * WINDOW_REPLENISH_FRAC
        self.token_bucket_pages = min(
            self.max_bucket_pages, self.token_bucket_pages + replenish
        )

        x_win, has_fmt, trim_cnt, mutated_cnt = self._execute_window_batch(commands)
        logit_atk, prob_u16, pred_cls = self._infer_window_scores(x_win)
        self._update_window_streaks(prob_u16, mutated_cnt)

        has_nuke = has_fmt or (trim_cnt >= self.mass_trim_threshold)
        instant_wiper_red = (prob_u16 >= PROB_WIPER_FAST_U16) and has_nuke
        self._advance_containment_state(prob_u16, instant_wiper_red)

        if self.state == GuardState.YELLOW:
            self.yellow_windows_total += 1
        elif self.state == GuardState.RED:
            self.red_windows_total += 1

        gc_trigger = self.drive.gc_low_watermark_blocks + GC_WATERMARK_PAD
        if len(self.drive.free_blocks) <= gc_trigger:
            self.drive.current_window_old_ppns.clear()
            self.drive.run_cold_first_gc(max_blocks=GC_BACKGROUND_BLOCKS)

        record = WindowTelemetryRecord(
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
        self.history.append(record)
        self.window_counter += 1
        return record

    def run_command_stream(
        self, stream: Sequence[HostIOCommand]
    ) -> List[WindowTelemetryRecord]:
        """Chunk an arbitrary-length command stream into 128-event windows and execute."""
        if not stream:
            return [self.process_io_window([])]

        records: List[WindowTelemetryRecord] = []
        for offset in range(0, len(stream), SEQ_LEN):
            batch = stream[offset : offset + SEQ_LEN]
            records.append(self.process_io_window(batch))
        return records

    def authenticated_rollback(self) -> Tuple[int, int, int]:
        """Perform cryptographic out-of-band rollback to `snapshot_L2P` and reset controller."""
        verified, total, ubl_bytes = self.drive.authenticated_rollback()
        self._clear_latches()
        self.engine.reset_state()
        return verified, total, ubl_bytes

    def confirmed_release(self) -> None:
        """Operator confirmation of a quarantine: keep the live map and resume I/O.

        The post-RED release path for legitimate in-place rewrites (recompression,
        restore-over-existing, snapshot commit). Without it, any such job is reverted by
        `authenticated_rollback`, which is the false-positive path measured in
        `live_testbench/test_inplace_benign_gate.py`. An unconfirmed RED still rolls back.
        """
        self.drive.release_snapshot_keep_live()
        self._clear_latches()
        self.bmc_mctp_alert = False
        self.engine.reset_state()
