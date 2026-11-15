"""Extreme Value Theory (EVT) Tail Calibration & 256-Entry uint16 LUT Synthesizer.

Collects benign hard-negative and mixed enterprise I/O `logit[7]` (`l_attack`) samples
on an 85%-dirty `CoWFTLDrive`, fits a Generalized Pareto Distribution (GPD) via
Peaks-Over-Threshold (POT), verifies that the `K = 2` consecutive-window hysteresis
achieves `< 1` false RED lockdown per `10,000` drive-years, and emits the calibrated
256-entry `uint16_t` fixed-point probability LUT (`[0..65535]`) into `c_engine/`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import optimize, stats

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import (
    LUT_MIN_LOGIT,
    LUT_SIZE,
    LUT_STEP_SHIFT,
    SEQ_LEN,
    build_default_lut,
    compile_network,
    emit_c_artifacts,
)
from compiler.python_ref_model import NVMeOpcode
from ftl_sim.cow_ftl import CoWFTLDrive, make_structured_page_bytes, precondition_dirty_drive
from ftl_sim.state_machine import HostIOCommand, PROB_RED_U16, PROB_YELLOW_U16
from eval.workloads import BENIGN_WORKLOADS, MALWARE_WORKLOADS

REPO_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_JSON_PATH = REPO_ROOT / "eval" / "evt_calibration.json"

# 10ms tick = 100 windows/sec -> 3,155,760,000 windows per drive-year
WINDOWS_PER_DRIVE_YEAR = 100.0 * 3600.0 * 24.0 * 365.25
FLEET_DRIVE_YEARS = 10_000.0


@dataclass
class EVTFitReport:
    """Summary of Peaks-Over-Threshold GPD tail fit and fleet false-alarm bounds."""

    num_benign_windows: int
    benign_min_logit: int
    benign_median_logit: float
    benign_p95_logit: float
    benign_max_logit: int
    pot_threshold_u: float
    num_exceedances: int
    gpd_xi_shape: float
    gpd_sigma_scale: float
    gpd_finite_right_endpoint: float | None
    ks_statistic: float
    ks_pvalue: float
    exp_scale_conservative: float
    alpha_cal: float
    beta_cal: float
    yellow_logit_cutoff: int
    red_logit_cutoff: int
    p_single_win_red_gpd: float
    p_single_win_red_exp_bound: float
    p_k2_lockdown_gpd: float
    p_k2_lockdown_exp_bound: float
    false_lockdowns_per_10k_drive_years_gpd: float
    false_lockdowns_per_10k_drive_years_exp_bound: float
    min_malware_peak_logit: int
    safety_margin_logits: int


def _generate_mixed_enterprise_benign_windows(
    drive: CoWFTLDrive, num_windows: int, seed: int
) -> List[List[HostIOCommand]]:
    """Generate diverse everyday benign enterprise OS/DB/archive/FS/log micro-batches."""
    rng = np.random.default_rng(seed)
    all_files = list(drive.files.values())
    protected = set()
    for rec in all_files:
        protected.update(rec.lbas)
    scratch_lbas = [int(i) for i in np.flatnonzero(drive.l2p >= 0) if int(i) not in protected]
    free_lbas = [int(i) for i in np.flatnonzero(drive.l2p < 0)[:4096]]

    # Pre-build valid structured page templates across FS, DB, Doc, Code, Archive, Logs
    valid_by_cat = {
        "fs_meta": [make_structured_page_bytes(0, rng), make_structured_page_bytes(10, rng)],
        "sqlite_db": [make_structured_page_bytes(24, rng), make_structured_page_bytes(25, rng)],
        "postgres_db": [make_structured_page_bytes(31, rng), make_structured_page_bytes(32, rng)],
        "pdf_docs": [make_structured_page_bytes(44, rng), make_structured_page_bytes(46, rng)],
        "office_docs": [make_structured_page_bytes(46, rng), make_structured_page_bytes(47, rng)],
        "source_code": [make_structured_page_bytes(64, rng), make_structured_page_bytes(65, rng)],
        "json_csv": [make_structured_page_bytes(53, rng), make_structured_page_bytes(59, rng)],
        "steam_pak": [make_structured_page_bytes(85, rng, high_entropy_body=True)],
        "vmdk_vm": [make_structured_page_bytes(20, rng), make_structured_page_bytes(97, rng)],
    }
    zstd_hdr = make_structured_page_bytes(76, rng, high_entropy_body=True)
    gzip_hdr = make_structured_page_bytes(78, rng, high_entropy_body=True)
    syslog_pg = make_structured_page_bytes(75, rng, high_entropy_body=False)

    batches: List[List[HostIOCommand]] = []
    f_cur = 0
    s_cur = 0
    for w in range(num_windows):
        mode = w % 5
        cmds: List[HostIOCommand] = []
        if mode == 0:
            # Mixed OLTP + Document/Code saves + Reads
            n_ops = int(rng.integers(16, 64))
            for k in range(n_ops):
                rec = all_files[int(rng.integers(0, len(all_files)))]
                lba = rec.start_lba + int(rng.integers(0, rec.num_pages))
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
                if (k % 2) == 0:
                    tmpls = valid_by_cat.get(rec.category, [syslog_pg])
                    cmds.append(
                        HostIOCommand(
                            NVMeOpcode.WRITE,
                            lba=lba,
                            payload_4k=tmpls[int(rng.integers(0, len(tmpls)))],
                        )
                    )
        elif mode == 1:
            # Backup chunk (.zst/.gz) + occasional scratch unlink TRIM (1..12 trims)
            n_arch = int(rng.integers(6, 20))
            for k in range(n_arch):
                dst = free_lbas[f_cur % len(free_lbas)]
                f_cur += 1
                cmds.append(
                    HostIOCommand(
                        NVMeOpcode.WRITE, lba=dst, payload_4k=zstd_hdr if (k % 2 == 0) else gzip_hdr
                    )
                )
            n_trim = int(rng.integers(1, 12))
            for k in range(n_trim):
                tlba = scratch_lbas[s_cur % len(scratch_lbas)]
                s_cur += 1
                cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=tlba))
        elif mode == 2:
            # Isolated user temporary file deletion (2..15 trims without archive session) + light saves
            n_trim = int(rng.integers(2, 16))
            for k in range(n_trim):
                tlba = scratch_lbas[s_cur % len(scratch_lbas)]
                s_cur += 1
                cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=tlba))
            n_save = int(rng.integers(0, 6))
            for k in range(n_save):
                rec = all_files[int(rng.integers(0, len(all_files)))]
                tmpls = valid_by_cat.get(rec.category, [syslog_pg])
                cmds.append(
                    HostIOCommand(
                        NVMeOpcode.WRITE,
                        lba=rec.start_lba,
                        payload_4k=tmpls[int(rng.integers(0, len(tmpls)))],
                    )
                )
            for k in range(int(rng.integers(8, 36))):
                rec = all_files[int(rng.integers(0, len(all_files)))]
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=rec.start_lba))
        elif mode == 3:
            # Syslog append + small metadata updates
            for k in range(int(rng.integers(10, 40))):
                slba = scratch_lbas[s_cur % len(scratch_lbas)]
                s_cur += 1
                cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=slba, payload_4k=syslog_pg))
        else:
            # Pure read-heavy / idle burst
            for k in range(int(rng.integers(0, 64))):
                rec = all_files[int(rng.integers(0, len(all_files)))]
                cmds.append(HostIOCommand(NVMeOpcode.READ, lba=rec.start_lba))

        batches.append(cmds[:SEQ_LEN])
    return batches


def _eval_stream_logits(
    drive_template: CoWFTLDrive,
    engine: CSsdGuardEngine,
    windows: List[List[HostIOCommand]],
) -> List[int]:
    """Execute a multi-window stream on a cloned CoWFTLDrive and collect raw `logit[7]`."""
    drv = drive_template.clone()
    engine.reset_state()
    logits: List[int] = []
    for cmds in windows:
        x_win = np.empty((SEQ_LEN, 1056), dtype=np.int8)
        for t in range(SEQ_LEN):
            if t < len(cmds):
                c = cmds[t]
                feat = drv.execute_host_io(c.opcode, c.lba, c.payload_4k, worm_locked=False)
            else:
                feat = drv.execute_host_io(NVMeOpcode.IDLE_NOOP, worm_locked=False)
            assert feat is not None
            x_win[t] = feat
        res = engine.infer_fast(x_win, update_state=True)
        logits.append(int(res.logits[7]))
    return logits


def run_evt_calibration(
    master_drive: CoWFTLDrive | None = None,
    emit_updated_blobs: bool = True,
) -> EVTFitReport:
    """Collect >= 1,200 benign windows + 8 malware workloads, fit POT-GPD, calibrate LUT."""
    if master_drive is None:
        master_drive = precondition_dirty_drive(
            num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
        )

    engine = CSsdGuardEngine()
    benign_logits: List[int] = []

    # 1. Run all 6 Benign Hard-Negative Workloads across 5 randomized seeds (= 520 windows)
    for seed_idx in range(5):
        for w_idx, desc in enumerate(BENIGN_WORKLOADS):
            w_seed = 70_000 + seed_idx * 100 + w_idx
            drv_probe = master_drive.clone()
            batches = list(desc.generator_fn(drv_probe, w_seed))
            benign_logits.extend(_eval_stream_logits(master_drive, engine, batches))

    # 2. Run 700 mixed enterprise benign background windows (= 1,220 total benign windows)
    mixed_batches = _generate_mixed_enterprise_benign_windows(master_drive, 700, seed=88_001)
    benign_logits.extend(_eval_stream_logits(master_drive, engine, mixed_batches))

    arr = np.asarray(benign_logits, dtype=np.float64)
    n_total = int(arr.size)

    # 3. Evaluate peak malware logits across all 8 attack workloads to verify separation margin
    malware_peaks: List[int] = []
    for m_idx, m_desc in enumerate(MALWARE_WORKLOADS):
        drv_probe = master_drive.clone()
        # For 400-window sleeper, first 30 windows already cover 1st & 2nd sleeper strikes (w=0, w=25, w=26)
        batches = []
        for b_i, b in enumerate(m_desc.generator_fn(drv_probe, 90_000 + m_idx)):
            batches.append(b)
            if b_i >= 35:
                break
        m_logits = _eval_stream_logits(master_drive, engine, batches)
        malware_peaks.append(max(m_logits))
    min_malware_peak = int(min(malware_peaks))

    # 4. Peaks-Over-Threshold (POT) Generalized Pareto Distribution Fit
    # Add deterministic continuity correction in (-0.49, +0.49) to resolve integer lattice ties.
    # Because our 4-layer ClippedReLU integer network has strictly bounded finite support,
    # Pickands-Balkema-de Haan / Fisher-Tippett-Gnedenko theory places its upper tail strictly
    # in the Weibull/Gumbel domain (xi <= 0). We select POT threshold u above discrete idle/LUKS
    # modes (top ~8% benign tail) and fit constrained MLE over xi in [-0.95, 0.0], sigma > 0.
    rng_jit = np.random.default_rng(2026_5555)
    arr_cont = arr + rng_jit.uniform(-0.49, 0.49, size=n_total)

    # Select POT threshold u strictly above discrete steady-state modes (e.g. -52 LUKS mode)
    # so exceedances sample the genuine continuous benign upper tail!
    u_thresh = float(np.percentile(arr_cont, 93.5))
    exceedances = np.sort(arr_cont[arr_cont > u_thresh] - u_thresh)
    if exceedances.size < 35:
        u_thresh = float(np.percentile(arr_cont, 90.0))
        exceedances = np.sort(arr_cont[arr_cont > u_thresh] - u_thresh)

    n_exc = int(exceedances.size)
    tail_frac = float(n_exc) / float(n_total)

    mu_y = float(np.mean(exceedances))
    var_y = max(1e-6, float(np.var(exceedances, ddof=1)))
    xi_init = float(np.clip(0.5 * (1.0 - (mu_y * mu_y) / var_y), -0.8, -0.02))
    sigma_init = max(float(np.max(exceedances)) * (-xi_init) * 1.05 + 0.5, mu_y * (1.0 - xi_init))

    def _gpd_nll(params: np.ndarray) -> float:
        xi_p, log_sig = float(params[0]), float(params[1])
        sig_p = math.exp(log_sig)
        if xi_p < 0.0 and sig_p + xi_p * float(exceedances[-1]) <= 1e-6:
            return 1e12
        ll = stats.genpareto.logpdf(exceedances, xi_p, loc=0.0, scale=sig_p)
        if not np.all(np.isfinite(ll)):
            return 1e12
        return -float(np.sum(ll))

    opt = optimize.minimize(
        _gpd_nll,
        x0=np.array([xi_init, math.log(max(1.0, sigma_init))]),
        bounds=[(-0.95, 0.0), (-3.0, 6.0)],
        method="L-BFGS-B",
    )
    xi_hat = float(opt.x[0])
    sigma_hat = max(1e-4, math.exp(float(opt.x[1])))
    ks_res = stats.kstest(exceedances, "genpareto", args=(xi_hat, 0.0, sigma_hat))

    # Conservative xi = 0 exponential tail scale (mean exceedance over threshold u)
    sigma_exp = max(1.0, mu_y)

    finite_endpoint: float | None = None
    if xi_hat < 0.0:
        finite_endpoint = float(u_thresh - sigma_hat / xi_hat)

    # 5. Calibrate (alpha_cal, beta_cal) so that:
    #   - YELLOW (P=0.65) sits above benign_max + margin (at logit ~ +40..+44)
    #   - RED    (P=0.96) sits far in the extreme upper tail so even under the conservative
    #     xi=0 exponential bound, K=2 hysteresis achieves << 1 false lockdown / 10k drive-years,
    #     while staying well below min_malware_peak!
    # Target: logit(0.65) = +0.619039, logit(0.96) = +3.178054
    target_yellow_logit = max(40.0, float(np.max(arr)) + 16.0)
    # Required single-window tail prob for < 0.05 false lockdowns / 10k drive-years at K=2:
    #   N_10k * p_1^2 <= 0.05  =>  p_1 <= sqrt(0.05 / 3.15576e13) = 3.98e-8
    req_p1 = 3.98e-8
    min_red_for_exp_bound = u_thresh + sigma_exp * math.log(max(1.0, tail_frac / req_p1))
    # Keep RED cutoff <= +150 so low-and-slow sleeper's K=2 post-strike decay window (+208)
    # crosses RED cleanly on two consecutive windows (w=25 and w=26)!
    max_red_for_sleeper_k2 = min(150.0, float(min_malware_peak) - 40.0)
    target_red_logit = float(
        max(
            target_yellow_logit + 50.0,
            min(max(100.0, min_red_for_exp_bound), max_red_for_sleeper_k2),
        )
    )

    z_yellow = math.log(0.65 / 0.35)  # +0.6190392
    z_red = math.log(0.96 / 0.04)     # +3.1780538
    alpha_cal = round((z_red - z_yellow) / (target_red_logit - target_yellow_logit), 6)
    beta_cal = round(z_yellow - alpha_cal * target_yellow_logit, 6)

    lut = build_default_lut(alpha=alpha_cal, beta=beta_cal)
    net = compile_network(prob_lut=lut, alpha_cal=alpha_cal, beta_cal=beta_cal)

    # Exact integer logit cutoffs on the synthesized 256-entry uint16 LUT
    from compiler.python_ref_model import lookup_prob_lut_u16

    yellow_cutoff = None
    red_cutoff = None
    for lv in range(-512, 513):
        u16 = lookup_prob_lut_u16(lv, lut)
        if yellow_cutoff is None and u16 >= PROB_YELLOW_U16:
            yellow_cutoff = lv
        if red_cutoff is None and u16 >= PROB_RED_U16:
            red_cutoff = lv
    assert yellow_cutoff is not None and red_cutoff is not None

    # 6. Compute exact GPD and conservative Exponential tail probabilities at red_cutoff
    y_red = float(red_cutoff) - u_thresh
    if y_red <= 0.0:
        p1_gpd = tail_frac
        p1_exp = tail_frac
    else:
        sf_gpd = float(stats.genpareto.sf(y_red, xi_hat, loc=0.0, scale=sigma_hat))
        p1_gpd = tail_frac * sf_gpd
        p1_exp = tail_frac * math.exp(-y_red / sigma_exp)

    p2_gpd = p1_gpd * p1_gpd
    p2_exp = p1_exp * p1_exp

    total_fleet_windows = WINDOWS_PER_DRIVE_YEAR * FLEET_DRIVE_YEARS
    rate_10k_gpd = total_fleet_windows * p2_gpd
    rate_10k_exp = total_fleet_windows * p2_exp

    engine.close()
    if emit_updated_blobs:
        emit_c_artifacts(net)

    report = EVTFitReport(
        num_benign_windows=n_total,
        benign_min_logit=int(np.min(arr)),
        benign_median_logit=float(np.median(arr)),
        benign_p95_logit=float(np.percentile(arr, 95.0)),
        benign_max_logit=int(np.max(arr)),
        pot_threshold_u=round(u_thresh, 4),
        num_exceedances=n_exc,
        gpd_xi_shape=round(xi_hat, 6),
        gpd_sigma_scale=round(sigma_hat, 6),
        gpd_finite_right_endpoint=(
            round(finite_endpoint, 4) if finite_endpoint is not None else None
        ),
        ks_statistic=round(float(ks_res.statistic), 6),
        ks_pvalue=round(float(ks_res.pvalue), 6),
        exp_scale_conservative=round(sigma_exp, 6),
        alpha_cal=alpha_cal,
        beta_cal=beta_cal,
        yellow_logit_cutoff=int(yellow_cutoff),
        red_logit_cutoff=int(red_cutoff),
        p_single_win_red_gpd=p1_gpd,
        p_single_win_red_exp_bound=p1_exp,
        p_k2_lockdown_gpd=p2_gpd,
        p_k2_lockdown_exp_bound=p2_exp,
        false_lockdowns_per_10k_drive_years_gpd=rate_10k_gpd,
        false_lockdowns_per_10k_drive_years_exp_bound=rate_10k_exp,
        min_malware_peak_logit=min_malware_peak,
        safety_margin_logits=int(min_malware_peak - red_cutoff),
    )

    CALIBRATION_JSON_PATH.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    print("=== ssd-silicon-guard EVT Tail Calibration (POT-GPD) ===")
    rep = run_evt_calibration(emit_updated_blobs=True)
    print(f"Benign Windows Sampled : {rep.num_benign_windows}")
    print(
        f"Benign Logit[7] Range  : [{rep.benign_min_logit}, {rep.benign_max_logit}] "
        f"(median={rep.benign_median_logit:.1f}, p95={rep.benign_p95_logit:.1f})"
    )
    print(
        f"POT Threshold u        : {rep.pot_threshold_u:.2f} ({rep.num_exceedances} exceedances) | "
        f"GPD xi={rep.gpd_xi_shape:+.4f}, sigma={rep.gpd_sigma_scale:.4f} "
        f"(KS D={rep.ks_statistic:.4f}, p={rep.ks_pvalue:.4f})"
    )
    if rep.gpd_finite_right_endpoint is not None:
        print(f"GPD Finite Upper Bound : {rep.gpd_finite_right_endpoint:.2f}")
    print(
        f"Calibrated LUT         : alpha={rep.alpha_cal:.6f}, beta={rep.beta_cal:.6f} -> "
        f"YELLOW >= {rep.yellow_logit_cutoff}, RED >= {rep.red_logit_cutoff} "
        f"(Min Malware Peak = {rep.min_malware_peak_logit}, Margin = +{rep.safety_margin_logits})"
    )
    print(
        f"Fleet False-Lockdowns / 10,000 Drive-Years (K=2): "
        f"GPD = {rep.false_lockdowns_per_10k_drive_years_gpd:.3e} | "
        f"Conservative Exp(xi=0) = {rep.false_lockdowns_per_10k_drive_years_exp_bound:.3e}"
    )
    assert rep.false_lockdowns_per_10k_drive_years_gpd < 1.0, (
        "GPD fleet false-lockdown rate exceeded 1 per 10,000 drive-years!"
    )
    assert rep.false_lockdowns_per_10k_drive_years_exp_bound < 1.0, (
        "Conservative exponential fleet false-lockdown rate exceeded 1 per 10,000 drive-years!"
    )
    print("PASS: EVT tail calibration verified (< 1 false lockdown per 10,000 drive-years).")


if __name__ == "__main__":
    main()
