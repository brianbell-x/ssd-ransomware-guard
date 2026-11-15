"""Extreme Value Theory (POT-GPD) tail calibration and uint16 LUT synthesis."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, make_dataclass
from itertools import cycle
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
from scipy import optimize, stats

from compiler.c_bridge import CSsdGuardEngine
from compiler.compile_weights import (
    D_IN,
    SEQ_LEN,
    build_default_lut,
    compile_network,
    emit_c_artifacts,
)
from compiler.python_ref_model import NVMeOpcode, lookup_prob_lut_u16
from eval.workloads import BENIGN_WORKLOADS, MALWARE_WORKLOADS
from ftl_sim.cow_ftl import (
    CoWFTLDrive,
    FileExtentRecord,
    make_structured_page_bytes,
    precondition_dirty_drive,
)
from ftl_sim.state_machine import HostIOCommand, PROB_RED_U16, PROB_YELLOW_U16

REPO_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_JSON_PATH = REPO_ROOT / "eval" / "evt_calibration.json"

WINDOWS_PER_DRIVE_YEAR = 100.0 * 3600.0 * 24.0 * 365.25
FLEET_DRIVE_YEARS = 10_000.0
ATTACK_LOGIT_IDX = 7

_EVT_GPD_RATE_KEY = "false_lockdowns_per_10k_drive_years_gpd"
_EVT_EXP_RATE_KEY = "false_lockdowns_per_10k_drive_years_exp_bound"

_EVT_REPORT_FIELDS = [
    ("num_benign_windows", int),
    ("benign_min_logit", int),
    ("benign_median_logit", float),
    ("benign_p95_logit", float),
    ("benign_max_logit", int),
    ("pot_threshold_u", float),
    ("num_exceedances", int),
    ("gpd_xi_shape", float),
    ("gpd_sigma_scale", float),
    ("gpd_finite_right_endpoint", float | None),
    ("ks_statistic", float),
    ("ks_pvalue", float),
    ("exp_scale_conservative", float),
    ("alpha_cal", float),
    ("beta_cal", float),
    ("yellow_logit_cutoff", int),
    ("red_logit_cutoff", int),
    ("p_single_win_red_gpd", float),
    ("p_single_win_red_exp_bound", float),
    ("p_k2_lockdown_gpd", float),
    ("p_k2_lockdown_exp_bound", float),
    (_EVT_GPD_RATE_KEY, float),
    (_EVT_EXP_RATE_KEY, float),
    ("min_malware_peak_logit", int),
    ("safety_margin_logits", int),
]

EVTFitReport = make_dataclass(
    "EVTFitReport",
    _EVT_REPORT_FIELDS,
    namespace={
        "__doc__": "Summary of POT-GPD tail fit and fleet false-alarm bounds.",
        "gpd_10k_rate": property(lambda self: getattr(self, _EVT_GPD_RATE_KEY)),
        "exp_10k_rate": property(lambda self: getattr(self, _EVT_EXP_RATE_KEY)),
    },
)
EVTFitReport.__module__ = __name__


@dataclass(frozen=True)
class _GPDTailFit:
    u_thresh: float
    num_exc: int
    tail_frac: float
    xi_hat: float
    sigma_hat: float
    sigma_exp: float
    finite_endpoint: float | None
    ks_stat: float
    ks_pval: float


_BENIGN_CAT_SIGS: Tuple[Tuple[str, Tuple[int, ...], bool], ...] = (
    ("fs_meta", (0, 10), False),
    ("sqlite_db", (24, 25), False),
    ("postgres_db", (31, 32), False),
    ("pdf_docs", (44, 46), False),
    ("office_docs", (46, 47), False),
    ("source_code", (64, 65), False),
    ("json_csv", (53, 59), False),
    ("steam_pak", (85,), True),
    ("vmdk_vm", (20, 97), False),
)


def _pick_file_page(
    rng: np.random.Generator,
    all_files: List[FileExtentRecord],
    valid_by_cat: Dict[str, List[bytes]],
    fallback_page: bytes,
    rec: FileExtentRecord,
) -> bytes:
    templates = valid_by_cat.get(rec.category, [fallback_page])
    return templates[int(rng.integers(0, len(templates)))]


def _mode_oltp_saves(
    rng: np.random.Generator,
    all_files: List[FileExtentRecord],
    valid_by_cat: Dict[str, List[bytes]],
    syslog_pg: bytes,
) -> List[HostIOCommand]:
    cmds: List[HostIOCommand] = []
    num_ops = int(rng.integers(16, 64))
    for step in range(num_ops):
        rec = all_files[int(rng.integers(0, len(all_files)))]
        lba = rec.start_lba + int(rng.integers(0, rec.num_pages))
        cmds.append(HostIOCommand(NVMeOpcode.READ, lba=lba))
        if (step % 2) == 0:
            page = _pick_file_page(rng, all_files, valid_by_cat, syslog_pg, rec)
            cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=lba, payload_4k=page))
    return cmds


def _mode_backup_trims(
    rng: np.random.Generator,
    free_ring: Iterator[int],
    scratch_ring: Iterator[int],
    zstd_hdr: bytes,
    gzip_hdr: bytes,
) -> List[HostIOCommand]:
    cmds: List[HostIOCommand] = []
    num_arch = int(rng.integers(6, 20))
    for step in range(num_arch):
        hdr = zstd_hdr if (step % 2 == 0) else gzip_hdr
        cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=next(free_ring), payload_4k=hdr))

    num_trim = int(rng.integers(1, 12))
    for _ in range(num_trim):
        cmds.append(HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=next(scratch_ring)))
    return cmds


def _mode_temp_deletes(
    rng: np.random.Generator,
    all_files: List[FileExtentRecord],
    scratch_ring: Iterator[int],
    valid_by_cat: Dict[str, List[bytes]],
    syslog_pg: bytes,
) -> List[HostIOCommand]:
    cmds = [
        HostIOCommand(NVMeOpcode.TRIM_DEALLOCATE, lba=next(scratch_ring))
        for _ in range(int(rng.integers(2, 16)))
    ]

    for _ in range(int(rng.integers(0, 6))):
        rec = all_files[int(rng.integers(0, len(all_files)))]
        page = _pick_file_page(rng, all_files, valid_by_cat, syslog_pg, rec)
        cmds.append(HostIOCommand(NVMeOpcode.WRITE, lba=rec.start_lba, payload_4k=page))

    for _ in range(int(rng.integers(8, 36))):
        rec = all_files[int(rng.integers(0, len(all_files)))]
        cmds.append(HostIOCommand(NVMeOpcode.READ, lba=rec.start_lba))
    return cmds


def _build_mixed_window(
    mode: int,
    rng: np.random.Generator,
    all_files: List[FileExtentRecord],
    free_ring: Iterator[int],
    scratch_ring: Iterator[int],
    valid_by_cat: Dict[str, List[bytes]],
    zstd_hdr: bytes,
    gzip_hdr: bytes,
    syslog_pg: bytes,
) -> List[HostIOCommand]:
    if mode == 0:
        return _mode_oltp_saves(rng, all_files, valid_by_cat, syslog_pg)
    if mode == 1:
        return _mode_backup_trims(rng, free_ring, scratch_ring, zstd_hdr, gzip_hdr)
    if mode == 2:
        return _mode_temp_deletes(
            rng, all_files, scratch_ring, valid_by_cat, syslog_pg
        )
    if mode == 3:
        return [
            HostIOCommand(NVMeOpcode.WRITE, lba=next(scratch_ring), payload_4k=syslog_pg)
            for _ in range(int(rng.integers(10, 40)))
        ]
    return [
        HostIOCommand(
            NVMeOpcode.READ,
            lba=all_files[int(rng.integers(0, len(all_files)))].start_lba,
        )
        for _ in range(int(rng.integers(0, 64)))
    ]


def _mixed_benign_windows(
    drive: CoWFTLDrive,
    num_windows: int,
    seed: int,
) -> List[List[HostIOCommand]]:
    """Generate diverse benign enterprise OS, DB, archive, FS, and log micro-batches."""
    rng = np.random.default_rng(seed)
    all_files = list(drive.files.values())
    protected = {lba for rec in all_files for lba in rec.lbas}
    mapped = np.flatnonzero(drive.l2p >= 0)
    scratch_ring = cycle([int(lba) for lba in mapped if int(lba) not in protected])
    free_ring = cycle([int(lba) for lba in np.flatnonzero(drive.l2p < 0)[:4096]])

    valid_by_cat = {
        cat: [
            make_structured_page_bytes(sig, rng, high_entropy_body=hi_ent)
            for sig in sigs
        ]
        for cat, sigs, hi_ent in _BENIGN_CAT_SIGS
    }
    zstd_hdr = make_structured_page_bytes(76, rng, high_entropy_body=True)
    gzip_hdr = make_structured_page_bytes(78, rng, high_entropy_body=True)
    syslog_pg = make_structured_page_bytes(75, rng, high_entropy_body=False)

    batches: List[List[HostIOCommand]] = []
    for win_idx in range(num_windows):
        cmds = _build_mixed_window(
            win_idx % 5,
            rng,
            all_files,
            free_ring,
            scratch_ring,
            valid_by_cat,
            zstd_hdr,
            gzip_hdr,
            syslog_pg,
        )
        batches.append(cmds[:SEQ_LEN])
    return batches


def _step_host_io(
    drv: CoWFTLDrive,
    cmds: List[HostIOCommand],
    slot: int,
) -> np.ndarray:
    if slot >= len(cmds):
        feat = drv.execute_host_io(NVMeOpcode.IDLE_NOOP, worm_locked=False)
        assert feat is not None
        return feat
    cmd = cmds[slot]
    feat = drv.execute_host_io(cmd.opcode, cmd.lba, cmd.payload_4k, worm_locked=False)
    assert feat is not None
    return feat


def _eval_stream_logits(
    drive_template: CoWFTLDrive,
    engine: CSsdGuardEngine,
    windows: List[List[HostIOCommand]],
) -> List[int]:
    """Execute a multi-window stream on a cloned drive and collect attack logits."""
    drv = drive_template.clone()
    engine.reset_state()
    logits: List[int] = []

    for cmds in windows:
        drv.begin_io_window()
        x_win = np.empty((SEQ_LEN, D_IN), dtype=np.int8)
        for slot in range(SEQ_LEN):
            x_win[slot] = _step_host_io(drv, cmds, slot)
        res = engine.infer_fast(x_win, update_state=True)
        logits.append(int(res.logits[ATTACK_LOGIT_IDX]))
    return logits


def _collect_calibration_logits(
    master_drive: CoWFTLDrive,
    engine: CSsdGuardEngine,
) -> Tuple[np.ndarray, int]:
    benign_logits: List[int] = []
    for seed_idx in range(5):
        for w_idx, desc in enumerate(BENIGN_WORKLOADS):
            w_seed = 70_000 + seed_idx * 100 + w_idx
            batches = list(desc.generator_fn(master_drive.clone(), w_seed))
            benign_logits.extend(_eval_stream_logits(master_drive, engine, batches))

    mixed_batches = _mixed_benign_windows(master_drive, 700, seed=88_001)
    benign_logits.extend(_eval_stream_logits(master_drive, engine, mixed_batches))

    malware_peaks: List[int] = []
    for m_idx, m_desc in enumerate(MALWARE_WORKLOADS):
        drv_probe = master_drive.clone()
        batches: List[List[HostIOCommand]] = []
        for b_idx, batch in enumerate(m_desc.generator_fn(drv_probe, 90_000 + m_idx)):
            batches.append(batch)
            if b_idx >= 35:
                break
        malware_peaks.append(max(_eval_stream_logits(master_drive, engine, batches)))

    return np.asarray(benign_logits, dtype=np.float64), int(min(malware_peaks))


def _fit_pot_gpd_tail(arr: np.ndarray) -> _GPDTailFit:
    # Continuity jitter in (-0.49, +0.49) breaks integer lattice ties; bounded ClippedReLU
    # support restricts the upper tail to the Weibull/Gumbel domain (xi <= 0).
    rng_jit = np.random.default_rng(2026_5555)
    arr_cont = arr + rng_jit.uniform(-0.49, 0.49, size=int(arr.size))

    u_thresh = float(np.percentile(arr_cont, 93.5))
    exceedances = np.sort(arr_cont[arr_cont > u_thresh] - u_thresh)
    if exceedances.size < 35:
        u_thresh = float(np.percentile(arr_cont, 90.0))
        exceedances = np.sort(arr_cont[arr_cont > u_thresh] - u_thresh)

    num_exc = int(exceedances.size)
    tail_frac = float(num_exc) / float(arr.size)
    mu_exc = float(np.mean(exceedances))
    var_exc = max(1e-6, float(np.var(exceedances, ddof=1)))
    xi_init = float(np.clip(0.5 * (1.0 - (mu_exc * mu_exc) / var_exc), -0.8, -0.02))
    sigma_init = max(
        float(np.max(exceedances)) * (-xi_init) * 1.05 + 0.5,
        mu_exc * (1.0 - xi_init),
    )

    def _gpd_nll(params: np.ndarray) -> float:
        xi_val, log_sig = float(params[0]), float(params[1])
        sig_val = math.exp(log_sig)
        if xi_val < 0.0 and sig_val + xi_val * float(exceedances[-1]) <= 1e-6:
            return 1e12
        log_lik = stats.genpareto.logpdf(exceedances, xi_val, loc=0.0, scale=sig_val)
        if not np.all(np.isfinite(log_lik)):
            return 1e12
        return -float(np.sum(log_lik))

    opt = optimize.minimize(
        _gpd_nll,
        x0=np.array([xi_init, math.log(max(1.0, sigma_init))]),
        bounds=[(-0.95, 0.0), (-3.0, 6.0)],
        method="L-BFGS-B",
    )
    xi_hat = float(opt.x[0])
    sigma_hat = max(1e-4, math.exp(float(opt.x[1])))
    ks_res = stats.kstest(exceedances, "genpareto", args=(xi_hat, 0.0, sigma_hat))
    endpoint = float(u_thresh - sigma_hat / xi_hat) if xi_hat < 0.0 else None

    return _GPDTailFit(
        u_thresh=u_thresh,
        num_exc=num_exc,
        tail_frac=tail_frac,
        xi_hat=xi_hat,
        sigma_hat=sigma_hat,
        sigma_exp=max(1.0, mu_exc),
        finite_endpoint=endpoint,
        ks_stat=float(ks_res.statistic),
        ks_pval=float(ks_res.pvalue),
    )


def _find_lut_cutoffs(lut: np.ndarray) -> Tuple[int, int]:
    yellow_cutoff = None
    red_cutoff = None
    for logit_val in range(-512, 513):
        prob_u16 = lookup_prob_lut_u16(logit_val, lut)
        if yellow_cutoff is None and prob_u16 >= PROB_YELLOW_U16:
            yellow_cutoff = logit_val
        if red_cutoff is None and prob_u16 >= PROB_RED_U16:
            red_cutoff = logit_val
    assert yellow_cutoff is not None and red_cutoff is not None
    return yellow_cutoff, red_cutoff


def run_evt_calibration(
    master_drive: CoWFTLDrive | None = None,
    emit_updated_blobs: bool = True,
) -> EVTFitReport:
    """Sample >= 1,200 benign windows + 8 attacks, fit POT-GPD, and calibrate LUT."""
    if master_drive is None:
        master_drive = precondition_dirty_drive(
            num_lbas=64_000, op_ratio=0.25, pages_per_block=64, seed=2026_0850
        )

    engine = CSsdGuardEngine()
    arr, min_malware_peak = _collect_calibration_logits(master_drive, engine)
    engine.close()

    fit = _fit_pot_gpd_tail(arr)

    # Calibrate (alpha, beta) so K=2 hysteresis achieves < 0.05 false lockdowns per 10k
    # drive-years (p_1 <= 3.98e-8) while keeping RED <= +150 for sleeper decay windows.
    target_yellow = max(40.0, float(np.max(arr)) + 16.0)
    req_p1 = 3.98e-8
    min_red_exp = fit.u_thresh + fit.sigma_exp * math.log(
        max(1.0, fit.tail_frac / req_p1)
    )
    max_red_sleeper = min(150.0, float(min_malware_peak) - 40.0)
    target_red = float(
        max(target_yellow + 50.0, min(max(100.0, min_red_exp), max_red_sleeper))
    )

    z_yellow = math.log(0.65 / 0.35)
    z_red = math.log(0.96 / 0.04)
    alpha_cal = round((z_red - z_yellow) / (target_red - target_yellow), 6)
    beta_cal = round(z_yellow - alpha_cal * target_yellow, 6)

    lut = build_default_lut(alpha=alpha_cal, beta=beta_cal)
    net = compile_network(prob_lut=lut, alpha_cal=alpha_cal, beta_cal=beta_cal)
    yellow_cutoff, red_cutoff = _find_lut_cutoffs(lut)

    y_red = float(red_cutoff) - fit.u_thresh
    if y_red <= 0.0:
        p1_gpd = fit.tail_frac
        p1_exp = fit.tail_frac
    else:
        sf_gpd = float(
            stats.genpareto.sf(y_red, fit.xi_hat, loc=0.0, scale=fit.sigma_hat)
        )
        p1_gpd = fit.tail_frac * sf_gpd
        p1_exp = fit.tail_frac * math.exp(-y_red / fit.sigma_exp)

    p2_gpd = p1_gpd * p1_gpd
    p2_exp = p1_exp * p1_exp
    fleet_windows = WINDOWS_PER_DRIVE_YEAR * FLEET_DRIVE_YEARS

    if emit_updated_blobs:
        emit_c_artifacts(net)

    endpoint_val = (
        round(fit.finite_endpoint, 4) if fit.finite_endpoint is not None else None
    )
    report = EVTFitReport(
        int(arr.size),
        int(np.min(arr)),
        float(np.median(arr)),
        float(np.percentile(arr, 95.0)),
        int(np.max(arr)),
        round(fit.u_thresh, 4),
        fit.num_exc,
        round(fit.xi_hat, 6),
        round(fit.sigma_hat, 6),
        endpoint_val,
        round(fit.ks_stat, 6),
        round(fit.ks_pval, 6),
        round(fit.sigma_exp, 6),
        alpha_cal,
        beta_cal,
        int(yellow_cutoff),
        int(red_cutoff),
        p1_gpd,
        p1_exp,
        p2_gpd,
        p2_exp,
        fleet_windows * p2_gpd,
        fleet_windows * p2_exp,
        min_malware_peak,
        int(min_malware_peak - red_cutoff),
    )

    CALIBRATION_JSON_PATH.write_text(
        json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8"
    )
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
        f"POT Threshold u        : {rep.pot_threshold_u:.2f} "
        f"({rep.num_exceedances} exceedances) | "
        f"GPD xi={rep.gpd_xi_shape:+.4f}, sigma={rep.gpd_sigma_scale:.4f} "
        f"(KS D={rep.ks_statistic:.4f}, p={rep.ks_pvalue:.4f})"
    )
    if rep.gpd_finite_right_endpoint is not None:
        print(f"GPD Finite Upper Bound : {rep.gpd_finite_right_endpoint:.2f}")

    print(
        f"Calibrated LUT         : alpha={rep.alpha_cal:.6f}, beta={rep.beta_cal:.6f} -> "
        f"YELLOW >= {rep.yellow_logit_cutoff}, RED >= {rep.red_logit_cutoff} "
        f"(Min Malware Peak = {rep.min_malware_peak_logit}, "
        f"Margin = +{rep.safety_margin_logits})"
    )
    print(
        f"Fleet False-Lockdowns / 10,000 Drive-Years (K=2): "
        f"GPD = {rep.gpd_10k_rate:.3e} | "
        f"Conservative Exp(xi=0) = {rep.exp_10k_rate:.3e}"
    )

    assert rep.gpd_10k_rate < 1.0, (
        "GPD fleet false-lockdown rate exceeded 1 per 10,000 drive-years!"
    )
    assert rep.exp_10k_rate < 1.0, (
        "Conservative exponential fleet rate exceeded 1 per 10,000 drive-years!"
    )
    print("PASS: EVT tail calibration verified (< 1 false lockdown / 10k drive-years).")


if __name__ == "__main__":
    main()
