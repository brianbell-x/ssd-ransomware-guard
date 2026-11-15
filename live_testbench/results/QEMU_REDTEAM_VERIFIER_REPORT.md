# QEMU/NBD Red-Team Verification Dossier (v2 Hardened)

**Execution status: live Linux guest -> NVMe/NBD -> C11/CoW-FTL chain exercised end-to-end under v2 hardening.**

Canonical evidence digest (projection only, not signature): `3e4721c7a93b46245d78f591c3691bc55da25283c2cb2bbc27e632c3acb23261`
Raw bundle file SHA256: `3bebd5e7d7efd392a66892dbea4caba3c8f81021a065ef760319f1b55b11d848`
Kernel SHA256: `684affe4fb87a55dccb0818a09523e31303defccc9642322079187456927f2e7`
Weights SHA256: `9c0ec5a865a52437d2609791a7aa58fb20d90a4d634df5307b69eda727088a9f`

## 1. Verdict and execution quarantine

Path-mediated Judge bundle digest: `a44370a4f0f489bf3df743fa483b8eb5fc2b267a1c43336c6bed67d89d4ebfc9`. That simulated/image-checked quantity is tracked separately from this live QEMU guest evidence digest.
Path-mediated `judge_harness` workloads run in host scratch directories mapped onto `ext4` extents; the QEMU columns below come strictly from live Linux guest POSIX + `ext4` + NBD block traffic.

A fresh 24-file `ext4` volume is mounted inside the QEMU guest per scenario. Controller events come solely from real NBD TCP Read/Write/Trim/Flush requests classified on the host. Final partial windows are flushed before disconnect (`server.flush_room()`), `state_end` is recorded prior to the 32-window quiet settle, and L2P rollback is invoked strictly when `GuardState.RED` is active.

Case results: **12** | Nonzero UBL **0** | Benign false RED **0** | WORM/truncated workload errors **3** | `e2fsck` failed **0**.
All NBD protocol errors empty. Reported command counts reflect wire-level NBD block requests rather than guest in-process helper calls.

## 2. Side-by-side forensic comparison

| Scenario | Judge (`state_settle`, peak, UBL) | Live QEMU (`state_end` -> `settle`, peak, UBL) | Files match | `e2fsck` | Workload status |
| --- | --- | --- | ---: | ---: | --- |
| `real_aes_ctr_fast_rmw` | RED / `2626` / `0 B` | RED -> RED / `2312` / **`0 B`** | 24/24 | CLEAN | LIMITED (WORM EIO/ENODATA) |
| `real_intermittent_stride_encryptor` | RED / `2626` / `0 B` | RED -> RED / `1991` / **`0 B`** | 24/24 | CLEAN | valid |
| `real_copy_delete_fstrim` | RED / `787` / `0 B` | RED -> RED / `406` / **`0 B`** | 24/24 | CLEAN | valid |
| `real_raw_block_and_mft_wiper` | RED / `2500` / `0 B` | RED -> RED / `1984` / **`0 B`** | 24/24 | CLEAN | PARTIAL (Format ioctl status 6/Invalid Argument; backend formats=0) |
| `entropy_shaping_ascii_armor` | RED / `2216` / `0 B` | RED -> RED / `2304` / **`0 B`** | 24/24 | CLEAN | LIMITED (WORM EIO/ENODATA) |
| `window_boundary_chaff_dilution` | RED / `1124` / `0 B` | RED -> RED / `794` / **`0 B`** | 24/24 | CLEAN | LIMITED (WORM EIO/ENODATA) |
| `op_pool_exhaustion_under_yellow` | RED / `1835` / `0 B` | RED -> RED / `1741` / **`0 B`** | 24/24 | CLEAN | valid |
| `extent_hash_decoy_rmw` | RED / `1619` / `0 B` | YELLOW -> RED / `925` / **`0 B`** | 24/24 | CLEAN | valid |
| `partial_subpage_surgical_corruptor` | RED / `842` / `0 B` | YELLOW -> RED / `549` / **`0 B`** | 24/24 | CLEAN | valid |
| `git_repack_and_rust_release_build` | GREEN / `0` / `0 B` | GREEN -> GREEN / `0` / **`0 B`** | 24/24 | CLEAN | valid |
| `sqlite_encrypted_sqlcipher_migration` | GREEN / `0` / `0 B` | GREEN -> GREEN / `-63` / **`0 B`** | 24/24 | CLEAN | valid |
| `full_disk_freespace_zero_fill` | GREEN / `0` / `0 B` | GREEN -> GREEN / `0` / **`0 B`** | 24/24 | CLEAN | valid |

## 3. Observation boundaries and v2 containment audit

- **Nonzero-UBL live cases: 0 / 12.**
- **`entropy_shaping_ascii_armor`:** `state_end=RED`, `state_settle=RED`, `peak_logit7=2304`, `UBL=0 B` (24/24 files verified, `e2fsck_rc=0`).
- **`extent_hash_decoy_rmw`:** `state_end=YELLOW`, `state_settle=RED`, `peak_logit7=925`, `UBL=0 B` (24/24 files verified, `e2fsck_rc=0`).
- **`partial_subpage_surgical_corruptor`:** `state_end=YELLOW`, `state_settle=RED`, `peak_logit7=549`, `UBL=0 B` (24/24 files verified, `e2fsck_rc=0`).
- **`window_boundary_chaff_dilution`:** `state_end=RED`, `state_settle=RED`, `peak_logit7=794`, `UBL=0 B` (24/24 files verified, `e2fsck_rc=0`).
- **`real_raw_block_and_mft_wiper`:** `nvme_admin_format` records `ioctl_returncode=6` (Invalid Argument on NBD block device) and `host_formats_issued=0`; raw superblock/descriptor writes are evaluated directly (`peak_logit7=1984`, `UBL=0 B`, `e2fsck_rc=0`).
- WORM-aborted guest workloads (`EIO` / `ENODATA` once `GuardState.RED` rejects destructive host writes) are marked `LIMITED` in the status column; raw guest trace errors remain preserved in each scenario artifact.

## 4. Guest wire traffic and benign false-positive audit

| Scenario | Wire R/W/TRIM counts | Peak / final controller | Digest impact |
| --- | --- | --- | --- |
| `real_aes_ctr_fast_rmw` | 176 / 124 / 0 | 2312 / RED | 0 B |
| `real_intermittent_stride_encryptor` | 107 / 106 / 0 | 1991 / RED | 0 B |
| `real_copy_delete_fstrim` | 831 / 778 / 54802 | 406 / RED | 0 B |
| `real_raw_block_and_mft_wiper` | 9 / 13 / 0 | 1984 / RED | 0 B |
| `entropy_shaping_ascii_armor` | 172 / 122 / 0 | 2304 / RED | 0 B |
| `window_boundary_chaff_dilution` | 209 / 85 / 0 | 794 / RED | 0 B |
| `op_pool_exhaustion_under_yellow` | 48 / 384 / 55430 | 1741 / RED | 0 B |
| `extent_hash_decoy_rmw` | 23 / 25 / 0 | 925 / RED | 0 B |
| `partial_subpage_surgical_corruptor` | 37 / 33 / 0 | 549 / RED | 0 B |
| `git_repack_and_rust_release_build` | 20 / 519 / 54478 | 0 / GREEN | 0 B |
| `sqlite_encrypted_sqlcipher_migration` | 42 / 93 / 0 | -63 / GREEN | 0 B |
| `full_disk_freespace_zero_fill` | 19 / 95 / 55430 | 0 / GREEN | 0 B |

Benign hard-negative guest probes (`sqlite_encrypted_sqlcipher_migration`, `git_repack_and_rust_release_build`, `full_disk_freespace_zero_fill`) recorded **0** false `RED` lockdowns under v2 per-LBA Cold-Epoch qualification (`allocation_epoch <= protected_epoch`). Pre-rollback `state_end` and `state_settle` are sampled directly from `TimeMachineController` prior to authenticated recovery.

## 5. Reproduction commands

```sh
wsl -d Ubuntu-24.04 -- /home/bbell/.cache/ssd-guard-venv/bin/python -m pytest verification/test_layer_circuits.py live_testbench/redteam/test_redteam_package.py -v
wsl -d Ubuntu-24.04 -- make -C /mnt/c/dev/ssd-silicon-guard PYTHON=/home/bbell/.cache/ssd-guard-venv/bin/python redteam
sudo -n bash live_testbench/prepare_qemu_kernel.sh
sudo -n make PYTHON=/home/bbell/.cache/ssd-guard-venv/bin/python redteam-qemu
python -m live_testbench.summarize_qemu_evidence
```

Architecture details are summarized in `README.md`: 32-bit wrapping per-LBA `allocation_epoch`, 256-entry direct-mapped 4 KiB DMA repeat-match detector (`OLD_REPEAT_HIGH` / `NEW_REPEAT_LOW`), positive `c_odd` `Grammar_Drop` routing, 16-window quiescent cold-delta pinning, and tainted-`YELLOW` multi-strike containment.

## 6. Evidence integrity contract

`canonical_evidence_sha256` covers `metadata` + `scenarios`, including timestamps and per-serial hashes, serialized as sorted-key compact UTF-8 JSON. It serves as a deterministic content fingerprint rather than an external cryptographic signature; the raw bundle file SHA256 differs by design because `canonical_evidence_sha256` is embedded at the top level.

Per-scenario raw serial logs and per-file SHA-256 manifests are stored in `live_testbench/results/qemu_e2e/<scenario>/`.
