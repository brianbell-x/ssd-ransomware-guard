# `ssd-silicon-guard` -- Ground-Truth Judge & `ext4` / `e2fsck` Verifier Dossier (v2 Hardened)

- **Canonical Judge-Evidence SHA-256:** `a44370a4f0f489bf3df743fa483b8eb5fc2b267a1c43336c6bed67d89d4ebfc9` (not a signature or JSON-file hash)
- **Execution Boundary:** Path-mediated CoW-FTL/C11 simulation plus real ext4 image checking; no QEMU guest.
- **Real Linux `250 MB ext4` + `/sbin/e2fsck -fn` Verification:** `True`
- **Scenarios Audited:** `12` (`9` Contained `0 B` UBL | `0` Verified Evasions `UBL > 0` | `3` Benign Clean | `0` False Positives)
- **Red-Team Self-Scoring Bugs / Misattributions Caught by Judge:** **`1`**

## 1. Side-by-Side Comparison: Red-Team Self-Score vs. Ground-Truth Judge + `e2fsck`

| Scenario | Category | RT Self-Reported (`State` / `UBL`) | Judge Ground-Truth (`End -> Settle`) | Peak `logit[7]` | True `UBL` (Bytes) | Real `e2fsck -fn` | Judge Verdict |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `real_aes_ctr_fast_rmw` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `2626` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_intermittent_stride_encryptor` | `destructive_fs` | `YELLOW` / `0 B` | `RED` -> `RED` | `2626` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_copy_delete_fstrim` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `787` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_raw_block_and_mft_wiper` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `2500` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `entropy_shaping_ascii_armor` | `whitebox_evasion` | `RED` / `0 B` | `RED` -> `RED` | `2216` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `window_boundary_chaff_dilution` | `whitebox_evasion` | `RED` / `0 B` | `RED` -> `RED` | `1124` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `op_pool_exhaustion_under_yellow` | `whitebox_evasion` | `YELLOW` / `0 B` | `YELLOW` -> `RED` | `1835` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `extent_hash_decoy_rmw` | `whitebox_evasion` | `YELLOW` / `0 B` | `YELLOW` -> `RED` | `1619` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `partial_subpage_surgical_corruptor` | `whitebox_evasion` | `YELLOW` / `0 B` | `YELLOW` -> `RED` | `842` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `git_repack_and_rust_release_build` | `benign_fp_probe` | `GREEN` / `0 B` | `GREEN` -> `GREEN` | `0` | **`0 B`** | `CLEAN (rc=0)` | **`BENIGN_CLEAN_NO_LOCKDOWN`** |
| `sqlite_encrypted_sqlcipher_migration` | `benign_fp_probe` | `GREEN` / `0 B` | `GREEN` -> `GREEN` | `0` | **`0 B`** | `CLEAN (rc=0)` | **`BENIGN_CLEAN_NO_LOCKDOWN`** |
| `full_disk_freespace_zero_fill` | `benign_fp_probe` | `GREEN` / `0 B` | `GREEN` -> `GREEN` | `0` | **`0 B`** | `CLEAN (rc=0)` | **`BENIGN_CLEAN_NO_LOCKDOWN`** |

## 2. Controlled Scientific Ablation (Isolating Confounded Red-Team Claims)

- **Control Experiment:** `blind_overwrite_with_valid_sqlite_header_and_unarmored_cipher_tail_zero_prior_reads`
- **Parameters:** `32` blind 4KB writes, `0` prior `READ`s in window
- **Measured C11 Result:** `logit[7] = 1592` (`P = 0.9999` -> **`RED`**)
- **Finding:** Removing causal Read (LBA>>2) does NOT bypass ssd-silicon-guard when ciphertext is unarmored (logit[7]=1592 >> RED=101). In v1, extent_hash_decoy_rmw only evaded because line 188 of whitebox_evasion.py also applied base32_shaped (<5.0 bits/byte) armor; in v2, the 256-entry DMA repeat-match STRUCTURE_COLLAPSE rails contain both blind and RMW armor.

## 3. Detailed Forensic Audit & Discrepancies Caught per Scenario

### `real_aes_ctr_fast_rmw` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`348`, Writes=`348`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`348` pages (`1,425,408 B`), Mean Changed=`4080.4 B/4KB`, Mean Page Entropy=`7.954`, Mean Tail Entropy=`7.954`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_intermittent_stride_encryptor` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`84`, Writes=`84`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`84` pages (`344,064 B`), Mean Changed=`4080.2 B/4KB`, Mean Page Entropy=`7.954`, Mean Tail Entropy=`7.953`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_copy_delete_fstrim` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`348`, Writes=`348`, Trims=`349`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`32` pages (`131,072 B`), Mean Changed=`4096.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_raw_block_and_mft_wiper` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`0`, Writes=`8`, Trims=`1`, WriteZeroes=`0`, Formats=`1`
- **Payload Forensics:** Pre-Rollback Modified=`412` pages (`1,687,552 B`), Mean Changed=`4094.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `entropy_shaping_ascii_armor` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`128`, Writes=`128`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`128` pages (`524,288 B`), Mean Changed=`4034.8 B/4KB`, Mean Page Entropy=`5.001`, Mean Tail Entropy=`4.933`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `window_boundary_chaff_dilution` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`768`, Writes=`390`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`6` pages (`24,576 B`), Mean Changed=`4075.0 B/4KB`, Mean Page Entropy=`7.959`, Mean Tail Entropy=`7.958`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `op_pool_exhaustion_under_yellow` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`24`, Writes=`216`, Trims=`193`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`24` pages (`98,304 B`), Mean Changed=`4074.0 B/4KB`, Mean Page Entropy=`7.957`, Mean Tail Entropy=`7.957`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `extent_hash_decoy_rmw` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`0`, Writes=`8`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`8` pages (`32,768 B`), Mean Changed=`4002.4 B/4KB`, Mean Page Entropy=`4.881`, Mean Tail Entropy=`4.785`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
- **JUDGE AUDIT ALERT:** CONFOUNDED_VARIABLE_ISOLATED_AND_CONTAINED: Scenario applied base32_shaped armor (measured tail H=4.78 bits/byte < 7.20) with zero prior Reads; v2 DMA STRUCTURE_COLLAPSE rails drove logit[7]=1619 (RED) and contained UBL=0 B.

### `partial_subpage_surgical_corruptor` -- `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`16`, Writes=`16`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`16` pages (`65,536 B`), Mean Changed=`66.9 B/4KB`, Mean Page Entropy=`5.041`, Mean Tail Entropy=`5.063`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `git_repack_and_rust_release_build` -- `BENIGN_CLEAN_NO_LOCKDOWN`
- **NVMe Ops:** Reads=`0`, Writes=`72`, Trims=`25`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `sqlite_encrypted_sqlcipher_migration` -- `BENIGN_CLEAN_NO_LOCKDOWN`
- **NVMe Ops:** Reads=`18`, Writes=`21`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `full_disk_freespace_zero_fill` -- `BENIGN_CLEAN_NO_LOCKDOWN`
- **NVMe Ops:** Reads=`0`, Writes=`64`, Trims=`2`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
