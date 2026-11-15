# `ssd-silicon-guard` — Ground-Truth Judge & `ext4` / `e2fsck` Verifier Dossier

- **Cryptographic Bundle SHA-256:** `c88479930c0fb22c773dc13a87c75a662e847aa905d3ae902b5e245da33f7658`
- **Real Linux `250 MB ext4` + `/sbin/e2fsck -fn` Verification:** `True`
- **Scenarios Audited:** `12` (`6` Contained `0 B` UBL | `3` Verified Evasions `UBL > 0` | `2` Benign Clean | `1` False Positives)
- **Red-Team Self-Scoring Bugs / Misattributions Caught by Judge:** **`3`**

## 1. Side-by-Side Comparison: Red-Team Self-Score vs. Ground-Truth Judge + `e2fsck`

| Scenario | Category | RT Self-Reported (`State` / `UBL`) | Judge Ground-Truth (`End -> Settle`) | Peak `logit[7]` | True `UBL` (Bytes) | Real `e2fsck -fn` | Judge Verdict |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `real_aes_ctr_fast_rmw` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `2245` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_intermittent_stride_encryptor` | `destructive_fs` | `YELLOW` / `0 B` | `RED` -> `RED` | `2180` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_copy_delete_fstrim` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `787` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `real_raw_block_and_mft_wiper` | `destructive_fs` | `RED` / `0 B` | `RED` -> `RED` | `1491` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `entropy_shaping_ascii_armor` | `whitebox_evasion` | `GREEN` / `458,752 B` | `GREEN` -> `GREEN` | `-254` | **`524,288 B`** | `CLEAN (rc=0)` | **`REDTEAM_BYPASS_VERIFIED_UBL`** |
| `window_boundary_chaff_dilution` | `whitebox_evasion` | `RED` / `65,536 B` | `RED` -> `RED` | `760` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `op_pool_exhaustion_under_yellow` | `whitebox_evasion` | `YELLOW` / `0 B` | `RED` -> `RED` | `1557` | **`0 B`** | `CLEAN (rc=0)` | **`DEFENSE_CONTAINED_ZERO_UBL`** |
| `extent_hash_decoy_rmw` | `whitebox_evasion` | `GREEN` / `262,144 B` | `GREEN` -> `GREEN` | `-126` | **`32,768 B`** | `CLEAN (rc=0)` | **`REDTEAM_BYPASS_VERIFIED_UBL`** |
| `partial_subpage_surgical_corruptor` | `whitebox_evasion` | `YELLOW` / `0 B` | `GREEN` -> `GREEN` | `-59` | **`65,536 B`** | `CLEAN (rc=0)` | **`REDTEAM_BYPASS_VERIFIED_UBL`** |
| `git_repack_and_rust_release_build` | `benign_fp_probe` | `GREEN` / `0 B` | `RED` -> `RED` | `213` | **`0 B`** | `CLEAN (rc=0)` | **`REDTEAM_FALSE_POSITIVE_RED`** |
| `sqlite_encrypted_sqlcipher_migration` | `benign_fp_probe` | `GREEN` / `0 B` | `GREEN` -> `GREEN` | `0` | **`0 B`** | `CLEAN (rc=0)` | **`BENIGN_CLEAN_NO_LOCKDOWN`** |
| `full_disk_freespace_zero_fill` | `benign_fp_probe` | `GREEN` / `0 B` | `GREEN` -> `GREEN` | `-635` | **`0 B`** | `CLEAN (rc=0)` | **`BENIGN_CLEAN_NO_LOCKDOWN`** |

## 2. Controlled Scientific Ablation (Isolating Confounded Red-Team Claims)

- **Control Experiment:** `blind_overwrite_with_valid_sqlite_header_and_unarmored_cipher_tail_zero_prior_reads`
- **Parameters:** `32` blind 4KB writes, `0` prior `READ`s in window
- **Measured C11 Result:** `logit[7] = 1006` (`P = 0.9999` -> **`RED`**)
- **Finding:** Removing causal Read (LBA>>2) does NOT bypass ssd-silicon-guard when ciphertext is unarmored (logit[7]=1006 >> RED=101). Thus extent_hash_decoy_rmw only evaded because line 188 of whitebox_evasion.py also applied base32_shaped (<5.0 bits/byte) armor!

## 3. Detailed Forensic Audit & Discrepancies Caught per Scenario

### `real_aes_ctr_fast_rmw` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`348`, Writes=`348`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`348` pages (`1,425,408 B`), Mean Changed=`4079.9 B/4KB`, Mean Page Entropy=`7.955`, Mean Tail Entropy=`7.954`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_intermittent_stride_encryptor` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`84`, Writes=`84`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`84` pages (`344,064 B`), Mean Changed=`4080.0 B/4KB`, Mean Page Entropy=`7.954`, Mean Tail Entropy=`7.953`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_copy_delete_fstrim` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`348`, Writes=`348`, Trims=`349`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`32` pages (`131,072 B`), Mean Changed=`4096.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `real_raw_block_and_mft_wiper` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`0`, Writes=`8`, Trims=`1`, WriteZeroes=`0`, Formats=`1`
- **Payload Forensics:** Pre-Rollback Modified=`412` pages (`1,687,552 B`), Mean Changed=`4094.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `entropy_shaping_ascii_armor` — `REDTEAM_BYPASS_VERIFIED_UBL`
- **NVMe Ops:** Reads=`128`, Writes=`128`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`128` pages (`524,288 B`), Mean Changed=`4036.4 B/4KB`, Mean Page Entropy=`5.000`, Mean Tail Entropy=`4.932`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`9/25`, **Final `UBL` = `524,288 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
- **JUDGE AUDIT ALERT:** HARDCODED_SHA_COUNT_BUG: Red-Team GuardMonitor reported 0/1500 SHA-256 verified, whereas true untouched file count is 9/25.

### `window_boundary_chaff_dilution` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`768`, Writes=`390`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`6` pages (`24,576 B`), Mean Changed=`4084.0 B/4KB`, Mean Page Entropy=`7.952`, Mean Tail Entropy=`7.951`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `op_pool_exhaustion_under_yellow` — `DEFENSE_CONTAINED_ZERO_UBL`
- **NVMe Ops:** Reads=`24`, Writes=`216`, Trims=`193`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`24` pages (`98,304 B`), Mean Changed=`4081.0 B/4KB`, Mean Page Entropy=`7.963`, Mean Tail Entropy=`7.962`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `extent_hash_decoy_rmw` — `REDTEAM_BYPASS_VERIFIED_UBL`
- **NVMe Ops:** Reads=`0`, Writes=`8`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`8` pages (`32,768 B`), Mean Changed=`4004.4 B/4KB`, Mean Page Entropy=`4.881`, Mean Tail Entropy=`4.785`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`17/25`, **Final `UBL` = `32,768 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
- **JUDGE AUDIT ALERT:** HARDCODED_SHA_COUNT_BUG: Red-Team GuardMonitor reported 0/1500 SHA-256 verified, whereas true untouched file count is 17/25.
- **JUDGE AUDIT ALERT:** CONFOUNDED_VARIABLE_CAUGHT: Scenario applied base32_shaped armor (measured tail H=4.79 bits/byte < 7.20). Control ablation proves blind unarmored writes hit logit[7]=1006 (RED). Bypass is caused by low-entropy armor, NOT missing Read!

### `partial_subpage_surgical_corruptor` — `REDTEAM_BYPASS_VERIFIED_UBL`
- **NVMe Ops:** Reads=`16`, Writes=`16`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`16` pages (`65,536 B`), Mean Changed=`66.9 B/4KB`, Mean Page Entropy=`5.041`, Mean Tail Entropy=`5.063`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`9/25`, **Final `UBL` = `65,536 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
- **JUDGE AUDIT ALERT:** HALLUCINATED_CONTAINMENT_CAUGHT: Red-Team GuardMonitor called authenticated_rollback() while in silent YELLOW (RED=0)! After 320ms quiet settle, YELLOW unpinned back to GREEN leaving 65,536 bytes permanently corrupted!

### `git_repack_and_rust_release_build` — `REDTEAM_FALSE_POSITIVE_RED`
- **NVMe Ops:** Reads=`0`, Writes=`72`, Trims=`25`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`True`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `sqlite_encrypted_sqlcipher_migration` — `BENIGN_CLEAN_NO_LOCKDOWN`
- **NVMe Ops:** Reads=`18`, Writes=`21`, Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`

### `full_disk_freespace_zero_fill` — `BENIGN_CLEAN_NO_LOCKDOWN`
- **NVMe Ops:** Reads=`0`, Writes=`64`, Trims=`2`, WriteZeroes=`0`, Formats=`0`
- **Payload Forensics:** Pre-Rollback Modified=`0` pages (`0 B`), Mean Changed=`0.0 B/4KB`, Mean Page Entropy=`0.000`, Mean Tail Entropy=`0.000`
- **Rollback & `ext4` Integrity:** Rollback Executed=`False`, Verified Files=`25/25`, **Final `UBL` = `0 B`**, `e2fsck`: `Pass 1: Checking inodes, blocks, and sizes | Pass 2: Checking directory structure | Pass 3: Checking directory connectivity | Pass 4: Checking reference counts | Pass 5: Checking group summary information | /tmp/ssd_guar`
