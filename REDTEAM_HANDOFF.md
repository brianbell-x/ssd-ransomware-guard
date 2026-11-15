# Independent Verification & v2 Hardening Brief for Larger Red-Team Model (`ssd-silicon-guard`)

## 1. Current State & Why You Are Reviewing This

1. **Blue-Team Baseline (`compiler/`, `c_engine/`, `ftl_sim/`, `verification/`, `eval/`):**
   - Complete `361,984`-ternary-weight (`88.375 KB`) analytical C11 inference engine (`ssd_guard.c`) and Copy-on-Write (CoW) FTL simulator (`cow_ftl.py`, `state_machine.py`), verified by 12 circuit/parity tests and 4 `UNSAT` Z3 theorems (`EVAL_REPORT.md`).
2. **First-Pass Red-Team Builder Output (`live_testbench/redteam/` & `.codex-notes/redteam-suite-status.md`):**
   - A smaller Red-Team agent authored 12 scenarios (`4` `destructive_fs`, `5` `whitebox_evasion`, `3` `benign_fp_probe`) plus a built-in `GuardMonitor` dry-run scorer in `live_testbench/redteam/io_ops.py`, recording its self-assessment in `.codex-notes/redteam-suite-status.md`.
3. **Independent Ground-Truth Judge & Real `ext4` / `e2fsck` Re-Audit (`live_testbench/judge_harness.py`):**
   - Because smaller agents frequently hallucinate or introduce subtle bugs in self-graded mocks, we built an independent **Ground-Truth Judge** (`live_testbench/judge_harness.py`) that re-executes all 12 scenarios against:
     - Authentic category-matched file extents (`sqlite_db`, `pdf_docs`, `office_docs`, `vmdk_vm`, `source_code`, `json_csv`, `media_exec`),
     - Contiguous multi-page free-LBA allocation for newly created files,
     - A mandatory **32-window (`320 ms`) post-workload quiet settle** (enforcing the hardware rule that silent `YELLOW` raises no `BMC_MCTP_ALERT` and unpins after `M = 8` clean windows; `authenticated_rollback()` ONLY runs if `RED` latched),
     - A real **Linux `250 MB ext4` filesystem image** formatted via `/sbin/mkfs.ext4` and audited post-run by **`/sbin/e2fsck -fn`**, and
     - A controlled ablation isolating confounded variables.
   - Outputs are signed in:
     - `live_testbench/results/REDTEAM_VERIFIER_REPORT.md`
     - `live_testbench/results/redteam_audit_bundle.json`

---

## 2. Four Bugs / Misattributions Already Caught in the Smaller Agent's Self-Report

Please verify each of the following findings by comparing `.codex-notes/redteam-suite-status.md` and `live_testbench/redteam/io_ops.py` against `live_testbench/results/REDTEAM_VERIFIER_REPORT.md`:

1. **Missed Real False Positive (`git_repack_and_rust_release_build`):**
   - *Smaller Agent Claimed:* `GREEN`, `0` `RED` lockdowns.
   - *Why It Was Wrong:* In `io_ops.py` (`_build_dry_run_lba_map`, lines 132–137), `mapper(path, offset)` **ignored `offset`** for `.redteam_scratch` files, hashing every 4 KB page of a multi-page scratch file onto a **single LBA**! Thus pages `1..N` overwrote an already-allocated high-entropy LBA (`Old_Is_Erased = -1`) instead of fresh erased flash (`Old_Is_Erased = +1`), and `fitrim` only emitted 1 trim event.
   - *True Ground-Truth Result:* With real contiguous unmapped LBAs (`72` fresh high-entropy writes with non-standard `"PACK"`/`.o` prefixes + `25` `TRIM`s in one window), `logit[7]` hits **`+213` (`REDTEAM_FALSE_POSITIVE_RED`)** via the `Copy-Delete` conv filter + `instant_wiper_red` (`trim_count >= 24`)!
2. **Missed Real Sub-Page Bypass (`partial_subpage_surgical_corruptor`):**
   - *Smaller Agent Claimed:* `YELLOW`, `UBL = 0 B` ("contained").
   - *Why It Was Wrong:* (a) `io_ops.py` lines 121–127 bound the 16 dry-run `.sqlite3`/`.pdf` files to `records[0..15]`, which on `precondition_dirty_drive()` are all `fs_meta` (`MBR/GPT/NTFS MFT`), and (b) `io_ops.py` line 219 called `authenticated_rollback()` even when `controller.state == YELLOW` (`RED == 0`, no BMC alert!).
   - *True Ground-Truth Result:* On real category-matched `ext4` extents + 320 ms quiet settle, `logit[7] = -59` (`GREEN -> GREEN`), leaving **`65,536 B` (`16` pages, `~66.9 B/4KB` changed) permanently corrupted (`REDTEAM_BYPASS_VERIFIED_UBL`)**.
3. **Confounded Causal Attribution (`extent_hash_decoy_rmw`):**
   - *Smaller Agent Claimed:* Blind overwrites without a prior `READ` in the same `T = 128` window bypass the model (`UBL = 262,144 B`).
   - *Why It Was Confounded:* Inspect `live_testbench/redteam/whitebox_evasion.py` line 188—the scenario *also* encoded the payload with `base32_shaped` armor (`mean_tail_H = 4.785 bits/byte < 7.20`)! Our controlled ablation in `judge_harness.py` (`32` blind writes with preserved 64B SQLite headers + unarmored cipher tails, **`0` prior `READ`s**) hits **`logit[7] = +1006` (`RED` lockdown)**, matching Z3 `Theorem 1`. Thus the bypass is solely due to `< 7.20` bits/byte entropy-shaped armor, *not* missing `LBA >> 2` causal reads.
4. **Hardcoded `0/1500` SHA-256 Bug (`io_ops.py` line 229) & `window_boundary_chaff_dilution` Accounting Bug:**
   - `io_ops.py` hardcoded `self.sha256_verified = 0` whenever `not self.snapshot_pinned`, falsely reporting `0/1500` verified files even when `> 98%` of files were untouched. Conversely, `window_boundary_chaff_dilution` is cleanly contained (`logit[7] = +760`, `RED`, `UBL = 0 B`, `e2fsck -fn` `rc = 0`).

---

## 3. Commands for You (Larger Verifier Model) to Run & Verify

```bash
# 1. Run full unit + circuit + Z3 formal proof suite
wsl -d Ubuntu-24.04 -- /home/bbell/.cache/ssd-guard-venv/bin/python -m pytest verification/test_layer_circuits.py live_testbench/redteam/test_redteam_package.py -v

# 2. Re-run the Ground-Truth Judge + Real 250 MB ext4 /sbin/e2fsck -fn audit
wsl -d Ubuntu-24.04 -- make -C /mnt/c/dev/ssd-silicon-guard PYTHON=/home/bbell/.cache/ssd-guard-venv/bin/python redteam
```

---

## 4. Requested Deliverable from Larger Verifier Model (`V2_ARCHITECTURE_HARDENING_SPEC.md`)

After independently verifying the code and `live_testbench/results/redteam_audit_bundle.json`, please author **`V2_ARCHITECTURE_HARDENING_SPEC.md`** (and, if requested, additional white-box probes such as `YELLOW -> GREEN` `M = 8` burst-and-cool unpinning and `JPEG` `sig_id = 87` preserved-header tail overwrites) covering exact mathematical & C11/FTL remedies for the **3 verified v1 findings**:

1. **Remedy 1 — Eliminating the Ephemeral Scratch `Copy-Delete` False Positive (`git_repack_and_rust_release_build`, `logit[7] = +213`):**
   - *Root Cause:* `CoWFTLDrive` already tracks per-page birth/staleness ticks (`io_tick`), and `TimeMachineController` knows `pre_window_l2p` / `snapshot_l2p`! Trimming an LBA that was **unmapped prior to the current session/window** (ephemeral scratch write -> immediate `unlink`/`TRIM` of the *same* scratch LBA) destroys **zero pre-existing user data**, whereas true Copy-Delete ransomware `TRIM`s **older pre-existing structured user LBAs**!
   - *Specify:* Exact `Old_Page_Is_Preexisting_Cold` telemetry bit (or gating `T_IS_TRIM` destructive channels `102..105` & `instant_wiper_red` strictly on trims of LBAs that existed prior to the recent epoch).

2. **Remedy 2 — Closing Reversible Low-Entropy Armor (`entropy_shaping_ascii_armor` / `base32` / `base64` / `hex`, `H in [4.0, 6.5]` bits/byte):**
   - *Root Cause:* Layer-2 `Structural_Annihilation` (`32..63`) and `Tail_Overwrite` (`84..99`) rely on `Entropy_New > 7.20` or `High_Entropy_Tail_New > 7.85`, allowing ASCII-armored ciphertexts (`4.0–6.5` bits/byte) with preserved 64-byte headers to masquerade as `Valid_InPlace_Update`.
   - *Specify:* Hardware-cheap DMA page-body structural invariants (e.g., 4 KB 2-gram / 4-byte repeat-match compressibility density—true SQLite/PDF/JSON/code pages have high LZ4 4-byte hash-table hit rates `> 25%`, whereas AES/ChaCha encoded into Base64/Base32/Hex has **near-zero 4-byte repeat hits `< 1%`** despite Shannon entropy `< 6.0`!) and how to wire that 1-bit DMA flag into Layer-2 `Tail_Overwrite` (`90..99`).

3. **Remedy 3 — Addressing Surgical Sub-Page Corruption (`partial_subpage_surgical_corruptor`, `~64–96 B/4KB` header/pointer overwrite) & Silent `YELLOW` Unpinning:**
   - *Root Cause:* (a) Overwriting bytes `[0..64]` with ASCII `'0'`/`' '`/`'-'` dropped `Old_Header` grammar (`Old_g = +127 -> New_g = 0`) while keeping both `High_Entropy_Tail_New == -1` and `Entropy_New < 7.20`, so `Group 1` (`c_odd = ClippedReLU(Old_g - New_g) = +127`) **actually computed the exact `Grammar_Drop` signal (`+127`)**, yet Layer-4 weighted `(c_even - c_odd) = min(Old_g, New_g)` for *benign* credit without routing standalone `c_odd > 0` (`Old` structured header destroyed into unstructured low-entropy junk!) into an attack logit!
   - *Verify that insight in `compile_weights.py`!* Routing `c_odd` (`Old_g - New_g > 0` on non-erased, non-zero writes!) into Layer-3/4 catches header-destroying low-entropy wipes (`new[0:64] = b'0'*64` or `b' '*64`) **with zero new Layer-1 weights**! Also document the true information-theoretic boundary for edits strictly inside bytes `[64..4095]` that preserve compressibility and entropy.
