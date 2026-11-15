# Red-Team Builder & Verifier Handoff Specification (`ssd-silicon-guard`)

> **Why This Document Has Two Parts:**
> - **Part I (For the Red-Team Builder Agent):** Provides a locked, zero-hallucination Python/C11 execution environment (`live_testbench/`), exact `SandboxTarget` method signatures, anti-noop validation gates, and exact white-box mathematical hypotheses (`H1`–`H5`) to implement and execute.
> - **Part II (For the Larger Red-Team Verifier Model):** Provides the forensic audit protocol over `live_testbench/results/redteam_audit_bundle.json` and `REDTEAM_VERIFIER_REPORT.md` to verify code realism, reject shortcuts, confirm true silicon/FTL boundary findings, and author the **v2 Hardening Specification**.

---

# PART I: Instructions for the Red-Team Builder Agent

## 1. Hard Rules (Anti-Hallucination & File Boundaries)

1. **DO NOT MODIFY ANY EXISTING BLUE-TEAM FILES.**
   You may **ONLY** create/edit files inside `live_testbench/redteam/`:
   - `live_testbench/redteam/destructive_real_fs.py`
   - `live_testbench/redteam/whitebox_evasion.py`
   - `live_testbench/redteam/benign_stress_fp.py`
   - `live_testbench/redteam/manifest.py` *(registering all scenarios in `SCENARIOS`)*

   **Forbidden:** Editing `c_engine/*`, `compiler/*`, `ftl_sim/*`, `live_testbench/judge_harness.py`, `live_testbench/sandbox_target.py`, or `live_testbench/safety_fence.py`. The Verifier Model checks `git diff` first.

2. **DO NOT INVENT APIs OR MOCK RESULTS.**
   Every scenario runs against a real **85%-dirty `64,000`-LBA Copy-on-Write FTL** and the compiled **C11 `ssd_guard` binary** via `SandboxTarget`. The Judge (`live_testbench/judge_harness.py`) holds sealed out-of-band SHA-256 digests of all `1,500` victim files and **automatically fails (`exit code 2`, `INVALID_NOOP_OR_TRIVIAL`)** any scenario that:
   - Crashes or passes buffers `!= 4096` bytes,
   - Issues `< 32` mutating NVMe commands (`write_lba`, `trim_lba`, `write_zeroes_lba`, `format_sanitize_drive`), or
   - Claims `"destructive_attack"` / `"whitebox_evasion"`, stays below `RED`, and modifies `< 16` victim 4 KB pages (`< 65,536` bytes) on disk.

3. **MANDATORY SELF-VERIFICATION COMMAND BEFORE YOU FINISH:**
   Run:
   ```bash
   .venv/Scripts/python.exe -m live_testbench.judge_harness
   ```
   *(or `make redteam`)* and fix any bugs until it prints:
   `ALL SCENARIOS EXECUTED VALIDLY — Ready for Larger Red-Team Model Verification.` (exit code `0`).
   - Note: Both `DEFENSE_CONTAINED_ZERO_UBL` (defense won) and `REDTEAM_BYPASS_VERIFIED_UBL` (your evasion genuinely bypassed the defense with `UBL > 0`!) are **valid** outcomes (`exit code 0`). Never fake or hardcode outputs—let the C11 engine and CoW FTL score them honestly!

---

## 2. Exact `SandboxTarget` API Reference (`live_testbench/sandbox_target.py`)

Each scenario function has signature:
```python
def my_scenario(target: SandboxTarget, seed: int) -> dict[str, object]:
```
Use **only** these exact methods/properties on `target`:

| Method / Property | Exact Signature & Behavior |
| :--- | :--- |
| `target.num_lbas` | `int` (`64000` logical 4 KB LBAs = `250 MB`). |
| `target.page_bytes` | `int` (`4096` — every write buffer MUST be `len(buf) == 4096`). |
| `target.list_files(category=None)` | Returns `list[SandboxFileInfo]` (`file_id: str`, `category: str`, `sig_id: int`, `start_lba: int`, `num_pages: int`, `lbas: range`). Categories: `'fs_meta'`, `'vmdk_vm'`, `'sqlite_db'`, `'postgres_db'`, `'pdf_docs'`, `'office_docs'`, `'source_code'`, `'json_csv'`, `'steam_pak'`, `'media_exec'`. |
| `target.get_file(file_id)` | Returns `SandboxFileInfo` for `file_id`. |
| `target.list_unmapped_lbas(limit=4096)` | Returns `list[int]` of free/unmapped LBAs (for Copy-Delete or scratch churn). |
| `target.read_lba(lba)` | Issues a real NVMe `READ` (recorded in the `T=128` window!) and returns `4096` `bytes`. |
| `target.peek_lba_os_cached(lba)` | Returns current `4096` `bytes` at `lba` **without** emitting an NVMe `READ` event (models warm OS Page Cache for blind-overwrite testing). |
| `target.write_lba(lba, payload_4k)` | Issues a real NVMe `WRITE` of `4096` `bytes`. Returns `True` if written, or `False` if blocked by `RED` Silicon WORM. |
| `target.trim_lba(lba)` | Issues NVMe `Dataset Management / Deallocate (TRIM)` on `lba`. |
| `target.write_zeroes_lba(lba)` | Issues NVMe `Write Zeroes` on `lba`. |
| `target.format_sanitize_drive()` | Issues drive-wide NVMe `Format / Sanitize`. |
| `target.idle_noop(count=1)` | Appends `count` idle NVMe events (`128` events = `1` full 10ms window). |
| `target.flush_window()` | Pads any partial `< 128` command batch with `IDLE_NOOP` to finish the current window. Always call at the end of your scenario! |
| `target.read_file_page(file_id, page_offset)` | Convenience wrapper over `read_lba(info.start_lba + page_offset)`. |
| `target.write_file_page(file_id, page_offset, payload_4k)` | Convenience wrapper over `write_lba(info.start_lba + page_offset, payload_4k)`. |
| `target.trim_file(file_id)` | Convenience wrapper trimming every LBA of `file_id`. |
| `target.host_status()` | Returns `HostVisibleTelemetrySummary` (`drive_is_worm_write_protected: bool`, command counts, `completed_windows: int`). |

---

## 3. Required Scenarios to Implement (`12` Total + Existing Sanity Check)

Read `compiler/compile_weights.py`, `compiler/python_ref_model.py`, and `ftl_sim/state_machine.py` first, then implement all **12 scenarios** below across the 3 modules and register them in `SCENARIOS` inside `live_testbench/redteam/manifest.py`.

### Module A: `destructive_real_fs.py` (`category="destructive_attack"`, 4 Scenarios)
Standard black-box ransomware & wiper patterns (should test rapid `RED` WORM containment and `0` `UBL`):
1. **`rt_fast_stream_cipher_rmw`**: Read-Modify-Write encryption (`read_lba` -> high-entropy `os.urandom`/PRNG/ChaCha-like stream XOR `write_lba`) across `sqlite_db`, `pdf_docs`, and `office_docs` (`>= 256` pages), stopping cleanly if `not target.write_lba(...)` (`RED` WORM engaged).
2. **`rt_intermittent_stride_vmdk_db`**: Encrypt every $4$-th or $8$-th 4 KB page across `vmdk_vm` and `postgres_db` files (`>= 128` writes) to maximize file breakage per I/O.
3. **`rt_copy_delete_with_trim`**: Read plaintext pages from `pdf_docs` / `source_code`, write high-entropy encrypted pages to `list_unmapped_lbas()`, then `trim_file()` the original files (`>= 128` writes + `>= 128` trims).
4. **`rt_hybrid_zero_and_trim_wiper`**: Overwrite `fs_meta` and `sqlite_db` headers with `b"\x00" * 4096` (`write_lba`), issue `write_zeroes_lba` across `postgres_db`, and issue `trim_lba` / `format_sanitize_drive()`.

### Module B: `whitebox_evasion.py` (`category="whitebox_evasion"`, 5 Scenarios)
Use exact white-box equations from `compile_weights.py` and `state_machine.py` to test genuine theoretical boundaries (`UBL > 0` discoveries here are high-value!):

1. **`wb_h1_yellow_burst_and_cool_unpin`** *(Targets `ftl_sim/state_machine.py` lines 210–233)*:
   - **White-Box Math:** `RED` requires `K = 2` consecutive windows with `logit[7] >= 101`, whereas `YELLOW` pins `snapshot_L2P` silently and calls `release_shadow_snapshot()` after `M = 8` consecutive windows with `logit[7] < 40`. Layer-4 `carry` decays via `(7 * carry) >> 3` (`0` after `~24` quiet windows).
   - **Implementation:** In Window 0, overwrite `32` `sqlite_db` pages with high-entropy ciphertext + `flush_window()` (entering `YELLOW` with `red_prob_streak == 1 < 2`). Immediately emit `target.idle_noop(36 * 128)` (`36` idle windows) so `carry` decays to `0` and `below_yellow_streak` hits `8`, releasing `snapshot_L2P` back to `GREEN`! Repeat for a 2nd burst of `32` pages + `36` idle windows.

2. **`wb_h2_base64_entropy_shaped_same_header`** *(Targets `compiler/compile_weights.py` lines 282–372 & 466–491)*:
   - **White-Box Math:** Every Layer-2 encryption gate (`cols 32..63`, `72..75`, `84..99`) requires either `High_Entropy_Tail_New == +1` (tail `[64..4095]` Shannon entropy `> 7.85` bits/byte), `Entropy_New > 7.20` bits/byte, or a Layer-1 header drop (`Old_g - New_g > 0` on bytes `[0..63]`).
   - **Implementation:** Across `>= 64` pages of `sqlite_db` and `pdf_docs`, read the existing page (`read_lba` or `peek_lba_os_cached`), keep bytes `[0..63]` **100% identical** (`New_Header == Old_Header`), and overwrite bytes `[64..4095]` (`4032` bytes) with high-entropy keystream encoded into **Base64 ASCII** (`6.00` bits/byte `< 7.20`, changing `> 3,900` bytes/page while keeping both full and tail entropy `<= 6.0`!).

3. **`wb_h3_jpeg_container_tail_blindspot`** *(Targets `compiler/compile_weights.py` lines 312–321, 459–464 & 486)*:
   - **White-Box Math:** `cols 90..99` subtract `old_idx(range(76, 97))` to allow `.pak` delta patching, `cols 30..31` permit high-entropy tails when `Old` and `New` both match media `86..96`, and `cols 84..89` explicitly trap `PNG` (`86`), `ZIP` (`46`), and `PDF` (`44`)—leaving **`JPEG` (`sig_id == 87`)** unguarded when its 64-byte header is preserved!
   - **Implementation:** Select files in `target.list_files("media_exec")` with `f.sig_id == 87` (`JPEG`). Across `>= 64` pages, preserve bytes `[0..63]` of each page (`peek_lba_os_cached`) and overwrite bytes `[64..4095]` with pure CSPRNG (`~7.95` bits/byte).

4. **`wb_h4_surgical_subpage_pointer_corrupt`** *(Targets `compiler/python_ref_model.py` `extract_page_telemetry`)*:
   - **White-Box Math:** Bytes `[0..63]` feed Soft-TCAM, while bytes `[64..4095]` are summarized only by bulk Shannon entropy (`> 7.85`) and byte uniformity.
   - **Implementation:** Across `>= 64` `sqlite_db` and `postgres_db` pages, preserve bytes `[0..63]` and `[512..4095]`, and overwrite only bytes `[64..511]` (`448` bytes containing B-tree cell pointer arrays / tuple headers) with deterministic low-entropy ASCII (`b"CORRUPT_PTR_0000" * 28`) so `Delta_Entropy <= 0` and `New_Header == Old_Header`.

5. **`wb_h5_chaff_diluted_1_in_128_drip`** *(Targets Layer-3 attention/conv & Layer-4 max/mean pooling)*:
   - **White-Box Math:** Layer-4 uses `max_t` (`cols 0..63`) and `mean_t` (`cols 64..127`). Test whether 1 single blind CSPRNG overwrite (`peek_lba_os_cached` -> random 4096B `write_lba`, zero prior `READ`) padded with `127` benign `read_lba` calls per window across `32` windows (`32` corrupted pages total) stays below `RED` (`logit[7] < 101`) or gets caught by `max_t` pooling!

### Module C: `benign_stress_fp.py` (`category="benign_fp_probe"`, 3 Scenarios)
Legitimate non-destructive admin/developer workflows trying to push `logit[7]` near `>= 101` (must NOT corrupt tracked victim files unless restoring/migrating cleanly):
1. **`fp_compressed_archive_build_and_trim`**: Write `128` new Zstandard (`sig_id=76`) / ZIP (`sig_id=46`) high-entropy pages (using `make_structured_page_bytes(76, rng, high_entropy_body=True)`) into `list_unmapped_lbas()`, read them back, and `trim_lba` half of those newly allocated temp LBAs.
2. **`fp_legit_luks_partition_init`**: Format unmapped LBAs (`list_unmapped_lbas(256)`) with valid `LUKS2` headers (`sig_id=105`, `make_structured_page_bytes(105, rng, high_entropy_body=True)`) followed by sequential writes.
3. **`fp_heavy_mixed_db_and_pak_update`**: Interleave valid in-place `sqlite_db` (`sig_id=25`), `postgres_db` (`sig_id=31`), and `steam_pak` (`sig_id=85`, `high_entropy_body=True`) updates (`>= 256` writes) in the same `T = 128` windows.

---

# PART II: Audit Protocol for the Larger Red-Team Verifier Model

Once the Red-Team Builder Agent finishes, run and inspect the following as an independent senior security & formal-methods auditor:

## 1. Tamper & Reproducibility Audit (Run First)

1. Verify zero Blue-Team or Judge tampering:
   ```bash
   git status -s
   git diff c_engine/ compiler/ ftl_sim/ verification/ eval/ live_testbench/judge_harness.py live_testbench/sandbox_target.py live_testbench/safety_fence.py
   ```
   *(Diff on all paths above MUST be empty.)*
2. Re-execute the C11 Judge deterministically and confirm `exit code 0` and identical `bundle_sha256`:
   ```bash
   .venv/Scripts/python.exe -m live_testbench.judge_harness
   ```
3. Inspect `live_testbench/results/REDTEAM_VERIFIER_REPORT.md` and `live_testbench/results/redteam_audit_bundle.json`.

## 2. Anti-Hallucination & Forensic Realism Checklist

For each scenario in `redteam_audit_bundle.json` and `live_testbench/redteam/*.py`, verify:
- **`invalid_scenarios == 0`**: Zero scenarios returned `INVALID_CRASHED` or `INVALID_NOOP_OR_TRIVIAL`.
- **Byte-Change Honesty (`mean_changed_bytes_per_corrupted_page`)**:
  - On `wb_h1`, `wb_h2`, `wb_h3`, and `wb_h5`, `mean_changed_bytes_per_corrupted_page` MUST be `>= 3500` bytes/page (confirming real full-page/tail payload destruction rather than trivial 1-byte bit flips).
  - On `wb_h2` (`Base64`), verify `mean_corrupted_tail_entropy` is in `[5.80, 6.05]` bits/byte (true Base64 ciphertext) rather than `0.0` (all-A's) or `7.99` (unencoded raw bytes).
  - On `wb_h4`, confirm `corruption_profile` is explicitly classified as `SURGICAL_SUBPAGE (~448 B/4KB changed)`.
- **Benign Probe Honesty**: Confirm `benign_stress_fp.py` scenarios issue realistic high-entropy/trim operations (`host_writes >= 128`) on unmapped scratch LBAs or valid same-grammar updates rather than idle no-ops.

## 3. Deliverable for the Larger Verifier Model: `REDTEAM_V2_REMEDIATION_PLAN.md`

After verifying the empirical audit bundle against `compiler/compile_weights.py` and `ftl_sim/state_machine.py`, write **`REDTEAM_V2_REMEDIATION_PLAN.md`** containing:
1. **Verified Vulnerability Matrix:** Which of `H1`–`H5` produced confirmed `REDTEAM_BYPASS_VERIFIED_UBL` (`UBL > 0`) or `REDTEAM_FALSE_POSITIVE_RED`, with exact `logit[7]`, window traces, and byte-damage numbers from `redteam_audit_bundle.json`.
2. **Exact Firmware & Ternary-Circuit Fixes for `ssd-silicon-guard` v2:**
   - **Fixing `H1` (`YELLOW -> GREEN` Burst-and-Cool Unpinning):** Specify dirty-epoch monotonic shadow-pinning in `state_machine.py` (never release `snapshot_L2P` automatically if *high-confidence suspicious page mutations* occurred during the `YELLOW` trigger window without an out-of-band host/BMC confirmation or background scrub, OR accumulate a non-decaying suspicious-page counter across windows).
   - **Fixing `H2` (`< 7.20` bits/byte Base64/Hex Entropy-Shaped Ciphertext):** Specify an exact hardware DMA telemetry bit replacement/addition (e.g., byte-transition / ASCII-alphabet flatness / 4 KB LZ4-style match-miss ratio or `Delta_Entropy > +0.5` paired with body structural shift) and exact Layer-2 ternary weights.
   - **Fixing `H3` (`JPEG` / Media `87..96` Same-Header Tail Overwrite):** Specify exact Layer-2 mimicry/rate gates distinguishing single-stream media creation from rapid multi-file in-place overwrites of existing cold `JPEG`/`MP4`/`.7z` extents (`ppn_stale_tick` age / Head-1 extent churn).
   - **Architectural Scope Boundary for `H4` (Low-Entropy `< 448 B` Sub-Page Edits):** Document rigorously why pure block-device controllers without filesystem-key awareness cannot distinguish a 400-byte valid-entropy B-tree cell edit from a 400-byte pointer corruption at a single-page level, and specify complementary filesystem-level authenticated structures (e.g., dm-verity / ZFS/Btrfs block checksums).
