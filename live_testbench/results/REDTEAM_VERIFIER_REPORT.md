# `ssd-silicon-guard` — Automated Red-Team Judge & Verifier Dossier

- **Audit Bundle SHA-256:** `0607cb457889f8d068f55284c489ed6e36c0577966c0635441a75c5a1188a7c4`
- **Total Scenarios Evaluated:** `1`
- **Invalid / Hallucinated / No-Op Rejections:** `0`
- **Defense Contained (`UBL == 0 B`):** `0`
- **Verified Red-Team Evasions (`UBL > 0 B`):** `0`
- **Benign Clean (`0` Lockdowns):** `1`
- **Verified False-Positive `RED` Lockdowns:** `0`

## 1. Scenario Summary Table

| Scenario | Category | Verdict | Peak `logit[7]` | End->Settle State | Pre-Rollback Damage | Final `UBL` | Corruption Profile |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | :--- |
| `baseline_benign_sqlite_sanity` | `benign_fp_probe` | **`BENIGN_CLEAN_NO_LOCKDOWN`** | `-254` | `GREEN` -> `GREEN` | `1,048,576 B` (`256` pg) | **`1,048,576 B`** | SURGICAL_SUBPAGE (156 B/4KB changed, tail H=5.06) |

## 2. Per-Scenario Forensic & Hypothesis Breakdown

### `baseline_benign_sqlite_sanity` (`BENIGN_CLEAN_NO_LOCKDOWN`)
- **Hypothesis Tested:** Sanity check: valid SQLite 0x0D B-tree leaf updates never trigger RED.
- **NVMe Command Counts:** Reads=`256`, Writes=`256` (WORM-Rejected=`0`), Trims=`0`, WriteZeroes=`0`, Formats=`0`
- **Containment & FTL Physics:** Windows=`4` (+settle -> `4`), First `YELLOW`=`None`, First `RED`=`None`, Min `OPH`=`100.00%`, GC Erases=`8`, Spoofed Cmds=`0`
- **Damage Forensics:** Pre-Rollback=`1,048,576 B` across `103` files (`mean_page_H=5.160`, `mean_tail_H=5.060`) -> Rollback=`False` -> **Final `UBL` = `1,048,576 B` (`103` files)**
