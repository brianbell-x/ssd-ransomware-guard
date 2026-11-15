# Zero-Training Ternary NVMe SSD Ransomware & Wiper Guard (`ssd-silicon-guard`)

End-to-end reference implementation, white-box Z3 formal verification suite, freestanding C11 inference engine, and Copy-on-Write (CoW) Flash Translation Layer (FTL) containment simulator for an **on-device NVMe SSD Controller Decision Model**.

---

## 1. Architectural Motivation & Flash Physics

1. **OS-Independent Silicon Defense:** Kernel rootkits, BYOVD exploits, and ESXi hypervisor ransomware blind host-based EDR agents. An enterprise NVMe SSD controller sits physically beneath the host PCIe bus with dedicated multi-core ARM Cortex-R5/R8 or RISC-V processors and gigabytes of onboard DRAM maintaining the Logical-to-Physical (`L2P`) mapping table.
2. **Zero Synchronous Latency Tax via Copy-on-Write NAND Physics:** Enterprise NVMe host writes complete in `~15 µs`, precluding synchronous inline inspection. Because NAND flash cannot overwrite pages in place, every SSD is natively **Copy-on-Write**:
   - Overwriting `LBA X` programs a **fresh physical NAND page**, updates `L2P[X]` in controller DRAM, and marks the **prior physical NAND page** as stale.
   - Pre-attack plaintext remains physically intact on NAND until background **Garbage Collection (GC)** erases the block seconds or minutes later.
   - `ssd-silicon-guard` runs **asynchronously** every `10–25 ms` on a background controller core, inspecting micro-batches of `T = 128` I/O mutations to govern **Garbage Collection** and destructive NVMe commands (`TRIM` / `WriteZeroes` / `Format` / `Sanitize`).
3. **Zero-Training Analytical Compilation (`361,984` Ternary Weights = `88.375 KB`):**
   - Instead of gradient-trained black-box weights, filesystem/database/archive/executable header grammars, differential state-transition gates, causal RASP-style relational attention, and Walsh-Hadamard intermittent-stride wavelets are **analytically compiled** into **361,984 ternary weights** (`w in {-1, 0, +1}`).
   - Mapping raw header bits `b in {0, 1}` to bipolar inputs `x = 2b - 1 in {-1, +1}` turns ternary dot products `w^T x` into exact **Soft-TCAM** (`K - 2 * d_Hamming` over `K` active bits, with `0` acting as an algebraic wildcard).
   - Packed at `2 bits/trit` (`4 weights/byte`, LSB-first), the entire network occupies **`90,496 bytes` (`88.375 KB`)** and executes in **`< 192 KB` total SRAM** (`sizeof(ssd_guard_ctx_t) + sizeof(weights_blob) = 188.14 KB`), with **zero dynamic allocation**, **zero floating-point instructions**, **zero data-dependent branches**, and **white-box Z3 SMT provability**.

---

## 2. Exact 4-Layer Integer Architecture & Parameter Audit

Every internal layer (`Layers 1–4`) executes strictly in bounded integer arithmetic (`int8_t`, `int16_t`, `int32_t`) using branchless trit decoding (`pos - neg` on 2-bit codes `0b00 -> 0`, `0b01 -> +1`, `0b10 -> -1`) and branchless `ClippedReLU(acc + b >> shift, 0, 127)`.

### Input Encoding (`T = 128` events x `D_in = 1,056` bipolar bits in `{-1, +1}`)
- **`Old_Header [0..511]` (512 bits):** First 64 bytes of the prior physical NAND page mapped at `LBA` (`0xFF` / `+1`s if unmapped).
- **`New_Header [512..1023]` (512 bits):** First 64 bytes of the incoming 4KB host write payload.
- **`Telemetry [1024..1055]` (32 bits):** Simulated hardware DMA page scanner outputs over the full 4,096-byte frame:
  - `[1024..1027]`: Thermometer `Entropy_Old > [3.0, 5.5, 7.2, 7.85]` bits/byte.
  - `[1028..1031]`: Thermometer `Entropy_New > [3.0, 5.5, 7.2, 7.85]` bits/byte.
  - `[1032..1035]`: Thermometer `Delta_Entropy > [+0.5, +1.5, +3.0, +5.0]`.
  - `[1036..1039]`: Thermometer `Byte_Uniformity_New` ($\chi^2$ closeness to `U[0..255]` + bit popcount balance).
  - `[1040..1044]`: Mutually-exclusive NVMe opcodes (`Is_Read`, `Is_Write`, `Is_Trim_Deallocate`, `Is_WriteZeroes`, `Is_Format_Sanitize`).
  - `[1045..1046]`: Prior 4KB state (`Old_Is_Erased_Unmapped`, `Old_Is_All_Zero`).
  - `[1047]`: `High_Entropy_Tail_New` (`+1` iff bytes `[64..4095]` exceed `7.85` bits/byte — defeats 64-byte header spoofing and prefix-bypass attacks).
  - `[1048..1055]`: Deterministic 8-bit bipolar hash of `(LBA >> 2)` (16KB extent alignment for Read-Modify-Write kinematic matching).

### Ternary Parameter Breakdown

| Layer / Module | Dimensions | Ternary Params | Packed Bytes | Role |
| :--- | :--- | ---: | ---: | :--- |
| **Layer 1: Soft-TCAM Grammar Bank** | `1056 x 256` | `270,336` | `67,584 B` | 128 structural header detectors duplicated across `Old_Header` (`0..127`) & `New_Header` (`128..255`) |
| **Layer 2: Differential Transition Gates** | `288 x 128` | `36,864` | `9,216 B` | Exact `min(Old, New)` valid updates, annihilation, mimicry/prefix-bypass, `(even, odd)` opcode-gated wipe/trim gates |
| **Layer 3A: 4-Head Causal Attention** | `3*(128x64) + 64x64 + 128x32` | `32,768` | `8,192 B` | Head 1 RMW LBA matcher, Head 2 Archiver/LSM disambiguator, Head 3 Cross-Format Blast, Head 4 Header Homogenization + Residual `WR` |
| **Layer 3B: Stride Convolution Bank** | `16 x 16 x 48` | `12,288` | `3,072 B` | Zero-mean Walsh-Hadamard & periodic stride (`2, 3, 4, 8`) filters + `Read -> Write -> Trim` Copy-Delete detectors |
| **Layer 4: Stateful Decision Head** | `144 x 64 + 64 x 8` | `9,728` | `2,432 B` | Sum/Max sequence pooling (`u_w`), 16-dim exponential-decay sleeper carry (`r_w`), 8-class logits, 256-entry `uint16_t` LUT |
| **Total** | — | **`361,984`** | **`90,496 B` (`88.375 KB`)** | **Fits completely inside single-core Cortex-R5 L1 TCM** |

---

## 3. 3-State "Time-Machine" Containment & PLP Recovery

- **`GREEN` (`P < 0.65`):** Normal CoW FTL operation and Cold-First Garbage Collection.
- **`YELLOW — Silent Shadow Pinning` (`0.65 <= P < 0.96`):** Zero host latency or error impact. Pre-window `snapshot_L2P` physical pages are pinned `GC_EXEMPT`. Automatically releases pins back to `GREEN` after `M = 8` consecutive clean windows (`P < 0.65`) if a benign burst subsides.
- **`RED — Silicon WORM Lockdown`:** Triggered when:
  1. `P >= 0.96` for `K = 2` consecutive windows, OR
  2. `P >= 0.90` paired with `Format`/`Sanitize` or mass-`TRIM`, OR
  3. `OP_Free_Pages < 15%` while in `YELLOW`.
  Freezes `snapshot_L2P` in hardware WORM, spoofs/blocks destructive `TRIM`/`WriteZeroes`/`Format`/`Sanitize`, throttles host writes to `5 MB/s` via token bucket, and asserts out-of-band `BMC_MCTP_ALERT`.
- **Cryptographic Rollback & Power-Loss Protection (PLP):** `authenticated_rollback()` atomically restores `L2P <- snapshot_L2P` with `0` unrecoverable bytes lost (`UBL == 0`). Under sudden PCIe power loss mid-attack, differential `snapshot_L2P` entries serialize within the `< 2 MB` supercapacitor budget for `100%` SHA-256 file recovery on reboot.

---

## 4. Repository Structure

```text
ssd-silicon-guard/
├── README.md
├── EVAL_REPORT.md                  # Generated end-to-end physics, parity, Z3 & EVT evaluation report
├── pyproject.toml                  # Python >=3.11, numpy, scipy, z3-solver, pytest
├── Makefile                        # Builds C11 shared lib & CLI benchmark, compiles trits, runs tests & eval
├── compiler/
│   ├── signatures.py               # 128 exact magic-byte & structural Soft-TCAM bit-invariant definitions
│   ├── compile_weights.py          # Analytically compiles 361,984 ternary weights -> weights.bin & weights_blob.h
│   ├── python_ref_model.py         # Bit-exact integer Python reference forward pass
│   └── c_bridge.py                 # ctypes ABI bridge for bit-for-bit C11/Python layer parity & fast eval
├── c_engine/
│   ├── ssd_guard.h                 # Public freestanding C11 API, static state arenas, SRAM constants
│   ├── ssd_guard.c                 # Zero-malloc, float-free, branchless C11 ternary inference engine
│   ├── bench_constant_time.c       # 10,200-pass cycle-invariance & latency benchmark (< 5.0 ms)
│   ├── weights.bin                 # Generated 90,496-byte packed ternary weight binary
│   └── weights_blob.h              # Generated C11 header embedding weights & 256-entry uint16 LUT
├── ftl_sim/
│   ├── cow_ftl.py                  # Copy-on-Write FTL simulator, 25% OP, 85%-dirty pre-aging, Cold-First GC, PLP
│   └── state_machine.py            # 3-State Time-Machine controller (GREEN / YELLOW / RED WORM Lockdown)
├── verification/
│   ├── test_layer_circuits.py      # Tier 1: 128 Soft-TCAM tests, 10k CSPRNG fuzz, spoof/stride, 500-win C parity
│   └── smt_verify.py               # Tier 2: White-box Z3 QF_LIA proofs (Theorem 1 Non-Evasion & Theorem 2 DB Safety)
└── eval/
    ├── workloads.py                # 6 Benign Hard-Negative & 8 Malware/Wiper dirty-drive trace generators
    ├── calibrate_evt.py            # POT Generalized Pareto Distribution (GPD) tail fit & LUT calibration
    └── run_full_eval.py            # Full benchmark, Z3, parity, dirty-drive FTL & PLP suite -> EVAL_REPORT.md
```

---

## 5. Build, Verification & Evaluation Quickstart

### Linux / macOS / WSL2 (GNU Make + GCC)
```bash
# Run the complete pipeline: compile trits -> build C11 engine -> constant-time bench
# -> Tier-1 pytest -> Tier-2 Z3 proofs -> EVT calibration -> full dirty-drive eval
make all

# Individual targets:
make weights     # Emit c_engine/weights.bin (90,496 B) & c_engine/weights_blob.h
make bench       # Compile & run 10,200-pass C11 latency & cycle-spread benchmark
make test        # Run Tier-1 unit, CSPRNG fuzz & 500-window C/Python bit-parity suite
make smt         # Run Tier-2 Z3 white-box formal verification (Theorems 1A, 1B, 2A, 2B)
make calibrate   # Fit POT-GPD tail model & verify < 1 false lockdown / 10,000 drive-years
make eval        # Run all 6 benign + 8 malware/wiper workloads + PLP test -> EVAL_REPORT.md
```

### Windows Native (Python `.venv` + MSVC BuildTools)
```powershell
.\.venv\Scripts\python.exe -m compiler.compile_weights
.\.venv\Scripts\python.exe -m pytest verification/test_layer_circuits.py -v
.\.venv\Scripts\python.exe -m verification.smt_verify
.\.venv\Scripts\python.exe -m eval.calibrate_evt
.\.venv\Scripts\python.exe -m eval.run_full_eval
```

See [EVAL_REPORT.md](./EVAL_REPORT.md) for the complete empirical metrics, Z3 proof bounds, GPD tail parameters, and dirty-drive rollback results.
