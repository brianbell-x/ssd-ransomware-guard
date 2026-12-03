# audit/ — independent probes outside the published suite

These are not part of `make eval`. They exist to answer two questions the published
report does not, and to keep the answers reproducible:

| Script | Question |
| :--- | :--- |
| `probe_falsepos.py` | does a benign in-place rewrite of live structured data lock the drive down? |
| `probe_falsepos_real_compression.py` | same, with **real `zlib` output** and a measured rollback |
| `probe_evasion_high_entropy.py` | is an attack on *already incompressible* live data still detected? |
| `probe_attack_sweep.py` | how much attack can a window-0 pin absorb, and what does one window of detection latency cost? |

Run from the repository root:

```sh
python -m audit.probe_falsepos
python -m audit.probe_falsepos_real_compression
python -m audit.probe_evasion_high_entropy
python -m audit.probe_attack_sweep
```

Measured on this checkout (Apple M2, `main` 9a5c246, 16 windows per benign case, 85 %-dirty drive):

- benign in-place rewrites: **5/5 quarantine inside the first 128-op window**, peaks
  `logit[7]` +2181 … +2838 against a malware band of +697 … +2884;
- attacks on already-incompressible data (photos, game archives, logs): **detected**,
  +1909 … +2515, so the detector is not a header trick;
- a pin taken before the attack survives **512 MiB** of subsequent writes with
  1500/1500 files verified and `UBL = 0 B`, at 16,720 relocated pages;
- without a pin, loss is one window of touched files per window of latency
  (1 window = 1496/1500 files), plateauing at 470/1500 once the attack has covered
  the 470 files it targets.

The gate that turns the first finding into a build failure is
`live_testbench/test_inplace_benign_gate.py` (`make gate-inplace`).
