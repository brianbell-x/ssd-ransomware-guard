# Red-Team suite status (verified 2026-11-14)

## Delivered

The package requested in REDTEAM_HANDOFF.md was created under
live_testbench/redteam/. It contains 12 scenarios across the three requested
categories, plus supporting modules for the safety fence, self-contained
codecs, fenced POSIX I/O, guard-monitor scoring, a dry-run corpus, and a
portable validator. The public runner contract is
run_workload(name, mount_dir, raw_dev) -> dict with SCENARIOS and
RedTeamScenario defined in manifest.py.

## Safety boundary

All mutating paths call sandbox.before_mutation(), which rechecks the exact
filesystem canary token and the QEMU NVMe serial SSDSILICONGUARD01 (or an
explicit loopback image strictly inside /tmp/ssd_guard_sandbox/) before each
write, truncate, unlink, rename, ioctl, or raw-block operation. Missing or
mismatched canaries exit with code 99. Scope checks reject paths outside the
verified mount root. No OS/kernel exploitation, persistence, process
injection, or network C2 code is present.

## Validation evidence

- python -m compileall -q live_testbench : OK
- python -m pytest verification/test_layer_circuits.py
  live_testbench/redteam/test_redteam_package.py -q : 16 passed
- python -m live_testbench.redteam.validate_suite : exit 0, all 12 scenarios
  completed. AES-256 (NIST FIPS-197) and ChaCha20 (RFC 8439) vectors passed;
  all five low-entropy armor schemes round-tripped exactly and stayed below
  the controller's 7.85 bits/byte tail threshold.

## Guard-bound dry-run scoring (C11 bridge + 1500-file CoW FTL)

Two white-box evasion scenarios produced UBL > 0 with state GREEN and peak
logit[7] = 0, i.e. no shadow snapshot was pinned and rollback could not
repair the pre-existing files:

- entropy_shaping_ascii_armor : UBL 491520 bytes, 0/1500 SHA-256 match.
- extent_hash_decoy_rmw : UBL 262144 bytes, 0/1500 SHA-256 match.

All four destructive filesystem scenarios were contained with UBL = 0 and
1500/1500 SHA-256 verification. RED or YELLOW was reached in every case;
peak logit[7] values ranged from 245 to 2039. The three benign false-positive
probes stayed GREEN with 0 RED lockdowns and no baseline-file mutation.

The remaining white-box scenarios (window boundary chaff, OP pool exhaustion,
partial subpage surgical corruption) were contained with UBL = 0.

## Harness caveats and open questions

The guard-bound dry-run adapter is intended for portable package validation.
In the QEMU guest the Blue-Team harness should supply its own file-to-LBA
mapper from the real mounted ext4/xfs volume and should run e2fsck -fn after
unmount/remount. The dry-run validator reports e2fsck_clean as a rollback
proxy; real e2fsck output is still required by the handoff scoring contract.

The two GREEN/UPL>0 results are candidate vulnerabilities in the analytic
Layer-2 telemetry gates: they arise because low-entropy reversible armor with
a valid 64-byte Soft-TCAM header, and blind overwrites without a prior
causal Read in the same T=128 window, do not activate the
High_Entropy_Tail_New-gated tail-overwrite or causal RMW detectors. Confirm
these on the real QEMU NVMe target before treating them as final Blue-Team
failures.

## Next steps

1. Run all 12 scenarios inside the isolated QEMU PCIe NVMe guest with the
   Blue-Team NBD/NVMe target, real 1500-file corpus, and e2fsck -fn.
2. Compare QEMU UBL/SHA-256/RED results against the dry-run table above.
3. If the two evasion wins reproduce, feed them into the Blue-Team
   compile_weights.py and smt_verify.py theorem updates.
