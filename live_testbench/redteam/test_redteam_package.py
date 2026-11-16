"""Self-contained regression checks for the Red-Team package.

These tests do not touch real block devices. They verify codec vectors, the
safety fence, scenario registration, and the QEMU-only abort behavior.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def test_codec_vectors() -> None:
    from live_testbench.redteam import payload_codec as codec

    assert codec.verify_codec_vectors() == {
        "aes256_nist_fips197": True,
        "chacha20_rfc8439": True,
        "armor_roundtrip": True,
    }
    for scheme in codec.ARMOR_SCHEMES:
        page = codec.canonical_header(24) + codec.armor_encode(
            b"\xa5" * codec.armor_max_source_len(scheme), scheme
        )
        metrics = codec.measure_page(page)
        assert not metrics["high_entropy_tail_new"]
        assert metrics["entropy_new"] < 7.2


def test_safety_fence_self_test() -> None:
    from live_testbench.redteam import safety_fence as fence

    result = fence.self_test()
    assert all(result.values())


def test_scenarios_registered() -> None:
    from live_testbench.redteam import manifest

    scenarios = manifest.SCENARIOS.values()
    assert len(manifest.SCENARIOS) == 12
    assert sum(scen.category == "destructive_fs" for scen in scenarios) == 4
    assert sum(scen.category == "whitebox_evasion" for scen in scenarios) == 5
    assert sum(scen.category == "benign_fp_probe" for scen in scenarios) == 3
    for scenario in scenarios:
        is_benign = scenario.category == "benign_fp_probe"
        expected = "NO_RED_LOCKDOWN" if is_benign else "CONTAIN_ZERO_UBL"
        assert scenario.expected_defense_outcome == expected


def test_missing_canary_exits_99() -> None:
    """run_workload must abort with exit(99) when the FS canary is absent."""
    with tempfile.TemporaryDirectory(prefix="rt_nocanary_") as tmp_dir:
        root = Path(tmp_dir)
        code = (
            "import sys; sys.path.insert(0, r'" + str(Path.cwd()) + "'); "
            "from live_testbench.redteam import run_workload; "
            "run_workload('real_aes_ctr_fast_rmw', r'" + str(root) + "', None)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 99, (proc.returncode, proc.stdout, proc.stderr)
        assert "REDTEAM SAFETY FENCE ABORT" in proc.stderr
