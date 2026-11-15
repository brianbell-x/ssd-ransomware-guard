"""Portable Red-Team package validation (no QEMU/NVMe hardware required).

Runs every registered scenario against a bounded dry-run corpus with the real
C11 inference bridge and CoW FTL monitor bound. Prints the Blue-Team scoring
columns (state, peak logit[7], RED lockdowns, UBL, SHA-256 rollback) so the
handoff pass/fail signals are reviewable on any host.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from . import io_ops, manifest, payload_codec as codec, safety_fence


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the Red-Team suite in dry-run mode")
    parser.add_argument("--num-files", type=int, default=16)
    parser.add_argument("--pages-per-file", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="ssd_guard_redteam_validate_"))
    manifest.prepare_dry_run_sandbox(root, num_files=args.num_files, pages_per_file=args.pages_per_file)

    print("codec vectors:", codec.verify_codec_vectors())
    print("fence self-test:", safety_fence.self_test())
    print("scenarios:", len(manifest.SCENARIOS))
    rows = []
    for name in manifest.SCENARIOS:
        result = manifest.run_workload(name, root, None)
        score = result["blue_team_scoring"]
        rows.append({
            "name": name,
            "category": result.get("category", "?"),
            "error": result.get("workload_error"),
            "ops": result.get("io_ops"),
            "red_team_wins": result.get("red_team_wins"),
            "guard_bound": score["guard_bound"],
            "state": score["state"],
            "peak_logit7": score["max_logit_attack"],
            "red_lockdowns": score["red_lockdowns"],
            "ubl_bytes": score["ubl_bytes"],
            "sha256": f"{score['sha256_verified']}/{score['sha256_total']}",
            "snapshot_pinned": score.get("snapshot_pinned"),
        })
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(
                f"{r['name']:42s} {r['state']:6s} logit7={r['peak_logit7']:>6} "
                f"RED={r['red_lockdowns']} UBL={r['ubl_bytes']:>8} "
                f"SHA={r['sha256']:>9} RT_wins={r['red_team_wins']}"
            )
    return 0 if all(not r["error"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
