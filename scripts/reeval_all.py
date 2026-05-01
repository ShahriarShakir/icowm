#!/usr/bin/env python3
"""Re-evaluate every existing checkpoint with the fixed clamped metrics.

Walks `./outputs/` looking for `best.pt` or
`best_model.pt` under each model's directory, runs `scripts.eval_all` against
`configs/train_full.yaml`, and writes results to `eval_results_v2.json` beside
the existing `eval_results.json` (never overwriting the old file).
"""
from __future__ import annotations

import sys
import json
import subprocess
from pathlib import Path

ROOT = Path("./outputs")
REPO = Path(".")
DEFAULT_CFG = REPO / "configs" / "train_full.yaml"

CKPT_NAMES = ("best.pt", "best_model.pt")


def find_checkpoints() -> list[tuple[Path, Path]]:
    """Return list of (ckpt_path, out_dir) pairs for ICOWM-family models only.

    Skips `baselines/*` since their state_dicts aren't compatible with
    `ICOWM(cfg)` loader used by `eval_all.py`.
    """
    hits: list[tuple[Path, Path]] = []
    for d in ROOT.rglob("checkpoints"):
        if "baselines" in d.parts:
            continue
        for name in CKPT_NAMES:
            cand = d / name
            if cand.is_file():
                hits.append((cand, d.parent))
                break
        else:
            epochs = sorted(d.glob("epoch_*.pt"))
            if epochs:
                hits.append((epochs[-1], d.parent))
    return hits


def main() -> int:
    pairs = find_checkpoints()
    if not pairs:
        print("No checkpoints found under", ROOT)
        return 1
    print(f"Found {len(pairs)} checkpoints to re-evaluate.")
    summary: dict[str, dict] = {}
    for ckpt, out_dir in pairs:
        tag = out_dir.name
        out_json = out_dir / "eval_results_v2.json"
        print(f"\n── Re-eval {tag} ─────────────────")
        print(f"  ckpt: {ckpt}")
        print(f"  out : {out_json}")
        cmd = [
            sys.executable,
            str(REPO / "scripts" / "eval_all.py"),
            "--checkpoint", str(ckpt),
            "--config", str(DEFAULT_CFG),
            "--output-dir", str(out_dir),
            "--tag", tag,
        ]
        try:
            subprocess.run(cmd, check=True, cwd=str(REPO))
        except subprocess.CalledProcessError as e:
            print(f"  FAILED: {e}")
            summary[tag] = {"error": str(e)}
            continue
        if out_json.exists():
            try:
                summary[tag] = json.loads(out_json.read_text())
            except Exception as e:
                summary[tag] = {"error": f"bad json: {e}"}
    agg = ROOT / "reeval_v2_summary.json"
    agg.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote aggregate summary → {agg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
