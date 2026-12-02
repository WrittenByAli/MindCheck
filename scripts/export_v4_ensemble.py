"""Export all three v4 confirmation seeds as DeployableModel files for the app's ensemble.

Reuses the training checkpoints scripts/run_v4.py already produced and the per-seed
biases tune_logit_bias.py fit on corrected-label validation (never on test data). See
docs/V4_PROTOCOL.md. Writes models/checkpoints/mindcheck_v4_ensemble_s{42,123,999}.pt
plus a .json sidecar each; never touches mindcheck_final.*.

Usage::

    .venv\\Scripts\\python.exe scripts/export_v4_ensemble.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import final_training as ft  # noqa: E402
import torch  # noqa: E402

from src.models.inference import DeployableModel, load_deployable, save_deployable  # noqa: E402
from src.models.logger import load_checkpoint  # noqa: E402

CKPT = _REPO_ROOT / "models" / "checkpoints"
V4_DIR = _REPO_ROOT / "experiments" / "v4"
VARIANT, TAG = "S3_stm_no_ties", "_v4"
SEEDS = (42, 123, 999)
CLASS_NAMES = ["K_STORM", "Q_EXP", "OUTPOST", "ROOK_FILE", "CHAIN_UNDERMINE", "NO_PLAN"]


def export_seed(seed: int) -> Path:
    cfg = ft.VARIANTS[VARIANT]
    bias_file = V4_DIR / f"bias_{VARIANT}_s{seed}.json"
    bias = json.loads(bias_file.read_text(encoding="utf-8"))["bias"]
    model = DeployableModel(
        keep=cfg["keep"], bias=[bias[c] for c in CLASS_NAMES], dropout=cfg["dropout"]
    )
    load_checkpoint(ft._ckpt_path(VARIANT, seed, TAG), model.backbone)
    model.eval()
    out = CKPT / f"mindcheck_v4_ensemble_s{seed}.pt"
    save_deployable(
        model, out, {"variant": VARIANT, "seed": seed, "protocol": "docs/V4_PROTOCOL.md"}
    )
    reloaded = load_deployable(out)
    with torch.no_grad():
        dummy = torch.zeros(1, 112, 8, 8)
        if not torch.equal(model(dummy), reloaded(dummy)):
            raise AssertionError(f"seed {seed}: reloaded model does not match the saved one.")
    (out.with_suffix(".json")).write_text(
        json.dumps(
            {
                "version": "v4 ensemble member",
                "variant": VARIANT,
                "seed": seed,
                "keep_channels": cfg["keep"],
                "class_names": CLASS_NAMES,
                "logit_bias": bias,
                "labels": "rule-engine weak labels (side_to_move_v2); not human annotation",
                "protocol": "docs/V4_PROTOCOL.md",
                "note": "One member of a 3-seed averaged ensemble; see mindcheck_v4_ensemble.json.",
            },
            indent=2,
        )
    )
    return out


def write_aggregate_metrics(holdout4_results: Optional[Path] = None) -> None:
    """A small metrics file in the shape the About page already reads for 'final'."""
    path = holdout4_results or (V4_DIR / "holdout4_results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    ens = data["models"]["v4_ensemble"]
    meta = {
        "variant": f"{VARIANT} (3-seed ensemble)",
        "seed": "42, 123, 999 (averaged)",
        "labels": "rule-engine weak labels (side_to_move_v2); not human annotation",
        "known_limitations": [
            "CHAIN_UNDERMINE",
            "failed the preset per-seed overfitting gap check (docs/V4_PROTOCOL.md gate B)",
        ],
        "holdout_full_closest_to_live_use": {
            "bias_macro_f1": ens["all_positions"]["adjusted"]["macro_f1"],
            "bias_accuracy": ens["all_positions"]["adjusted"]["accuracy"],
            "bias_per_class_f1": {
                c: v["f1"] for c, v in ens["all_positions"]["adjusted"]["per_class"].items()
            },
        },
        "holdout_filtered": {
            "bias_macro_f1": ens["filtered"]["adjusted"]["macro_f1"],
            "bias_accuracy": ens["filtered"]["adjusted"]["accuracy"],
        },
        "holdout_sizes": {"full": {"games": 6000, "windows": r_n(ens)}},
        "protocol": "docs/V4_PROTOCOL.md",
    }
    (CKPT / "mindcheck_v4_ensemble.json").write_text(json.dumps(meta, indent=2))


def r_n(ens: dict) -> int:
    return sum(v["support"] for v in ens["all_positions"]["adjusted"]["per_class"].values())


def main() -> int:
    for seed in SEEDS:
        out = export_seed(seed)
        print(f"wrote {out}")
    write_aggregate_metrics()
    print(f"wrote {CKPT / 'mindcheck_v4_ensemble.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
