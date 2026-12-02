"""Export a selected v0data checkpoint as a portable inference bundle."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from alphagenome_ft.inference_bundle import export_inference_bundle, write_checksums

REPO_ROOT = Path(__file__).resolve().parents[2]

# Assemblies behind the training FASTA basenames in the v0data dataset configs.
REFERENCE_ASSEMBLIES = {
    "hg38.fa": "hg38 (GRCh38), UCSC chromosome names",
    "macaque.fa": "Mmul_10 (GCF_003339765.1), RefSeq accession names",
    "marmoset.fa": "mCalJa1.2.pat.X (GCA_011100555.2), chr-style names",
    "rheMac10.fa": "rheMac10 (UCSC)",
    "calJac4.fa": "calJac4 (UCSC)",
    "mm10.fa": "mm10 (UCSC)",
}


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected checkpoint, e.g. <run>/best.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, help="Native-source evaluation JSON for the run.")
    parser.add_argument(
        "--docs",
        type=Path,
        default=REPO_ROOT / "docs/v0data_inference_bundle",
        help="Directory whose files (README.md, AGENTS.md, ...) are copied into the bundle.",
    )
    parser.add_argument(
        "--base-model-version",
        default="all_folds",
        help="AlphaGenome JAX checkpoint the run was fine-tuned from, e.g. FOLD_1. The loader downloads this version.",
    )
    parser.add_argument(
        "--dataset-config",
        type=Path,
        help="datasets.json used for training. Required for runs without continuation.json (head-only warmups).",
    )
    args = parser.parse_args()

    run_dir = args.checkpoint.resolve().parent
    # Adapter runs continue a head warmup and record it in continuation.json; warmup runs have none.
    continuation_path = run_dir / "continuation.json"
    continuation = json.loads(continuation_path.read_text()) if continuation_path.exists() else {}
    dataset_config = args.dataset_config or REPO_ROOT / continuation["dataset_config"]
    metrics = json.loads((args.checkpoint / "metrics.json").read_text())
    checkpoint_config = json.loads((args.checkpoint / "config.json").read_text())
    # continuation.json carries LoCon settings even for LoRA-only arms; keep those the checkpoint uses.
    prefixes = tuple(
        prefix
        for prefix, key in (("lora_", "backbone_lora_config"), ("locon_", "backbone_locon_config"))
        if checkpoint_config.get(key)
    )
    provenance = {
        "run": run_dir.name,
        "selected_checkpoint": args.checkpoint.name,
        "epoch": metrics["epoch"],
        "global_step": metrics["global_step"],
        "adapters": {key: continuation[key] for key in continuation if prefixes and key.startswith(prefixes)},
        "head_warmup_checkpoint": Path(continuation["source_checkpoint"]).name if continuation else None,
        "dataset_config": Path(dataset_config).parent.name,
        "alphagenome_ft_commit": _git_commit(),
        "base_model": f"AlphaGenome JAX {args.base_model_version}",
        "base_model_version": args.base_model_version,
        "reference_assemblies": REFERENCE_ASSEMBLIES,
    }
    if args.evaluation is not None:
        provenance["evaluation"] = args.evaluation.stem
    bundle = export_inference_bundle(
        args.checkpoint, dataset_config, args.output, provenance=provenance
    )
    if args.evaluation is not None:
        (bundle / "evaluation.md").write_text(args.evaluation.with_suffix(".md").read_text())
    for path in sorted(args.docs.glob("*")):
        if path.is_file():
            (bundle / path.name).write_text(path.read_text())
    write_checksums(bundle)
    print(f"wrote {bundle}")


if __name__ == "__main__":
    main()
