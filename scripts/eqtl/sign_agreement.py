#!/usr/bin/env python
"""Sign agreement between predicted and observed eQTL effects.

For fine-mapped positives (PIP > 0.75) the predicted alternate-minus-reference
change in expression, averaged over the matched tracks, is compared in sign with
the eQTL effect of the alternate allele. Predictions come from a fine-tuned
model's signed benchmark scores (``benchmark.py``, ``*_effect_signed``) and from
the native AlphaGenome tracks matched to each cell group
(``analyze_native_specificity.matched_track_effects``).

SingleBrain effects are ``beta`` for the effect allele in ``Allele``; the
alternate-allele effect is ``beta`` when ``Allele`` is the alternate allele and
``-beta`` when it is the reference. Rows with ``match_orientation`` other than
``forward`` (indels only, which the benchmark does not score) are dropped. XQTL effects are ``betahat`` from the top-loci
table, whose effect allele is not documented; it is taken to be the alternate
allele, and the script reports XQTL-SingleBrain sign concordance on shared
variants as a check of that assumption.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eqtl.analyze_native_specificity import matched_track_effects  # noqa: E402

KEY = ["panel", "feature", "chrom", "pos"]
XQTL_PANELS = {"Ast": "Ast", "Exc": "Ext", "Inh": "IN", "Mic": "MG", "Oli": "OD", "OPC": "OPC"}
SUMMARIES = {"gene": "gene span", "tss": "TSS bin"}


def load_singlebrain_effects(high_pip_dir: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Alternate-allele effects from per-panel PIP > 0.75 extracts."""
    frames = []
    for path in sorted(high_pip_dir.glob("*.tsv.gz")):
        frame = pd.read_csv(path, sep="\t", dtype={"chr": str})
        frame["panel"] = path.name.removesuffix(".tsv.gz")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[data.susie_pip > 0.75].copy()
    allele_is_alt = data.Allele == data.alt
    allele_is_ref = data.Allele == data.ref
    diagnostics = {
        "rows": int(len(data)),
        "allele_is_alt": int(allele_is_alt.sum()),
        "allele_is_ref": int(allele_is_ref.sum()),
        "allele_other": int((~allele_is_alt & ~allele_is_ref).sum()),
        "match_orientation": data.match_orientation.value_counts().to_dict(),
        "sign_beta_equals_sign_z_original": float((np.sign(data.beta) == np.sign(data.z_original)).mean()),
        "z_ref_equals_minus_z_original_when_allele_is_alt": float(np.isclose(data.z_ref[allele_is_alt], -data.z_original[allele_is_alt]).mean()) if allele_is_alt.any() else None,
        "z_ref_equals_z_original_when_allele_is_ref": float(np.isclose(data.z_ref[allele_is_ref], data.z_original[allele_is_ref]).mean()) if allele_is_ref.any() else None,
    }
    # In "swap" rows (indels) z_ref equals z_original although Allele is the
    # alternate allele, so their orientation is ambiguous; keep forward rows,
    # where Allele is plink_alt and z_ref is -z_original.
    forward = data.match_orientation == "forward"
    data["eqtl_effect"] = np.where(forward & allele_is_alt, data.beta, np.where(forward & allele_is_ref, -data.beta, np.nan))
    data["feature"] = data.feature.str.split(".").str[0]
    data["chrom"] = np.where(data.chr.str.startswith("chr"), data.chr, "chr" + data.chr)
    data = data.dropna(subset=["eqtl_effect"])
    return data[KEY + ["ref", "alt", "eqtl_effect"]], diagnostics


def load_xqtl_effects(xqtl_root: Path) -> pd.DataFrame:
    import pyarrow.dataset as ds

    frames = []
    for cell_type, panel in XQTL_PANELS.items():
        path = xqtl_root / f"{cell_type}_mega_eQTL/PIP_top_parquet/PIP_top.parquet"
        table = ds.dataset(path, format="parquet", partitioning="hive").to_table(filter=ds.field("pip") > 0.75).to_pandas()
        table = table.rename(columns={"gene_id": "feature", "chr": "chrom", "betahat": "eqtl_effect"})
        table["panel"] = panel
        table["chrom"] = table.chrom.astype(str)
        frames.append(table[KEY + ["ref", "alt", "eqtl_effect"]])
    return pd.concat(frames, ignore_index=True)


def unique_effects(effects: pd.DataFrame) -> pd.DataFrame:
    """One effect per variant and gene; drop keys whose duplicate rows disagree in sign."""
    sign = np.sign(effects.eqtl_effect)
    consistent = sign.groupby([effects[k] for k in KEY]).transform(lambda s: s.nunique() == 1)
    return effects.loc[consistent].drop_duplicates(KEY)


def native_signed_scores(native_dir: Path, matches_path: Path, abs_scores_path: Path) -> pd.DataFrame:
    matches = pd.read_csv(matches_path, sep="\t")
    variants, signed = matched_track_effects(native_dir, matches, signed=True)
    _, absolute = matched_track_effects(native_dir, matches)
    saved = pd.read_csv(abs_scores_path, sep="\t")
    if not np.allclose(absolute, saved[["native_tss_effect", "native_gene_effect"]].to_numpy(), rtol=1e-5, atol=1e-8, equal_nan=True):
        raise ValueError(f"Recomputed native matched-track scores differ from {abs_scores_path}")
    out = variants[KEY + ["label", "distance_bp"]].copy()
    out["tss_effect_signed"] = signed[:, 0]
    out["gene_effect_signed"] = signed[:, 1]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def agreement_rows(dataset: str, model: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    subsets = {"all": frame, "<=50kb": frame[frame.distance_bp <= 50_000], ">50kb": frame[frame.distance_bp > 50_000]}
    for subset, part in subsets.items():
        for summary in SUMMARIES:
            predicted = part[f"{summary}_effect_signed"].to_numpy()
            observed = part.eqtl_effect.to_numpy()
            usable = (predicted != 0) & (observed != 0) & np.isfinite(predicted) & np.isfinite(observed)
            agree = np.sign(predicted[usable]) == np.sign(observed[usable])
            n, k = int(usable.sum()), int(agree.sum())
            low, high = wilson(k, n)
            rows.append({
                "dataset": dataset, "model": model, "distance": subset, "summary": summary,
                "n": n, "agree": k, "agreement": k / n if n else float("nan"), "ci_low": low, "ci_high": high,
                "spearman": float(pd.Series(predicted[usable]).corr(pd.Series(observed[usable]), method="spearman")) if n > 2 else float("nan"),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--singlebrain-high-pip", type=Path, required=True)
    parser.add_argument("--xqtl-root", type=Path, default=Path("/gpfs/commons/groups/nygcfaculty/AI_initiative/XQTL_finemap"))
    parser.add_argument("--model-scores", action="append", default=[], metavar="DATASET:LABEL=TSV", help="Signed benchmark scores, e.g. singlebrain:head_only=path")
    parser.add_argument("--native", action="append", default=[], metavar="DATASET=NATIVE_DIR,MATCHES_TSV,SCORES_TSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    singlebrain, diagnostics = load_singlebrain_effects(args.singlebrain_high_pip)
    xqtl = load_xqtl_effects(args.xqtl_root)
    effects = {"singlebrain": unique_effects(singlebrain), "xqtl": unique_effects(xqtl)}

    # XQTL-SingleBrain concordance on shared variants of the same broad panel.
    shared = effects["xqtl"].merge(effects["singlebrain"], on=KEY, suffixes=("_xqtl", "_sb"))
    same_alleles = (shared.ref_xqtl == shared.ref_sb) & (shared.alt_xqtl == shared.alt_sb)
    shared = shared.loc[same_alleles]
    diagnostics["xqtl_singlebrain_shared_positives"] = int(len(shared))
    diagnostics["xqtl_singlebrain_sign_concordance"] = float((np.sign(shared.eqtl_effect_xqtl) == np.sign(shared.eqtl_effect_sb)).mean()) if len(shared) else None
    diagnostics["xqtl_positive_rows"] = int(len(xqtl))
    diagnostics["xqtl_unique_positive_keys"] = int(len(effects["xqtl"]))

    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for item in args.model_scores:
        dataset_label, path = item.split("=", 1)
        dataset, label = dataset_label.split(":", 1)
        predictions[(dataset, label)] = pd.read_csv(path, sep="\t")
    for item in args.native:
        dataset, paths = item.split("=", 1)
        native_dir, matches_path, scores_path = (Path(p) for p in paths.split(","))
        predictions[(dataset, "native")] = native_signed_scores(native_dir, matches_path, scores_path)

    rows = []
    coverage = {}
    for (dataset, model), scores in predictions.items():
        positives = scores.loc[scores.label == 1].drop_duplicates(KEY)
        merged = positives.merge(effects[dataset][KEY + ["eqtl_effect"]], on=KEY, how="inner")
        coverage[f"{dataset}:{model}"] = {"positives_scored": int(len(positives)), "with_eqtl_effect": int(len(merged))}
        merged.to_csv(args.output_dir / f"signed_{dataset}_{model}.tsv.gz", sep="\t", index=False)
        rows.extend(agreement_rows(dataset, model, merged))
    diagnostics["coverage"] = coverage
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "sign_agreement.tsv", sep="\t", index=False, float_format="%.4f")
    (args.output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, default=str))
    print(json.dumps(diagnostics, indent=2, default=str))
    print(result.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
