"""Compare two collated native-source evaluations per source, modality and strategy.

Inputs are JSON files written by collate_joint_multidataset_evaluations.py. Writes a
tsv of test and validation R for both runs with their difference, a markdown summary
and a scatter of per-source test R (reference on x, comparison on y).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from plotnine import (
    aes,
    facet_wrap,
    geom_abline,
    geom_point,
    ggplot,
    labs,
    scale_color_manual,
    theme,
    theme_bw,
)

KEYS = ["dataset", "source", "strategy", "modality"]
STRATEGY_ORDER = ["head_only", "lora", "lora+locon"]
STRATEGY_COLORS = {"head_only": "#7f7f7f", "lora": "#1f77b4", "lora+locon": "#d62728"}


def load_rows(path: Path) -> pd.DataFrame:
    rows = pd.DataFrame(json.loads(path.read_text())["rows"])
    return rows[KEYS + ["source_epoch", "valid_r", "test_r"]]


def compare(reference: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    merged = reference.merge(comparison, on=KEYS, suffixes=("_reference", "_comparison"), validate="one_to_one")
    if len(merged) != len(reference) or len(merged) != len(comparison):
        raise ValueError("Runs do not cover the same dataset, source, strategy and modality rows.")
    merged["test_r_difference"] = merged["test_r_comparison"] - merged["test_r_reference"]
    merged["valid_r_difference"] = merged["valid_r_comparison"] - merged["valid_r_reference"]
    merged["strategy"] = pd.Categorical(merged["strategy"], STRATEGY_ORDER, ordered=True)
    return merged.sort_values(["strategy", "modality", "dataset", "source"]).reset_index(drop=True)


def summarize(merged: pd.DataFrame) -> pd.DataFrame:
    def block(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "reference_test_r": frame["test_r_reference"].mean(),
                "comparison_test_r": frame["test_r_comparison"].mean(),
                "difference": frame["test_r_difference"].mean(),
                "max_abs_source_difference": frame["test_r_difference"].abs().max(),
            }
        )

    by_modality = merged.groupby(["strategy", "modality"], observed=True).apply(block, include_groups=False).reset_index()
    overall = merged.groupby("strategy", observed=True).apply(block, include_groups=False).reset_index()
    overall["modality"] = "mean"
    return pd.concat([overall, by_modality], ignore_index=True).sort_values(["strategy", "modality"]).reset_index(drop=True)


def plot(merged: pd.DataFrame, reference_label: str, comparison_label: str, output: Path) -> None:
    frame = merged.assign(modality=merged["modality"].str.upper())
    figure = (
        ggplot(frame, aes("test_r_reference", "test_r_comparison", color="strategy"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="#999999")
        + geom_point(size=2.2, alpha=0.85)
        + facet_wrap("~modality", scales="free")
        + scale_color_manual(values=STRATEGY_COLORS, name="Strategy")
        + labs(x=f"Test R, {reference_label}", y=f"Test R, {comparison_label}")
        + theme_bw()
        + theme(figure_size=(7.0, 3.4))
    )
    figure.save(output.with_suffix(".pdf"), verbose=False)
    figure.save(output.with_suffix(".png"), dpi=200, verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--reference-label", default="reference")
    parser.add_argument("--comparison-label", default="comparison")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    merged = compare(load_rows(args.reference), load_rows(args.comparison))
    summary = summarize(merged)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_prefix.with_suffix(".tsv"), sep="\t", index=False, float_format="%.4f")
    summary.to_csv(args.output_prefix.with_name(args.output_prefix.name + "_summary.tsv"), sep="\t", index=False, float_format="%.4f")
    plot(merged, args.reference_label, args.comparison_label, args.output_prefix)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
