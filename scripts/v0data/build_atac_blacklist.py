#!/usr/bin/env python
"""Build per-source ATAC artifact blacklists and a dataset config that excludes them.

For each source scanned by ``scan_atac_artifacts.py``, a region is blacklisted
if a 128 bp bin's minimum signal across all cell groups is at least
``--bin-factor`` times the genome-wide 99.99th percentile of that minimum
(padded by ``--pad``), or if a 131,072 bp window's summed signal is at least
``--block-factor`` times the ``--block-reference-quantile`` of all windows. Sources on an assembly given with
``--encode`` also get the ENCODE blacklist entries whose reason starts with one
of ``--encode-reasons``. Windows overlapping a region are dropped from every
split of that source, in training and evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphagenome_ft.finetune.target_artifacts import blacklist_regions, extreme_blocks


def overlapping_windows(windows: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    hit = np.zeros(len(windows), dtype=bool)
    for chrom, group in regions.groupby("chrom"):
        index = np.where((windows.chrom == chrom).to_numpy())[0]
        starts, ends = group.start.to_numpy(), group.end.to_numpy()
        for i in index:
            hit[i] = bool(((starts < windows.end.iat[i]) & (ends > windows.start.iat[i])).any())
    return hit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--input-config", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--bin-factor", type=float, default=10.0)
    parser.add_argument("--block-factor", type=float, default=2.0)
    parser.add_argument("--block-reference-quantile", type=float, default=0.99)
    parser.add_argument("--pad", type=int, default=1000)
    parser.add_argument("--encode", action="append", default=[], help="ASSEMBLY=blacklist.bed.gz, matched to the FASTA basename (e.g. hg38 for hg38.fa)")
    parser.add_argument("--encode-reasons", default="High Signal Region", help="Semicolon-separated reason prefixes to keep")
    args = parser.parse_args()
    config = json.loads(args.input_config.read_text())
    encode = {k: v for k, _, v in (e.partition("=") for e in args.encode)}
    reasons = tuple(r for r in args.encode_reasons.split(";") if r)
    summary = {}
    for dataset in config["datasets"]:
        for source in dataset["sources"]:
            name = f"{dataset['name']}_{source['name']}"
            parts = []
            quantiles = args.scan_dir / f"{name}_quantiles.json"
            if quantiles.exists():
                q9999 = json.loads(quantiles.read_text())["q9999"]
                bins = pd.read_csv(args.scan_dir / f"{name}_extreme_bins.tsv.gz", sep="\t")
                blocks = pd.read_csv(args.scan_dir / f"{name}_blocks.tsv.gz", sep="\t")
                parts.append(blacklist_regions(bins, args.bin_factor * q9999, pad=args.pad).assign(reason="extreme_bin"))
                parts.append(extreme_blocks(blocks, args.block_factor, args.block_reference_quantile).assign(reason="extreme_window"))
            assembly = Path(source["fasta"]).name.split(".")[0]
            if assembly in encode:
                table = pd.read_csv(encode[assembly], sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chrom", "start", "end", "reason"])
                table = table[table.reason.str.startswith(reasons)]
                parts.append(table.assign(reason="encode_" + table.reason.str.replace(" ", "_").str.lower()))
            if not parts:
                continue
            regions = pd.concat(parts).sort_values(["chrom", "start"])
            if regions.empty:
                # The training loader rejects an empty BED; nothing to exclude.
                summary[name] = {"regions": {}, "windows_removed_by_reason": {}, "windows_removed": {}}
                continue
            bed = args.scan_dir / f"{name}_blacklist.bed"
            regions[["chrom", "start", "end", "reason"]].to_csv(bed, sep="\t", header=False, index=False)
            source["exclude_intervals_bed"] = str(bed.resolve())
            windows = pd.read_csv(source["split_intervals_bed"], sep="\t", header=None, usecols=[0, 1, 2, 3], names=["chrom", "start", "end", "split"])
            removed = {}
            for reason, group in regions.groupby("reason"):
                removed[reason] = windows[overlapping_windows(windows, group)].split.value_counts().to_dict()
            total = windows.assign(hit=overlapping_windows(windows, regions)).groupby("split").hit.agg(["sum", "size"])
            summary[name] = {"regions": regions.reason.value_counts().to_dict(), "windows_removed_by_reason": removed, "windows_removed": {k: f"{int(v['sum'])}/{int(v['size'])}" for k, v in total.iterrows()}}
    config["artifact_blacklist"] = {"bin_factor": args.bin_factor, "block_factor": args.block_factor, "block_reference_quantile": args.block_reference_quantile, "pad": args.pad, "encode": encode, "encode_reasons": list(reasons), "sources": summary}
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
