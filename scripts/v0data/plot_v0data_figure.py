#!/usr/bin/env python
"""Panels for the v0data fine-tuning figure: data, example tracks, held-out and eQTL results.

Each panel is written as a vector PDF (and PNG) at its final size; the panels
are assembled with letters by ``docs/figures/v0data_figure.tex``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from plotnine import (
    aes, guide_legend, guides, coord_flip, element_blank, element_line, element_rect, element_text, facet_grid, facet_wrap,
    geom_abline, geom_area, geom_col, geom_hline, geom_line, geom_point, geom_rect,
    geom_segment, geom_text, geom_tile, ggplot, annotate, labs, position_dodge, scale_color_manual,
    scale_fill_manual, scale_x_continuous, scale_y_continuous, theme, theme_classic, theme_void,
)

MODEL_COLORS = {"Head-only": "#2a78d6", "LoRA": "#eb6834", "LoRA+LoCon": "#1baf7a", "Native matched tracks": "#eda100"}
SPECIES_COLORS = {"human": "#e87ba4", "macaque": "#008300", "marmoset": "#6250d6", "mouse": "#e34948"}
OBSERVED = "#9a9a96"
INK = "#2b2b2a"
SOURCE_LABELS = {
    ("hda", "human"): "HDA, first-trimester brain",
    ("liu_hdma", "human"): "HDMA, fetal multi-organ",
    ("johansen2025", "human"): "Johansen, basal ganglia",
    ("johansen2025", "macaque"): "Johansen, basal ganglia",
    ("johansen2025", "marmoset"): "Johansen, basal ganglia",
    ("zemke2023", "human"): "Zemke 2023, motor cortex",
    ("zemke2023", "macaque"): "Zemke 2023, motor cortex",
    ("zemke2023", "marmoset"): "Zemke 2023, motor cortex",
    ("zemke2023", "mouse"): "Zemke 2023, motor cortex",
    ("zemke2024", "human"): "Zemke 2024, hippocampus",
}
GROUPS = {("hda", "human"): (134, 134), ("liu_hdma", "human"): (186, 186), ("zemke2024", "human"): (18, 18)}


def base_theme():
    return theme_classic(base_size=7, base_family="DejaVu Sans") + theme(
        text=element_text(color=INK),
        axis_text=element_text(color=INK, size=6),
        axis_line=element_line(color=INK, size=0.4),
        axis_ticks=element_line(color=INK, size=0.4),
        strip_background=element_blank(),
        strip_text=element_text(size=7, weight="bold"),
        legend_key_size=8,
        legend_text=element_text(size=6),
        legend_title=element_text(size=6.5),
        panel_grid_major_x=element_line(color="#e6e5e0", size=0.3),
        plot_background=element_rect(fill="white", color="white"),
    )


def source_order() -> list[tuple[str, str]]:
    return list(SOURCE_LABELS)


def source_label(dataset: str, source: str) -> str:
    return f"{SOURCE_LABELS[(dataset, source)]} ({source})"


def short_label(dataset: str, source: str) -> str:
    return f"{SOURCE_LABELS[(dataset, source)].split(',')[0]} ({source})"


def panel_data(out: Path) -> None:
    rows = []
    for dataset, source in source_order():
        atac, rna = GROUPS.get((dataset, source), (47, 47) if dataset == "johansen2025" else (20, 19))
        rows += [(source_label(dataset, source), source, "ATAC", atac), (source_label(dataset, source), source, "RNA", rna)]
    data = pd.DataFrame(rows, columns=["label", "species", "assay", "groups"])
    order = [source_label(d, s) for d, s in source_order()][::-1]
    data["label"] = pd.Categorical(data.label, categories=order, ordered=True)
    data["species"] = pd.Categorical(data.species, categories=list(SPECIES_COLORS), ordered=True)
    plot = (
        ggplot(data, aes("label", "groups", fill="species"))
        + geom_col(width=0.7)
        + geom_text(aes(label="groups"), ha="left", nudge_y=5, size=5.5, color=INK)
        + facet_wrap("~assay")
        + scale_fill_manual(values=SPECIES_COLORS, name="Species")
        + scale_y_continuous(limits=(0, 270), breaks=[0, 100, 200], expand=(0, 0))
        + labs(x="", y="Cell groups")
        + base_theme()
        # Row labels name each species, so the fill legend is redundant.
        + theme(axis_text_x=element_text(size=6), axis_text_y=element_text(size=5.8), legend_position="none", panel_spacing_x=0.04)
        + coord_flip()
    )
    save(plot, out / "panel_data", 3.15, 2.6)


def window_title(row) -> str:
    return f"{row['percentile']:.0f}th-percentile test window, ATAC R = {row['atac_r']:.2f}" if row["percentile"] != 50 else f"Median test window, ATAC R = {row['atac_r']:.2f}"


def gene_lanes(bodies: pd.DataFrame, lo: float, hi: float, kb_per_char: float, max_lanes: int = 3) -> pd.DataFrame:
    """Assign gene bodies to lanes so bodies and labels do not overlap; drop genes that do not fit."""
    bodies = bodies.sort_values("start").copy()
    bodies["mid"] = ((bodies.start.clip(lower=lo) + bodies.end.clip(upper=hi)) / 2)
    half = bodies.gene.str.len() * kb_per_char * 500
    left, right = np.minimum(bodies.start, bodies.mid - half), np.maximum(bodies.end, bodies.mid + half)
    lane_end = [-np.inf] * max_lanes
    lanes = []
    for l, r in zip(left, right):
        lane = next((i for i, e in enumerate(lane_end) if l > e), None)
        lanes.append(lane)
        if lane is not None:
            lane_end[lane] = r
    bodies["lane"] = lanes
    return bodies.dropna(subset=["lane"])


def panel_tracks(example: Path, out: Path, groups: list[str], row, min_cpm: float) -> None:
    chrom, start = row["chrom"], int(row["start"])
    atac = pd.read_csv(f"{example}_atac.tsv.gz", sep="\t")
    atac = atac[atac.group.isin(groups)].copy()
    atac["mb"] = atac.position / 1e6
    pretty = {group: group.replace("_", "/", 1).replace("_", " ") if group.startswith("L") else group for group in groups}
    track_levels = [pretty[g] for g in groups] + ["Genes"]
    atac["track"] = pd.Categorical(atac.group.map(pretty), categories=track_levels, ordered=True)
    genes = pd.read_csv(f"{example}_genes.tsv.gz", sep="\t")
    rna = pd.read_csv(f"{example}_rna.tsv.gz", sep="\t")
    expressed = rna[rna.valid].groupby("gene").observed_cpm.max()
    genes = genes[genes.gene.isin(expressed[expressed >= min_cpm].index)]
    lo, hi = start, start + 131072
    bodies = gene_lanes(genes.drop_duplicates("gene")[["gene", "start", "end"]], lo, hi, kb_per_char=1.6)
    bodies["start"], bodies["end"] = bodies.start.clip(lower=lo), bodies.end.clip(upper=hi)
    n_lanes = int(bodies.lane.max()) + 1 if len(bodies) else 1
    bodies["y"] = (n_lanes - 1 - bodies.lane) * 1.6
    exons = genes.merge(bodies[["gene", "y"]], on="gene")
    exons = exons[(exons.exon_end > lo) & (exons.exon_start < hi)].copy()
    exons["exon_start"], exons["exon_end"] = exons.exon_start.clip(lower=lo), exons.exon_end.clip(upper=hi)
    for frame in (bodies, exons):
        frame["track"] = pd.Categorical(["Genes"] * len(frame), categories=track_levels, ordered=True)
    headroom = pd.DataFrame({"mb": [atac.mb.min()] * 2, "y": [-0.4, (n_lanes - 1) * 1.6 + 1.5], "track": pd.Categorical(["Genes"] * 2, categories=track_levels, ordered=True)})
    long = atac.melt(id_vars=["mb", "track"], value_vars=["observed", "predicted"], var_name="series", value_name="signal")
    long["series"] = long.series.map({"observed": "Observed", "predicted": "Predicted (LoRA)"})

    def y_breaks(limits):
        # The gene track has no meaningful y scale.
        if limits[1] < 5:
            return []
        # 0 and the largest one-significant-digit value below the facet maximum.
        scale = 10 ** np.floor(np.log10(limits[1] * 0.95))
        return [0, float(np.floor(limits[1] * 0.95 / scale) * scale)]

    plot = (
        ggplot()
        + geom_area(long[long.series == "Observed"], aes("mb", "signal", fill="series"), alpha=0.85)
        + geom_line(long[long.series != "Observed"], aes("mb", "signal", color="series"), size=0.4)
        + scale_fill_manual(values={"Observed": OBSERVED}, name="")
        + scale_color_manual(values={"Predicted (LoRA)": MODEL_COLORS["LoRA"]}, name="")
        + scale_y_continuous(breaks=y_breaks)
        + geom_segment(bodies, aes(x="start/1e6", xend="end/1e6", y="y", yend="y"), color=INK, size=0.4)
        + geom_rect(exons, aes(xmin="exon_start/1e6", xmax="exon_end/1e6", ymin="y-0.22", ymax="y+0.22"), fill=INK)
        + geom_text(bodies, aes("mid/1e6", "y+0.85", label="gene"), size=5.2, fontstyle="italic", color=INK)
        + geom_point(headroom, aes("mb", "y"), alpha=0)
        + facet_grid("track ~ .", scales="free_y")
        + scale_x_continuous(expand=(0, 0))
        + labs(x=f"{chrom} position, hg38 (Mb)", y="ATAC signal (RPKM)", title=window_title(row))
        + base_theme()
        + theme(strip_text_y=element_text(angle=0, ha="left", size=6.5, weight="normal"), panel_grid_major_x=element_blank(), axis_text_y=element_text(size=5), legend_position="top", legend_title=element_blank(), legend_box_margin=0, plot_title=element_text(size=7, ha="left"))
    )
    save(plot, out / f"panel_tracks_{row['name']}", 4.55, 2.2)


def panel_rna(example: Path, out: Path, row) -> None:
    genes = row["genes"].split(",")
    rna = pd.read_csv(f"{example}_rna.tsv.gz", sep="\t")
    rna = rna[rna.gene.isin(genes) & rna.valid].copy()
    rna["obs"] = np.log10(1 + rna.observed_cpm)
    rna["pred"] = np.log10(1 + rna.predicted_cpm)
    rna["gene"] = pd.Categorical(rna.gene, categories=genes, ordered=True)
    stats = rna.groupby("gene", observed=True).apply(lambda d: pd.Series({"r": np.corrcoef(d.obs, d.pred)[0, 1]})).reset_index()
    stats["text"] = stats.r.map(lambda v: f"r = {v:.2f}")
    top = rna.loc[rna.groupby("gene", observed=True).observed_cpm.idxmax()]
    pretty = lambda g: g.replace("_", "/", 1).replace("_", " ") if g.startswith("L") else g
    top["label"] = top.group.map(pretty)
    limit = float(max(rna.obs.max(), rna.pred.max())) * 1.1
    plot = (
        ggplot(rna, aes("pred", "obs"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="#b5b4ae", size=0.3)
        + geom_point(color=MODEL_COLORS["LoRA"], size=1.3, stroke=0)
        + geom_text(top, aes(label="label"), ha="right", va="bottom", nudge_x=-0.04, size=5.5, color=INK)
        + geom_text(stats, aes(label="text"), x=0.04 * limit, y=limit * 0.93, ha="left", size=5.8, color=INK)
        + facet_wrap("~gene", ncol=1)
        + scale_x_continuous(limits=(0, limit))
        + scale_y_continuous(limits=(0, limit))
        + labs(x="Predicted, log10(1 + CPM)", y="Observed, log10(1 + CPM)")
        + base_theme()
        + theme(strip_text=element_text(fontstyle="italic", weight="bold"))
    )
    save(plot, out / f"panel_rna_{row['name']}", 2.45, 2.2)


def panel_heldout(evaluation: Path, out: Path) -> None:
    rows = json.loads(evaluation.read_text())["rows"]
    names = {"head_only": "Head-only", "lora": "LoRA", "lora+locon": "LoRA+LoCon"}
    data = pd.DataFrame([
        {"label": short_label(r["dataset"], r["source"]), "species": r["source"], "model": names[r["strategy"]],
         "assay": r["modality"].upper(), "test_r": r["test_r"]}
        for r in rows
    ])
    order = [short_label(d, s) for d, s in source_order()][::-1]
    data["label"] = pd.Categorical(data.label, categories=order, ordered=True)
    data["model"] = pd.Categorical(data.model, categories=list(names.values()), ordered=True)
    means = data.groupby(["assay", "model"], observed=True).test_r.mean().reset_index()
    plot = (
        ggplot(data, aes("label", "test_r", color="model"))
        + geom_hline(means, aes(yintercept="test_r", color="model"), linetype="dashed", size=0.35, alpha=0.8)
        + geom_point(position=position_dodge(width=0.6), size=1.4, stroke=0)
        + facet_wrap("~assay")
        + scale_color_manual(values={k: MODEL_COLORS[k] for k in names.values()}, name="Model")
        + scale_y_continuous(limits=(0, 0.85), breaks=[0, 0.2, 0.4, 0.6, 0.8])
        + labs(x="", y="Test R (held-out folds)")
        + base_theme()
        + theme(legend_position="bottom", axis_text_y=element_text(size=5.8), panel_spacing_x=0.12)
        + coord_flip()
    )
    save(plot, out / "panel_heldout", 3.95, 2.6)


def panel_eqtl(summaries: dict[str, Path], out: Path) -> None:
    order = ["0-1kb", "1-10kb", "10-50kb", "50-100kb", "100-250kb", "250-500kb", ">500kb"]
    names = {"head_only": "Head-only", "lora": "LoRA", "locon": "LoRA+LoCon", "native_matched": "Native matched tracks"}
    frames = [pd.read_csv(path, sep="\t").assign(dataset=name) for name, path in summaries.items()]
    data = pd.concat(frames)
    data = data[(data["mode"] == "gene") & data.distance_bin.isin(order) & data.model.isin(names)].copy()
    data["bin"] = data.distance_bin.map({b: i for i, b in enumerate(order)})
    data["model"] = pd.Categorical(data.model.map(names), categories=list(names.values()), ordered=True)
    data["dataset"] = pd.Categorical(data.dataset, categories=list(summaries), ordered=True)
    plot = (
        ggplot(data, aes("bin", "auroc", color="model"))
        + geom_hline(yintercept=0.5, linetype="dashed", color="#b5b4ae", size=0.3)
        + geom_line(size=0.6)
        + geom_point(size=1.3, stroke=0)
        + facet_wrap("~dataset")
        + scale_color_manual(values=MODEL_COLORS, name="Model")
        + scale_x_continuous(breaks=list(range(len(order))), labels=[b.replace("kb", " kb") for b in order])
        + labs(x="Distance from variant to TSS", y="Gene-span eQTL AUROC")
        + base_theme()
        + theme(axis_text_x=element_text(rotation=30, ha="right"), legend_position="right")
    )
    save(plot, out / "panel_eqtl", 7.1, 2.0)


SILHOUETTES = Path(__file__).resolve().parents[2] / "docs" / "figures" / "silhouettes"
TABLE_DATASETS = [
    ("hda", "Mannens 2024", "HDA, first-trimester brain"),
    ("liu_hdma", "Liu 2026", "HDMA, fetal multi-organ"),
    ("johansen2025", "Johansen 2025", "basal ganglia"),
    ("zemke2023", "Zemke 2023", "motor cortex"),
    ("zemke2024", "Zemke 2024", "hippocampus"),
]


def silhouette_path(species: str):
    """Vector PhyloPic silhouette as a matplotlib Path, y up, scaled to unit height.

    PhyloPic vectors are potrace output, one group with a translate/scale(0.1, -0.1)
    transform and paths built from M, L, C and Z commands (absolute or relative).
    Returns the path and its width/height ratio.
    """
    from matplotlib.path import Path as MplPath

    text = (SILHOUETTES / f"{species}.svg").read_text()
    vertices, codes = [], []
    for d in re.findall(r'\sd="([^"]*)"', text, flags=re.S):
        tokens = re.findall(r"[A-Za-z]|-?\d*\.?\d+(?:e-?\d+)?", d)
        i, cmd, cur, start = 0, None, np.zeros(2), np.zeros(2)
        while i < len(tokens):
            if tokens[i].isalpha():
                cmd = tokens[i]
                i += 1
                if cmd in "Zz":
                    vertices.append(start.copy())
                    codes.append(MplPath.CLOSEPOLY)
                    cur = start.copy()
                    continue
            n = {"M": 2, "L": 2, "C": 6}[cmd.upper()]
            vals = np.array(tokens[i:i + n], dtype=float).reshape(-1, 2)
            i += n
            points = vals + cur if cmd.islower() else vals
            if cmd in "Mm":
                vertices.append(points[0])
                codes.append(MplPath.MOVETO)
                start = points[0].copy()
                cmd = "l" if cmd == "m" else "L"  # implicit lineto after a moveto
            elif cmd in "Ll":
                vertices.append(points[0])
                codes.append(MplPath.LINETO)
            else:
                vertices.extend(points)
                codes.extend([MplPath.CURVE4] * 3)
            cur = points[-1].copy()
    xy = np.array(vertices)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    xy = (xy - lo) / (hi[1] - lo[1])  # potrace y already points up before the group's flip
    return MplPath(xy, codes), (hi[0] - lo[0]) / (hi[1] - lo[1])


def panel_species_table(out: Path, width: float = 3.15, height: float = 2.0) -> None:
    """Dataset by species grid: cell groups per source, species silhouettes as column headers."""
    species = list(SPECIES_COLORS)
    present = {(dataset, source) for dataset, source in source_order()}
    rows, labels = [], []
    for i, (dataset, name, tissue) in enumerate(TABLE_DATASETS):
        y = len(TABLE_DATASETS) - i
        labels.append((y, name, tissue))
        for j, sp in enumerate(species, start=1):
            if (dataset, sp) in present:
                atac, rna = GROUPS.get((dataset, sp), (47, 47) if dataset == "johansen2025" else (20, 19))
                text = str(rna)
                rows.append((j, y, sp, text))
            else:
                rows.append((j, y, "none", ""))
    cells = pd.DataFrame(rows, columns=["x", "y", "species", "text"])
    label_frame = pd.DataFrame(labels, columns=["y", "name", "tissue"])
    header = pd.DataFrame({"x": range(1, len(species) + 1), "name": [s.capitalize() for s in species]})
    top = len(TABLE_DATASETS) + 0.62
    fills = {**SPECIES_COLORS, "none": "#d8d6cf"}
    plot = (
        ggplot()
        + geom_tile(cells, aes("x", "y", fill="species"), width=0.9, height=0.84, alpha=0.3, color="none")
        + geom_text(cells, aes("x", "y", label="text"), size=6.5, color=INK)
        + geom_text(label_frame, aes(y="y + 0.14", label="name"), x=0.42, ha="right", size=6.5, fontweight="bold", color=INK)
        + geom_text(label_frame, aes(y="y - 0.18", label="tissue"), x=0.42, ha="right", size=5.5, color="#6b6a66")
        + geom_text(header, aes("x", label="name"), y=top, va="bottom", size=6.5, color=INK)
        + annotate("text", x=(len(species) + 1) / 2, y=0.42, label="Cell groups per source", ha="center", size=5, color="#6b6a66")
        + scale_fill_manual(values=fills, guide=None)
        + scale_x_continuous(limits=(-1.75, len(species) + 0.5), expand=(0, 0))
        + scale_y_continuous(limits=(0.25, top + 1.5), expand=(0, 0))
        + theme_void(base_size=7, base_family="DejaVu Sans")
        + theme(figure_size=(width, height), plot_background=element_rect(fill="white", color="white"), plot_margin=0.01)
    )
    fig = plot.draw()
    ax = fig.axes[0]
    fig.canvas.draw()
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    origin = ax.transData.transform((0, 0))
    unit_x, unit_y = ax.transData.transform((1, 1)) - origin
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    for j, sp in enumerate(species, start=1):
        path, ratio = silhouette_path(sp)
        h_data = 1.2
        w_data = h_data * ratio * unit_y / unit_x
        if w_data > 0.8:
            h_data *= 0.8 / w_data
            w_data = 0.8
        y0 = top + 0.28
        # Scale x so the drawn aspect ratio matches the silhouette despite unequal data units.
        place = Affine2D().scale(h_data * unit_y / unit_x, h_data).translate(j - w_data / 2, y0)
        ax.add_patch(PathPatch(place.transform_path(path), facecolor=SPECIES_COLORS[sp], edgecolor="none", zorder=3))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    fig.savefig(out / "panel_species_table.pdf")
    fig.savefig(out / "panel_species_table.png", dpi=300)


def save(plot, stem: Path, width: float, height: float) -> None:
    plot.save(stem.with_suffix(".pdf"), width=width, height=height, verbose=False)
    plot.save(stem.with_suffix(".png"), width=width, height=height, dpi=300, verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species-table-only", action="store_true", help="Write only the dataset by species table")
    parser.add_argument("--example-dir", type=Path, help="Directory of predict_example_windows.py outputs")
    parser.add_argument("--selection", type=Path, help="select_example_windows.py output")
    parser.add_argument("--example-prefix", default="zemke2023_human")
    parser.add_argument("--min-cpm", type=float, default=10.0, help="Genes drawn in the gene track must reach this CPM")
    parser.add_argument("--evaluation", type=Path, help="Collated held-out evaluation JSON")
    parser.add_argument("--eqtl-summary", action="append", help="NAME=summary.tsv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_species_table(args.output_dir)
    if args.species_table_only:
        return
    if not (args.example_dir and args.selection and args.evaluation and args.eqtl_summary):
        parser.error("--example-dir, --selection, --evaluation and --eqtl-summary are required unless --species-table-only")
    panel_data(args.output_dir)
    for row in pd.read_csv(args.selection, sep="\t").to_dict("records"):
        example = args.example_dir / f"{args.example_prefix}_{row['chrom']}_{row['start']}"
        panel_tracks(example, args.output_dir, ["Endo", "ODC", "MGC", "ASC", "L2_3_IT"], row, args.min_cpm)
        panel_rna(example, args.output_dir, row)
    panel_heldout(args.evaluation, args.output_dir)
    panel_eqtl(dict(v.split("=", 1) for v in args.eqtl_summary), args.output_dir)


if __name__ == "__main__":
    main()
