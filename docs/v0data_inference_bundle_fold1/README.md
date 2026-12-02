# AlphaGenome v0data fine-tune from the FOLD_1 checkpoint

This release holds AlphaGenome models fine-tuned jointly on five single-cell pseudobulk multiome studies (ten native sources across human, macaque, marmoset and mouse), starting from the AlphaGenome JAX `FOLD_1` checkpoint. Each bundle contains only what is needed for inference: the trained output heads, any backbone adapters, the output track layout, and the exon annotations used for gene-level RNA training. The pretrained AlphaGenome weights are not included and must be obtained separately (see Requirements).

There are three bundles, one per fine-tuning strategy:

| Bundle | Backbone | Selected epoch | Mean test $R$ | ATAC test $R$ | RNA test $R$ |
|---|---|---:|---:|---:|---:|
| `head_only` | frozen | 5 | 0.454 | 0.628 | 0.280 |
| `lora` | LoRA | 18 | 0.505 | 0.660 | 0.350 |
| `lora_locon` | LoRA + LoCon | 15 | 0.500 | 0.668 | 0.332 |

`provenance` in each bundle's `heads.json` records which run and epoch it holds. `evaluation.md` gives per-source values for all three.

## License

These parameters are a derivative of the AlphaGenome model parameters and are distributed under the same terms (`LICENSE`): non-commercial use by non-commercial organizations only, and the same terms apply to any model fine-tuned from them. The `alphagenome-ft` code is distributed separately under its own license.

## Model

- **Backbone.** Pretrained AlphaGenome JAX `FOLD_1`, shared across all sources. The `lora` bundle adds low-rank adapters (LoRA, rank 16, alpha 16) on the attention and pair projections; `lora_locon` also adds low-rank convolution adapters (LoCon, rank 4, alpha 1) on downsampling blocks 2–5. `head_only` leaves the backbone unchanged.
- **Heads.** 20 randomly initialized heads, one ATAC and one RNA head per native source. Multispecies studies (Johansen 2025, Zemke 2023) have a separate head per species.
- **Training.** Heads were first trained on the frozen backbone for 10 epochs; validation peaked at epoch 5, which is the `head_only` checkpoint. Both adapter runs start from the epoch-5 heads with a new AdamW optimizer at learning rate $3\times10^{-4}$, train heads and adapters jointly, and continue the epoch count to epoch 18. Checkpoints were selected by mean validation correlation over the 20 heads. Each epoch gives every native source the same number of optimizer updates. Besides the per-track likelihood loss, some heads have an added double-centered correlation loss (`objective_variant` in the training config).
- **Held-out regions.** `FOLD_1` was pretrained without two of AlphaGenome's genome folds. Windows in its validation fold were used for validation and windows in its test fold for test, so held-out sequence was never a pretraining target. Macaque and marmoset windows were assigned by liftover to hg38. Windows overlapping ATAC artifact regions or ENCODE high-signal regions were excluded from evaluation. The split and exclusion BEDs are in the `alphagenome-ft` repository under `results/v0data/splits_agfold1/` and `results/v0data/atac_artifacts/`.
- **Targets.** ATAC targets are pseudobulk accessibility coverage. Liu, Johansen and Zemke 2024 ATAC were rebuilt from full-depth fragments as coverage per million fragments; HDA and Zemke 2023 use the released tracks. RNA targets are pseudobulk counts per million (CPM) per gene, built from raw counts and supervised only at the gene level (see RNA outputs).
- **Training window.** 131,072 bp.

Held-out performance is the signed double-centered Pearson correlation $R$ between predicted and observed element-by-cell-group matrices, after removing row and column means. It measures recovery of relative structure across genomic elements and cell groups, not absolute scale. Means are over the ten native sources.

## Contents

| Path | Contents |
|---|---|
| `config.json` | checkpoint configuration (heads, adapter settings) |
| `checkpoint/` | Orbax parameters for the heads and adapters |
| `heads.json` | head definitions: track labels, strands, output scaling, organism, reference assembly, provenance (including `base_model_version`) |
| `genes/<head>.npz` | exon geometry and observed pseudobulk CPM for each RNA head |
| `evaluation.md` | held-out correlations per native source and strategy |
| `build-constraints.txt` | build pins for the install command below |
| `LICENSE` | terms of use for these parameters |
| `SHA256SUMS` | checksums; verify with `sha256sum -c SHA256SUMS` |

## Requirements

- A CUDA GPU. The bundles were tested with JAX 0.9.2 on an NVIDIA L40S (48 GB).
- `alphagenome-ft` at tag `v0data-fold1-v1`, whose bundle loader reads the base checkpoint version from `heads.json`, with the tested AlphaGenome commits. Install with [uv](https://docs.astral.sh/uv/) using `build-constraints.txt` from this directory:
  ```bash
  uv venv --python 3.12 ag_v0 && source ag_v0/bin/activate
  uv pip install --build-constraint build-constraints.txt \
    "alphagenome-ft @ git+https://github.com/davidaknowles/alphagenome_ft.git@v0data-fold1-v1" \
    "alphagenome @ git+https://github.com/google-deepmind/alphagenome.git@8e0a9f5f6ab2cf3222b1a11c1bd524a0f7ea344e" \
    "alphagenome_research @ git+https://github.com/google-deepmind/alphagenome_research.git@232fc695d1eab27bac9e94bcd4b50499139ba4e1" \
    "jax[cuda12]==0.9.2"
  ```
  The pins are required. `alphagenome_research` 0.3.0 and later removed a module the loader uses, and `alphagenome_research` generates protobuf code at install time that fails to import if it is built with protobuf 7.
- The pretrained AlphaGenome JAX `FOLD_1` weights (`google/alphagenome/jax/fold_1`) from Kaggle, downloaded under your own acceptance of the AlphaGenome model terms. Pass the downloaded directory as `base_checkpoint_path`; if you omit it, the loader downloads `fold_1` through `kagglehub`. The heads and adapters reproduce the trained model only on `FOLD_1`; loading them onto `all_folds` or another fold gives different predictions without an error.

## Usage

```python
import numpy as np
from alphagenome.data import genome
from alphagenome_research.io import fasta
from alphagenome_research.model import one_hot_encoder
from alphagenome_ft.inference_bundle import (
    gene_expression, head_organism_index, load_gene_annotation,
    load_inference_bundle, predict_heads, read_bundle_heads,
)

BUNDLE = "path/to/lora"
model = load_inference_bundle(
    BUNDLE,
    base_checkpoint_path="path/to/alphagenome/jax/fold_1/1",
    init_seq_len=131072,
)
heads = {head["id"]: head for head in read_bundle_heads(BUNDLE)}

window = genome.Interval("chr19", 44_840_000, 44_840_000 + 131072)
sequence = fasta.FastaExtractor("hg38.fa").extract(window).upper()
x = one_hot_encoder.DNAOneHotEncoder(dtype=np.float32).encode(sequence)[None]

head = heads["zemke2023_rna_human"]
outputs = predict_heads(model, x, head_organism_index(head))
coverage = outputs["zemke2023_rna_human"]["predictions_128bp"][0]  # (1024 bins, 20 tracks)
labels = [track["label"] for track in head["targets"]]

annotation = load_gene_annotation(BUNDLE, "zemke2023_rna_human")
gene_ids, cpm = gene_expression(coverage, annotation, window)  # (genes, 20 groups)
```

`predict_heads` runs all 20 heads in one forward pass and returns, for each head, a dictionary of arrays with shape (batch, positions, tracks). ATAC heads return `predictions_1bp` and `predictions_128bp`; RNA heads return `predictions_128bp`. The prediction is from the forward strand only; average it with the reverse-complement prediction if you need strand symmetry.

GPU kernel autotuning can change predictions slightly between processes. For bit-identical results, set `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"` before importing JAX. Each bundle was checked to reproduce its source checkpoint exactly (all 20 heads, on CPU).

For a variant effect, predict the reference and alternate sequences in the same window and take the difference of the quantity of interest, such as gene-level CPM or ATAC signal near the variant.

## Heads

The organism index selects AlphaGenome's species-specific output embedding: 0 is human and 1 is mouse. Macaque and marmoset heads use the human index with their own genome sequence, as in training. Each head must be given sequence from the assembly it was trained on.

| Head | Assay | Study | Species | Assembly | Organism index | Tracks | Strand layout | Resolutions (bp) |
|---|---|---|---|---|---:|---:|---|---|
| `hda_atac` | ATAC | Mannens first-trimester brain (HDA) | human | hg38 | 0 | 134 | unstranded | 1, 128 |
| `hda_rna` | RNA | Mannens first-trimester brain (HDA) | human | hg38 | 0 | 134 | unstranded | 128 |
| `liu_atac` | ATAC | Liu HDMA fetal multi-organ | human | hg38 | 0 | 186 | unstranded | 1, 128 |
| `liu_rna` | RNA | Liu HDMA fetal multi-organ | human | hg38 | 0 | 372 | +/- interleaved | 128 |
| `allen_atac_human` | ATAC | Johansen 2025 basal ganglia | human | hg38 | 0 | 47 | unstranded | 1, 128 |
| `allen_rna_human` | RNA | Johansen 2025 basal ganglia | human | hg38 | 0 | 94 | +/- interleaved | 128 |
| `allen_atac_macaque` | ATAC | Johansen 2025 basal ganglia | macaque | Mmul_10 (RefSeq names) | 0 | 47 | unstranded | 1, 128 |
| `allen_rna_macaque` | RNA | Johansen 2025 basal ganglia | macaque | Mmul_10 (RefSeq names) | 0 | 94 | +/- interleaved | 128 |
| `allen_atac_marmoset` | ATAC | Johansen 2025 basal ganglia | marmoset | mCalJa1.2.pat.X | 0 | 47 | unstranded | 1, 128 |
| `allen_rna_marmoset` | RNA | Johansen 2025 basal ganglia | marmoset | mCalJa1.2.pat.X | 0 | 94 | +/- interleaved | 128 |
| `zemke2023_atac_human` | ATAC | Zemke 2023 motor cortex | human | hg38 | 0 | 20 | unstranded | 1, 128 |
| `zemke2023_rna_human` | RNA | Zemke 2023 motor cortex | human | hg38 | 0 | 20 | unstranded | 128 |
| `zemke2023_atac_macaque` | ATAC | Zemke 2023 motor cortex | macaque | rheMac10 | 0 | 20 | unstranded | 1, 128 |
| `zemke2023_rna_macaque` | RNA | Zemke 2023 motor cortex | macaque | rheMac10 | 0 | 20 | unstranded | 128 |
| `zemke2023_atac_marmoset` | ATAC | Zemke 2023 motor cortex | marmoset | calJac4 | 0 | 20 | unstranded | 1, 128 |
| `zemke2023_rna_marmoset` | RNA | Zemke 2023 motor cortex | marmoset | calJac4 | 0 | 20 | unstranded | 128 |
| `zemke2023_atac_mouse` | ATAC | Zemke 2023 motor cortex | mouse | mm10 | 1 | 20 | unstranded | 1, 128 |
| `zemke2023_rna_mouse` | RNA | Zemke 2023 motor cortex | mouse | mm10 | 1 | 20 | unstranded | 128 |
| `zemke2024_all_atac` | ATAC | Zemke 2024 hippocampal aging | human | hg38 | 0 | 18 | unstranded | 1, 128 |
| `zemke2024_all_rna` | RNA | Zemke 2024 hippocampal aging | human | hg38 | 0 | 22 | unstranded | 128 |

Track order is the order of `targets` in `heads.json`; always look labels up there rather than hardcoding positions. In stranded RNA heads, each cell group has a `+` channel followed by a `-` channel.

## RNA outputs

RNA heads were trained only against gene-level pseudobulk CPM; the per-bin coverage loss had weight zero. The 128 bp output is therefore not a calibrated coverage track. Its training-time readout is a gene-level value $\hat{y}_{g,c}=\sum_{b} w_{g,b}\,\hat{x}_{b,c}$, where $\hat{x}_{b,c}$ is the prediction for 128 bp bin $b$ and track $c$, and $w_{g,b}\in[0,1]$ is the fraction of bin $b$ covered by exons of gene $g$. For stranded heads, the channel on the gene's strand is used. `gene_expression` computes this readout, so its output is on the scale of the training CPM (the loss compared $\log(1+\hat{y})$ with $\log(1+y)$). Only genes whose full annotated span lies inside the window are returned, which matches training.

Some RNA groups had no training signal and their outputs should not be used:

- Zemke 2023 (all four species): `L5_IT`.
- Zemke 2024: `Astro1_all`, `Astro2_all`, `Micro1_all` and `Micro2_all`.

The `group_valid` array in each `genes/<head>.npz` records this. The same files contain the observed training CPM (`cpm`, groups × genes) for comparison with predictions.

## ATAC outputs

ATAC predictions are in the units of each study's training target, after the per-track scaling stored in `heads.json` (`nonzero_mean`). Units differ between studies, so compare values within a head rather than across heads.

## Caveats

- Performance was evaluated on held-out genome regions from the training cell groups, not on new samples or new cell types.
- Held-out RNA correlation is lower than ATAC for every source.
- The adapter models are better on held-out tracks, but on fine-mapped single-nucleus brain eQTLs the `head_only` model discriminates high- from low-PIP variants better than either adapter model.
