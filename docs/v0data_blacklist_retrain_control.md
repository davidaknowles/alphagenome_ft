# Blacklist retraining control for the joint multiome fine-tune

This note summarizes a control for the joint multiome fine-tune of the AlphaGenome FOLD_1 checkpoint (head-only, LoRA and LoRA+LoCon). The released checkpoints were trained on windows that include ATAC artifact regions, which were removed only at evaluation. We retrained all three models with those windows removed from training as well and compared both sets of models on the same held-out windows.

## Summary

- Mean test R over the 20 heads (10 sources × ATAC/RNA) changed by -0.001 (head-only), -0.006 (LoRA) and +0.010 (LoRA+LoCon). ATAC means changed by at most 0.002 and every per-source ATAC value by at most 0.007.
- RNA means changed by -0.002, -0.014 and +0.019, in opposite directions for the two adapter arms. Per-source RNA values moved by up to 0.16 (HDA under LoRA), so per-source RNA points in a figure reflect run-to-run variation as well as the strategy.
- The ordering head-only < LoRA ≈ LoRA+LoCon holds in both sets. LoRA is ahead by 0.005 in the released models and LoRA+LoCon by 0.010 in the retrained models, consistent with calling them tied.
- Pooled gene-span eQTL AUROC changed by at most 0.016 with no consistent direction, and head-only remains the best of the three on both eQTL sets.
- Recommendation: keep the current figure, per-source table and released weights. The control can be reported in one sentence (below).

## Setup

The blacklist for each source is the union of three region sets: 128 bp bins whose minimum across cell groups is at least 10 times the source's 99.99th percentile of ATAC signal (padded by 1 kb), 131,072 bp windows whose summed ATAC signal is at least twice the 99th percentile over windows, and the ENCODE blacklist v2 High Signal Regions for hg38 and mm10. Windows overlapping a region were removed from training, validation and test. This removed 10% of training windows for the human sources, 17% for mouse, and under 0.1% for macaque and marmoset, which have no ENCODE blacklist.

Training otherwise followed the released recipe (head warmup from random initialization, then LoRA rank 16 or LoRA rank 16 plus LoCon rank 4 from the selected warmup epoch, learning rate 3e-4, global batch 8, up to 18 epochs, best epoch by mean validation R). Selected epochs were 6 for head-only, 15 for LoRA and 14 for LoRA+LoCon, against 5, 18 and 15 for the released models. Both sets of models were evaluated on the same blacklist-filtered validation and test windows, so the reference numbers below are those in the released per-source results.

## Mean test R

| Strategy | Released mean | Retrained mean | Released ATAC | Retrained ATAC | Released RNA | Retrained RNA |
|---|---:|---:|---:|---:|---:|---:|
| head-only | 0.454 | 0.453 | 0.628 | 0.629 | 0.280 | 0.277 |
| LoRA | 0.505 | 0.499 | 0.660 | 0.662 | 0.350 | 0.336 |
| LoRA+LoCon | 0.500 | 0.509 | 0.668 | 0.668 | 0.332 | 0.351 |

Mean validation R was 0.471, 0.518 and 0.524 for the released models and 0.466, 0.525 and 0.522 for the retrained models.

## Per-source test R

ATAC

| Source | head-only released | head-only retrained | LoRA released | LoRA retrained | LoRA+LoCon released | LoRA+LoCon retrained |
|---|---:|---:|---:|---:|---:|---:|
| `hda human` | 0.750 | 0.750 | 0.767 | 0.769 | 0.771 | 0.770 |
| `johansen2025 human` | 0.561 | 0.561 | 0.590 | 0.591 | 0.594 | 0.595 |
| `johansen2025 macaque` | 0.572 | 0.573 | 0.606 | 0.607 | 0.612 | 0.612 |
| `johansen2025 marmoset` | 0.484 | 0.485 | 0.540 | 0.541 | 0.552 | 0.549 |
| `liu_hdma human` | 0.745 | 0.746 | 0.751 | 0.752 | 0.749 | 0.752 |
| `zemke2023 human` | 0.657 | 0.658 | 0.683 | 0.685 | 0.691 | 0.691 |
| `zemke2023 macaque` | 0.587 | 0.587 | 0.627 | 0.628 | 0.637 | 0.637 |
| `zemke2023 marmoset` | 0.589 | 0.590 | 0.640 | 0.645 | 0.652 | 0.659 |
| `zemke2023 mouse` | 0.651 | 0.652 | 0.688 | 0.691 | 0.704 | 0.701 |
| `zemke2024 human` | 0.687 | 0.688 | 0.711 | 0.714 | 0.717 | 0.716 |

RNA

| Source | head-only released | head-only retrained | LoRA released | LoRA retrained | LoRA+LoCon released | LoRA+LoCon retrained |
|---|---:|---:|---:|---:|---:|---:|
| `hda human` | 0.150 | 0.176 | 0.420 | 0.262 | 0.193 | 0.253 |
| `johansen2025 human` | 0.315 | 0.319 | 0.425 | 0.367 | 0.407 | 0.437 |
| `johansen2025 macaque` | 0.282 | 0.309 | 0.359 | 0.402 | 0.362 | 0.376 |
| `johansen2025 marmoset` | 0.234 | 0.211 | 0.229 | 0.237 | 0.223 | 0.277 |
| `liu_hdma human` | 0.210 | 0.230 | 0.223 | 0.275 | 0.283 | 0.268 |
| `zemke2023 human` | 0.268 | 0.235 | 0.312 | 0.303 | 0.304 | 0.318 |
| `zemke2023 macaque` | 0.322 | 0.300 | 0.398 | 0.330 | 0.372 | 0.382 |
| `zemke2023 marmoset` | 0.422 | 0.399 | 0.432 | 0.463 | 0.464 | 0.448 |
| `zemke2023 mouse` | 0.275 | 0.290 | 0.351 | 0.384 | 0.378 | 0.390 |
| `zemke2024 human` | 0.320 | 0.305 | 0.353 | 0.339 | 0.330 | 0.356 |

![Per-source test R, released against retrained](../results/v0data/blacklist_retrain_comparison.png)

## eQTL gene-span AUROC

| Strategy | SingleBrain released | SingleBrain retrained | XQTL released | XQTL retrained |
|---|---:|---:|---:|---:|
| head-only | 0.566 | 0.549 | 0.644 | 0.638 |
| LoRA | 0.511 | 0.527 | 0.614 | 0.625 |
| LoRA+LoCon | 0.532 | 0.533 | 0.631 | 0.628 |

## Suggested Methods text

"Windows overlapping ATAC artifact regions (bins with extreme signal in every cell group, windows with extreme summed signal, and ENCODE blacklist v2 High Signal Regions for human and mouse) were excluded from validation and test. As a control, we retrained all three models with these windows also excluded from training. On the same held-out windows, mean test R changed by -0.001, -0.006 and +0.010 for head-only, LoRA and LoRA+LoCon, so we report the models trained on all windows."

## Files

- Released models, blacklist-filtered held-out set: `results/v0data/all_gene_source_specific_raw_zemke_atac_agfold1_headwarm5_blacklist_all_old_native.{json,md}`
- Retrained models, same held-out set: `results/v0data/all_gene_source_specific_raw_zemke_atac_agfold1_blall_headwarm6_retrained_native.{json,md}` (same format)
- Per-source differences and summary: `results/v0data/blacklist_retrain_comparison.tsv`, `results/v0data/blacklist_retrain_comparison_summary.tsv`, figure `results/v0data/blacklist_retrain_comparison.{pdf,png}`
- eQTL: `results/eqtl_agfold1_blall/overall_performance.tsv` against `results/eqtl_agfold1/overall_performance.tsv`
- Split and blacklist BEDs: `results/v0data/splits_agfold1/README.md`
