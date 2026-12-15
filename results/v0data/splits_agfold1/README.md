# FOLD_1-aligned window splits and ATAC blacklists for the v0data fine-tune

These files define the training, validation and test windows used for the v0data joint multiome fine-tune of the AlphaGenome FOLD_1 checkpoint, and the regions excluded from all splits. Together they reproduce the held-out sets behind the reported per-source correlations.

## Split BEDs

`{dataset}_{source}.bed.gz`: one row per 131,072 bp window on a stride-131,072 grid from the start of each chromosome. Columns are chromosome, start, end (0-based, half-open) and split (`train`, `valid` or `test`). These are the files the training and evaluation code read (`split_intervals_bed` in the dataset config).

`full/{dataset}_{source}.bed.gz`: the same labels before validation and test windows were subsampled. Training windows are identical in both.

`split_summary.json`: per source, the number of tiled windows, windows dropped for mixing splits, held-out windows available before subsampling, and the final split sizes.

Coordinates are in each source's own assembly:

| Source | Assembly | Chromosome names |
|---|---|---|
| `hda_human`, `liu_hdma_human`, `johansen2025_human`, `zemke2023_human`, `zemke2024_human` | hg38 | UCSC |
| `zemke2023_mouse` | mm10 | UCSC |
| `zemke2023_macaque` | rheMac10 | UCSC |
| `johansen2025_macaque` | Mmul_10 (same sequence as rheMac10) | RefSeq (`NC_041754.1`, ...) |
| `zemke2023_marmoset` | calJac4 | UCSC |
| `johansen2025_marmoset` | mCalJa1.2 (GCA_011100555.2) | UCSC-style (`chr1`, ...) |

Windows cover canonical autosomes and chrX.

### How windows were labeled

The FOLD_1 checkpoint was pretrained without two of AlphaGenome's genome folds; its validation fold labels our `valid` windows and its test fold our `test` windows, so held-out windows contain no sequence the backbone saw as a pretraining target.

- Human and mouse windows are labeled directly from the fold regions. A window is `train` if it touches no held-out region, and `valid` or `test` if it lies in that split with no bases in another split.
- Macaque and marmoset windows are split into 4 kb bins that are lifted to hg38 (UCSC rheMac10ToHg38 and calJac4ToHg38 chains, minimum match 0.5; Johansen marmoset is first lifted mCalJa1.2 to calJac4 with minimum match 0.95). A window is held out if at least 20% of its bins map into one held-out split and at most 5% into another, so sequence orthologous to held-out human regions is also held out.
- Windows that mix splits are dropped (0.4 to 4.4% per source).
- Validation and test windows are subsampled with a fixed seed (20261019, combined with a hash of the assembly FASTA name) to the number of windows each source had on chromosomes 8 and 9 in an earlier chromosome split.

Code: `alphagenome_ft/finetune/fold_split.py` (fold regions, liftover and labeling) and `scripts/v0data/prepare_alphagenome_fold_split.py` (config rewrite and subsampling).

## ATAC blacklists

`results/v0data/atac_artifacts/{dataset}_{source}_blacklist.bed`: regions flagged as ATAC artifacts for that source. Any window overlapping a region is removed from validation and test when reporting held-out correlations. Columns are chromosome, start, end and reason:

- `extreme_bin`: 128 bp bins whose minimum across cell groups is at least 10 times the genome-wide 99.99th percentile of the source's ATAC signal, padded by 1 kb.
- `extreme_window`: windows whose summed ATAC signal is at least twice the 99th percentile over windows.
- `encode_high_signal_region`: ENCODE blacklist v2 "High Signal Region" entries (Amemiya et al. 2019), for hg38 and mm10 sources only. Low Mappability entries are not used.

`johansen2025_marmoset` has no flagged region and no blacklist file. `results/v0data/atac_artifacts/blacklist_all_summary.json` lists the regions and windows removed per source, reason and split. Code: `scripts/v0data/scan_atac_artifacts.py` and `scripts/v0data/build_atac_blacklist.py`.

Reported held-out correlations use the split BEDs here with these blacklists applied (for example, test windows per source fall from 1,055 to 1,019 or 1,020 for human and from 950 to 845 for mouse).

The released checkpoints were trained before these blacklists existed, so their training windows include the flagged regions. As a control, the head-only, LoRA and LoRA+LoCon models were retrained with flagged windows also removed from training (10% of training windows for human sources, 17% for mouse and under 0.1% for macaque and marmoset, which have no ENCODE blacklist). On the same held-out windows, mean test R changed by -0.001, -0.006 and +0.010 respectively, so the released checkpoints are kept.
