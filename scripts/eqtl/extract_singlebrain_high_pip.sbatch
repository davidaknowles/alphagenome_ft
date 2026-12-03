#!/bin/bash
# Keep the PIP > 0.75 rows (all columns, including Allele, beta, z_original and
# z_ref) of each SingleBrain fine-mapping table, one array task per panel, for
# eQTL sign-agreement analysis. Requires OUTPUT_DIR; FINEMAP_DIR is optional.
#SBATCH --job-name=sb_high_pip
#SBATCH --partition=cpu,io
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --array=0-34

set -euo pipefail
: "${OUTPUT_DIR:?OUTPUT_DIR is required}"
finemap_dir="${FINEMAP_DIR:-/gpfs/commons/groups/knowles_lab/atokolyi/public/singlebrain_full_finemap}"
mapfile -t paths < <(ls "$finemap_dir"/*_all.susie_all_pip.tsv.gz)
path="${paths[$SLURM_ARRAY_TASK_ID]}"
panel="$(basename "$path" _all.susie_all_pip.tsv.gz)"
mkdir -p "$OUTPUT_DIR"
# susie_pip is the last column; check the header so a layout change fails loudly.
zcat "$path" | awk -F'\t' 'NR == 1 { if ($NF != "susie_pip") exit 3; print; next } $NF > 0.75' | gzip > "$OUTPUT_DIR/${panel}.tsv.gz.tmp"
mv "$OUTPUT_DIR/${panel}.tsv.gz.tmp" "$OUTPUT_DIR/${panel}.tsv.gz"
