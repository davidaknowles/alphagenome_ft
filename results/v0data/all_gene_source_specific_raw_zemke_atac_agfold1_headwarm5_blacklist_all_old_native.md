# Joint native-source evaluation

Each row evaluates both modality heads from the same union model on one native source. R is signed double-centered Pearson correlation.

| Dataset | Source | Strategy | Epoch | ATAC valid R | ATAC test R | RNA valid R | RNA test R |
|---|---|---|---:|---:|---:|---:|---:|
| `hda` | `human` | `head_only` | 5 | 0.7435 | 0.7495 | 0.3935 | 0.1502 |
| `liu_hdma` | `human` | `head_only` | 5 | 0.7228 | 0.7447 | 0.2965 | 0.2098 |
| `johansen2025` | `human` | `head_only` | 5 | 0.5392 | 0.5609 | 0.2749 | 0.3150 |
| `johansen2025` | `macaque` | `head_only` | 5 | 0.5430 | 0.5715 | 0.3184 | 0.2820 |
| `johansen2025` | `marmoset` | `head_only` | 5 | 0.4822 | 0.4837 | 0.2105 | 0.2342 |
| `zemke2023` | `human` | `head_only` | 5 | 0.6414 | 0.6574 | 0.3426 | 0.2678 |
| `zemke2023` | `macaque` | `head_only` | 5 | 0.5850 | 0.5872 | 0.4519 | 0.3218 |
| `zemke2023` | `marmoset` | `head_only` | 5 | 0.6084 | 0.5892 | 0.5070 | 0.4216 |
| `zemke2023` | `mouse` | `head_only` | 5 | 0.6439 | 0.6507 | 0.1006 | 0.2745 |
| `zemke2024` | `human` | `head_only` | 5 | 0.6614 | 0.6866 | 0.3510 | 0.3196 |
| `hda` | `human` | `lora` | 18 | 0.7622 | 0.7667 | 0.3992 | 0.4197 |
| `liu_hdma` | `human` | `lora` | 18 | 0.7282 | 0.7507 | 0.4469 | 0.2231 |
| `johansen2025` | `human` | `lora` | 18 | 0.5706 | 0.5897 | 0.2508 | 0.4250 |
| `johansen2025` | `macaque` | `lora` | 18 | 0.5833 | 0.6059 | 0.4634 | 0.3589 |
| `johansen2025` | `marmoset` | `lora` | 18 | 0.5379 | 0.5396 | 0.2947 | 0.2292 |
| `zemke2023` | `human` | `lora` | 18 | 0.6735 | 0.6833 | 0.3873 | 0.3123 |
| `zemke2023` | `macaque` | `lora` | 18 | 0.6249 | 0.6272 | 0.5425 | 0.3977 |
| `zemke2023` | `marmoset` | `lora` | 18 | 0.6577 | 0.6404 | 0.6006 | 0.4321 |
| `zemke2023` | `mouse` | `lora` | 18 | 0.6891 | 0.6883 | 0.0931 | 0.3512 |
| `zemke2024` | `human` | `lora` | 18 | 0.6914 | 0.7112 | 0.3614 | 0.3526 |
| `hda` | `human` | `lora+locon` | 15 | 0.7677 | 0.7712 | 0.3709 | 0.1926 |
| `liu_hdma` | `human` | `lora+locon` | 15 | 0.7253 | 0.7493 | 0.3357 | 0.2830 |
| `johansen2025` | `human` | `lora+locon` | 15 | 0.5755 | 0.5937 | 0.3257 | 0.4066 |
| `johansen2025` | `macaque` | `lora+locon` | 15 | 0.5919 | 0.6124 | 0.5303 | 0.3624 |
| `johansen2025` | `marmoset` | `lora+locon` | 15 | 0.5481 | 0.5517 | 0.2953 | 0.2230 |
| `zemke2023` | `human` | `lora+locon` | 15 | 0.6806 | 0.6907 | 0.3839 | 0.3045 |
| `zemke2023` | `macaque` | `lora+locon` | 15 | 0.6382 | 0.6372 | 0.5745 | 0.3719 |
| `zemke2023` | `marmoset` | `lora+locon` | 15 | 0.6702 | 0.6520 | 0.5723 | 0.4639 |
| `zemke2023` | `mouse` | `lora+locon` | 15 | 0.6989 | 0.7036 | 0.1160 | 0.3775 |
| `zemke2024` | `human` | `lora+locon` | 15 | 0.6965 | 0.7170 | 0.3834 | 0.3303 |

| Strategy | Native sources | Heads | Mean validation R | Mean test R | ATAC validation R | ATAC test R | RNA validation R | RNA test R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `head_only` | 10 | 20 | 0.4709 | 0.4539 | 0.6171 | 0.6282 | 0.3247 | 0.2797 |
| `lora` | 10 | 20 | 0.5179 | 0.5052 | 0.6519 | 0.6603 | 0.3840 | 0.3502 |
| `lora+locon` | 10 | 20 | 0.5240 | 0.4997 | 0.6593 | 0.6679 | 0.3888 | 0.3316 |
