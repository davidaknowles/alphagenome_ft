# Joint native-source evaluation

Each row evaluates both modality heads from the same union model on one native source. R is signed double-centered Pearson correlation.

| Dataset | Source | Strategy | Epoch | ATAC valid R | ATAC test R | RNA valid R | RNA test R |
|---|---|---|---:|---:|---:|---:|---:|
| `hda` | `human` | `head_only` | 6 | 0.7452 | 0.7502 | 0.3957 | 0.1760 |
| `liu_hdma` | `human` | `head_only` | 6 | 0.7237 | 0.7463 | 0.2604 | 0.2300 |
| `johansen2025` | `human` | `head_only` | 6 | 0.5393 | 0.5606 | 0.2732 | 0.3187 |
| `johansen2025` | `macaque` | `head_only` | 6 | 0.5448 | 0.5729 | 0.3198 | 0.3088 |
| `johansen2025` | `marmoset` | `head_only` | 6 | 0.4843 | 0.4855 | 0.1992 | 0.2113 |
| `zemke2023` | `human` | `head_only` | 6 | 0.6423 | 0.6584 | 0.3424 | 0.2348 |
| `zemke2023` | `macaque` | `head_only` | 6 | 0.5843 | 0.5872 | 0.4234 | 0.2997 |
| `zemke2023` | `marmoset` | `head_only` | 6 | 0.6098 | 0.5903 | 0.4775 | 0.3992 |
| `zemke2023` | `mouse` | `head_only` | 6 | 0.6451 | 0.6521 | 0.1049 | 0.2901 |
| `zemke2024` | `human` | `head_only` | 6 | 0.6627 | 0.6877 | 0.3474 | 0.3055 |
| `hda` | `human` | `lora` | 15 | 0.7669 | 0.7688 | 0.4713 | 0.2624 |
| `liu_hdma` | `human` | `lora` | 15 | 0.7288 | 0.7518 | 0.3303 | 0.2749 |
| `johansen2025` | `human` | `lora` | 15 | 0.5713 | 0.5910 | 0.3085 | 0.3675 |
| `johansen2025` | `macaque` | `lora` | 15 | 0.5815 | 0.6068 | 0.5186 | 0.4024 |
| `johansen2025` | `marmoset` | `lora` | 15 | 0.5397 | 0.5414 | 0.2803 | 0.2367 |
| `zemke2023` | `human` | `lora` | 15 | 0.6750 | 0.6854 | 0.3922 | 0.3030 |
| `zemke2023` | `macaque` | `lora` | 15 | 0.6288 | 0.6284 | 0.6067 | 0.3295 |
| `zemke2023` | `marmoset` | `lora` | 15 | 0.6561 | 0.6451 | 0.5653 | 0.4634 |
| `zemke2023` | `mouse` | `lora` | 15 | 0.6884 | 0.6909 | 0.1224 | 0.3835 |
| `zemke2024` | `human` | `lora` | 15 | 0.6948 | 0.7142 | 0.3631 | 0.3393 |
| `hda` | `human` | `lora+locon` | 14 | 0.7672 | 0.7696 | 0.3504 | 0.2532 |
| `liu_hdma` | `human` | `lora+locon` | 14 | 0.7264 | 0.7518 | 0.3623 | 0.2681 |
| `johansen2025` | `human` | `lora+locon` | 14 | 0.5772 | 0.5947 | 0.3130 | 0.4373 |
| `johansen2025` | `macaque` | `lora+locon` | 14 | 0.5935 | 0.6117 | 0.4936 | 0.3755 |
| `johansen2025` | `marmoset` | `lora+locon` | 14 | 0.5445 | 0.5487 | 0.2253 | 0.2774 |
| `zemke2023` | `human` | `lora+locon` | 14 | 0.6817 | 0.6909 | 0.3837 | 0.3183 |
| `zemke2023` | `macaque` | `lora+locon` | 14 | 0.6387 | 0.6368 | 0.5907 | 0.3816 |
| `zemke2023` | `marmoset` | `lora+locon` | 14 | 0.6701 | 0.6589 | 0.5813 | 0.4479 |
| `zemke2023` | `mouse` | `lora+locon` | 14 | 0.6983 | 0.7005 | 0.1112 | 0.3899 |
| `zemke2024` | `human` | `lora+locon` | 14 | 0.6978 | 0.7162 | 0.4411 | 0.3558 |

| Strategy | Native sources | Heads | Mean validation R | Mean test R | ATAC validation R | ATAC test R | RNA validation R | RNA test R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `head_only` | 10 | 20 | 0.4663 | 0.4533 | 0.6182 | 0.6291 | 0.3144 | 0.2774 |
| `lora` | 10 | 20 | 0.5245 | 0.4993 | 0.6531 | 0.6624 | 0.3959 | 0.3363 |
| `lora+locon` | 10 | 20 | 0.5224 | 0.5092 | 0.6595 | 0.6680 | 0.3853 | 0.3505 |
