# Dataset Exploration & Preprocessing Report

## 1. Split Overview & Leakage Audit
- **Random Seed:** `42`
- **Split Strategy:** Video-level stratified split (`70%` Train / `15%` Validation / `15%` Test)
- **Zero Data Leakage Audit (SHA-256 across splits):** `PASSED`
- **Unreadable / Short Videos Skipped:** `0`

### Dataset Totals
| Scope | Total Videos | Train (70%) | Validation (15%) | Test (15%) |
|---|---:|---:|---:|---:|
| **Initial 5-Class Baseline** | 873 | 609 | 130 | 134 |
| **Full 10-Class Dataset** | 1740 | 1214 | 259 | 267 |

## 2. Videos per Class
| Shot Class | Total | Train | Val | Test | Avg Duration (s) | In 5-Class Baseline |
|---|---:|---:|---:|---:|---:|:---:|
| cover_drive | 175 | 122 | 26 | 27 | 2.20 | Yes |
| defensive_shot | 173 | 121 | 26 | 26 | 3.01 | Yes |
| flick_shot | 175 | 122 | 26 | 27 | 2.10 | No |
| hook_shot | 175 | 122 | 26 | 27 | 2.09 | No |
| late_cut | 175 | 122 | 26 | 27 | 2.21 | No |
| lofted_drive | 175 | 122 | 26 | 27 | 4.18 | No |
| pull_shot | 175 | 122 | 26 | 27 | 2.02 | Yes |
| square_cut | 167 | 117 | 25 | 25 | 2.28 | No |
| straight_drive | 175 | 122 | 26 | 27 | 2.96 | Yes |
| sweep_shot | 175 | 122 | 26 | 27 | 2.38 | Yes |

## 3. Video Properties
- **Duration Range:** `1.0s` to `7.72s` (Average: `2.54s`)
- **Frame Count Range:** `25` to `229` frames (Average: `64.11`)
- **Average FPS:** `25.14`
- **Most Common Resolutions:** `{'1280x720': 1729, '640x480': 10, '720x480': 1}`

## 4. Standardized Preprocessing Specification
- **Frames Extracted per Video:** `16` uniformly spaced frames (`np.linspace`)
- **Target Spatial Resolution:** `224 x 224` RGB (`cv2.INTER_AREA`)
- **Pixel Normalization:** `MobileNetV2 preprocess_input` scaling pixels to `[-1.0, 1.0]`
- **Consistency Guarantee:** Shared function `extract_uniform_frames()` in `preprocessing/extract_frames.py` used for both training and Streamlit inference.