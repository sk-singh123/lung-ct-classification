# Real dataset audit — 21 October 2026

Source folder: `E:/Projects/Lung_CT_Classificiation/Dataset`. The source was read without modifying any files.

| Observation | Measured value |
|---|---:|
| JPEG files / readable images | 1,097 |
| Normal images | 416 |
| Benign images | 120 |
| Malignant images | 561 |
| Unreadable images | 0 |
| Exact duplicate copies beyond first occurrence | 43 |
| Unique decoded images | 1,054 |
| Candidate near-duplicate pairs, dHash distance ≤4 | 4,978 |
| Connected patient/duplicate components (no patients known) | 121 |
| Largest similarity component, before deduplication | 486 images |
| Verified patient identifiers | 0 |

The supplied description states 1,190 images, leaving a 93-image discrepancy. Only one non-image description file was ignored, and no JPEG failed decoding. Thus corruption or unsupported image extensions in this download do not explain the discrepancy. Its origin remains unresolved; obtain the source version/checksum from the curator.

Dimensions: 1,036 at 512×512, 31 at 623×512, 28 at 801×512, one at 506×331, and one at 511×404.

The folder layout contains class-level folders and enumerated JPEG names. The description includes aggregate case counts but no mapping. All 1,097 JPEG metadata headers were scanned: all include ordinary JFIF metadata; only two have EXIF/XMP, and none have JPEG comments. The two EXIF/XMP entries identify Windows Photo Editor, dates, and orientation, not a verified patient identifier. Their XMP document UUID is shared across different class files and must not be used as a patient ID. No patient IDs were inferred from filename numbers, editing timestamps, or anatomy. Counts are saved in `metadata_audit.json`.

Four nonidentical candidate pairs were visually reviewed in `near-duplicate-review.png`. They show broadly similar CT views with visible anatomical differences, consistent with why perceptual similarity is a useful warning but cannot certify exact duplication or patient identity. The large transitive component demonstrates the possibility of over-grouping common CT appearances. The review is a spot check, not adjudication of all 4,978 pairs.

The default algorithm conservatively keeps linked components together. It may therefore miss the requested split proportions. Lowering the similarity threshold merely to improve model results is inappropriate; any change requires a documented, pre-training audit rationale. Even perfect duplicate removal cannot establish independent patients without source metadata.

After the user explicitly authorized an exploratory image-level experiment, a split manifest was created with 763 training, 146 validation, and 145 test unique images. Class counts (normal / benign / malignant) are 308 / 72 / 383 for training, 49 / 15 / 82 for validation, and 48 / 15 / 82 for test. The departure from 70/15/15 follows the indivisibility of similarity components, not model outcomes. The split was fixed before training. No claim of unseen-patient performance is supported.

After exact deduplication, class totals are 405 normal, 102 benign, and 547 malignant. The removed copies comprise 11 normal, 18 benign, and 14 malignant images. Similarity components number 48 in training, 35 in validation, and 38 in test. These are algorithmic components, **not patient counts**. Only 15 benign slices occur in the test set, making class-specific metrics sensitive to a small number of predictions.

Raw findings are available in `artifacts/data/audit.json`, `inventory.csv`, `near_duplicates.csv`, and `manifest.csv`.
