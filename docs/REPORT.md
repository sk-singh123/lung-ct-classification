# Explainable Lung CT Classification: A Comparative Study of CNN, ResNet18, and DenseNet121

## Abstract

This educational project implements a reproducible comparison of a small CNN, ResNet18, and DenseNet121 for three-class lung CT slice classification. It combines a dataset audit, leakage-aware splitting, validation-based model selection, final evaluation, and Grad-CAM visualization in a local Streamlit application. An explicitly authorized exploratory experiment was completed with a five-epoch maximum per model. DenseNet121 was selected on validation macro F1 and achieved test macro F1 of 0.7502 on 145 deduplicated slices. The download contains 1,097 images and lacks a verified patient-to-image mapping, so these results do not establish unseen-patient performance.

## Introduction

CT classification models can learn useful image patterns, but may also learn scanner artifacts, annotations, or similarities between slices from the same patient. An apparently strong image-level score can therefore overstate performance on new patients. This project makes data provenance and split limitations visible alongside model explanations.

## Objectives

Compare three architectures under a shared protocol; inspect the real data before training; prevent known patient/duplicate overlap; report measured accuracy, class balance, resource use, and uncertainty; and provide inspectable predictions and attribution maps. Clinical diagnosis and treatment decisions are outside scope.

## Dataset description

The supplied folder is `E:/Projects/Lung_CT_Classificiation/Dataset`. Initial file enumeration found 416 normal, 120 benign, and 561 malignant JPEGs, totaling 1,097. The benign folder is spelled `Bengin cases` and is explicitly mapped. The source description reports 1,190 images from 110 cases, including 55 normal, 15 benign, and 40 malignant cases. Those published patient counts cannot be verified from these filenames.

There are 93 fewer JPEGs than the published image total. The exact cause is unverified; the software records unreadable/ignored files and observed counts rather than silently reconciling them. Numerical filename suffixes do not establish patients. Case labels also do not imply that each malignant-case slice visibly contains a tumor.

The completed audit found no unreadable images, 43 byte-identical/decoded-identical duplicate copies, and 4,978 candidate near-duplicate pairs at difference-hash distance at most 4. Removing exact copies would leave 1,054 images. Dimensions were 512×512 (1,036 images), 623×512 (31), 801×512 (28), 506×331 (1), and 511×404 (1). The only ignored file was the source description text. Therefore unreadable or ignored image files do not explain the 93-image discrepancy. Near-duplicate pairs require visual review and are not equivalent to duplicate patients. Patient metadata must come from a reliable source before grouped results can be called unseen-patient performance.

## Methodology

The audit hashes bytes and decoded pixels, identifies candidate near-duplicates by difference hash, and groups linked samples with verified patients when available. Exact pixel duplicates are excluded from experiments, with their provenance retained. An approximately stratified 70/15/15 split is constructed at the connected-component level. Impossible splits fail explicitly. For this exploratory run, indivisible components produced 763 training, 146 validation, and 145 test images (72.39%, 13.85%, 13.76%). No patient IDs were invented. The split was fixed before training.

All models use grayscale-to-RGB conversion, 224×224 resizing, ImageNet normalization, conservative training-only geometric augmentation, and training-only class weights. The CNN starts randomly; the two larger networks fine-tune ImageNet weights with a smaller backbone learning rate. Early stopping and checkpoint selection use validation macro F1.

The preferred model is locked using validation results before test evaluation. Reported performance is per deduplicated slice. Where reliable patient IDs exist, uncertainty is estimated by resampling patient components rather than individual slices. Model latency is measured separately from preprocessing with a fixed batch and synchronization protocol.

## Implementation

Python modules separate auditing, loading, models, training, evaluation, and explanations. Streamlit provides dataset inspection, temporary uploads, side-by-side model predictions, measured comparisons, and ground-truth-based error filtering. Grad-CAM computes class-specific attributions with enabled gradients. Missing artifacts produce instructions, not fabricated output.

The intended hardware is a Windows computer with an RTX 4060 and 8 GB VRAM. Inspection detected an RTX 4060 Laptop GPU with 8,188 MiB reported memory and driver 576.40. The completed experiment used PyTorch 2.7.1+cpu, four intra-operation threads, and two inter-operation threads. C: had insufficient space for CUDA, and alternate runtime-folder access was not granted. CUDA support is implemented but GPU execution remains unverified. CPU timings must not be presented as RTX 4060 timings.

## Results

Real-data exploratory training and final evaluation: **COMPLETED**. Verified patient grouping: **UNAVAILABLE**. Preferred model selected before test evaluation: **DenseNet121**, by validation macro F1.

| Model | Best validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|
| CNN | 0.5649 | 0.5448 | 0.3639 | 0.4046 | 0.3762 |
| ResNet18 | 0.5889 | 0.7724 | 0.7639 | 0.7708 | 0.6676 |
| DenseNet121 | 0.6631 | 0.8345 | 0.7634 | 0.7569 | 0.7502 |

| Model | Completed epochs / chosen epoch | Training seconds | Median model inference ms | Parameters | Checkpoint MB |
|---|---|---:|---:|---:|---:|
| CNN | 5 / 4 | 90.07 | 5.86 | 23,779 | 0.099 |
| ResNet18 | 5 / 3 | 406.26 | 31.94 | 11,178,051 | 44.784 |
| DenseNet121 | 4 / 1 | 950.29 | 90.49 | 6,956,931 | 28.383 |

All classification measurements are per deduplicated test slice. DenseNet121 stopped at epoch 4 after three non-improving validation epochs. Inference used the same CPU and thread settings, batch one, FP32, 10 warm-up calls, and 50 timed calls. Preprocessing was measured separately at approximately 4.7–4.9 ms per image. Training wall times include validation/checkpoint overhead and can be affected by concurrent system activity.

DenseNet121's test F1 values were 0.7073 for normal, 0.6061 for benign, and 0.9371 for malignant; supports were 48, 15, and 82 respectively. Its one-vs-rest AUCs were 0.8991, 0.9190, and 0.9727. Patient-based confidence intervals are unavailable because verified IDs are missing; no independent-slice interval was substituted.

The complete per-class metrics, confusion matrices, timings, and AUCs for all models are in [the measured-results appendix](../artifacts/RESULTS.md). Machine-readable predictions/metrics, ROC charts, learning curves, and labeled Grad-CAM examples are saved in `artifacts/evaluation`. All 1,097 original image hashes were rechecked unchanged. Software fixtures were never used as research results. See [verification details](VERIFICATION.md).

## Discussion

DenseNet121 led validation macro F1 and also achieved the highest test macro F1 in this limited run. That observation does not establish general architectural superiority. The five-epoch budget, one split, and unknown patient overlap constrain the comparison. The CNN predicted no benign test slices, illustrating why accuracy alone hides important failures. ResNet18 classified all 15 benign and 82 malignant test slices correctly but mislabeled 33 of 48 normal slices. DenseNet121 improved normal-class recall to 29 of 48 while missing five benign slices. A perfect observed class recall on this small exploratory set is not a guarantee of sensitivity in new patients.

DenseNet121 used fewer parameters than ResNet18 but took longer for CPU inference, showing that parameter count alone does not determine latency. The preferred model was not reselected after inspecting test performance. No hyperparameters or checkpoints were tuned against these test results.

The exported DenseNet121 example is a benign-case slice classified as normal. Its attribution map emphasizes lateral body/image regions rather than a verified lesion. This is a reason to investigate possible shortcut features, not evidence that a tumor was localized. The example was selected as the first misclassified test slice for illustration and is not a representative sampling of all errors.

## Limitations

The missing patient mapping is the primary obstacle to a defensible unseen-patient claim. Exact and perceptual hashes do not recover identities and cannot rule out correlated slices crossing exploratory splits. Near-duplicate grouping may also over-merge different patients. The downloaded/published count discrepancy remains unresolved. JPEG images lose physical intensity information; resizing changes aspect ratio. Labels may reflect case diagnoses rather than visible lesions. A single source dataset does not establish external generalization, calibration, fairness, or clinical utility. Grad-CAM is an influence visualization, not segmentation or proof.

## Future work

Obtain curator-verified metadata, resolve the dataset version/count discrepancy, inspect duplicate candidates, and run a prospectively specified patient-grouped protocol. GPU validation and a larger training budget remain pending. Then assess variability across predeclared seeds, external datasets, acquisition conditions, and calibration. Any further model development after final test inspection needs a new untouched test cohort. Clinically meaningful validation would require a separate, much broader study.

## Conclusion

The project delivers a working research pipeline, application, real exploratory checkpoints, and measured slice-level results. DenseNet121 was the validation-selected model in this run, with test macro F1 of 0.7502. Missing patient identities prevent a claim about unseen-patient generalization, and none of these results support clinical use.

## References

1. Alyasriy and Al-Huseiny. IQ-OTH/NCCD dataset, Mendeley Data v4. https://doi.org/10.17632/bhmdr45bh2.4
2. Kaggle distribution. https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset
3. He et al. Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385
4. Huang et al. Densely Connected Convolutional Networks. https://arxiv.org/abs/1608.06993
5. Selvaraju et al. Grad-CAM. https://arxiv.org/abs/1610.02391
6. PyTorch Windows installation guidance. https://pytorch.org/get-started/previous-versions/
