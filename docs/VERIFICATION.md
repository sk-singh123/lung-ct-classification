# Verification record

Date: 21 October 2026. Runtime: Python 3.12.14 on Windows.

## Completed software checks

Final complete suite on the delivered code: **9 passed in 35.47 seconds**. Raw summary: `docs/test-log.txt`.

- Initial suite: **7 passed in 39.69 seconds** with PyTorch 2.7.1+cpu and torchvision 0.22.1+cpu.
- Additional duplicate edge checks: **2 passed in 1.98 seconds**.
- Verified loading/class mapping, consistent prediction preprocessing, exact-duplicate retention and shared splits, patient disjointness, rejection of unknown patient grouping, explicit exploratory labeling, three-model output shapes, checkpoint save/reload, finite original-size Grad-CAM inside an outer inference context, and one-epoch synthetic training of all three architectures.
- Synthetic final-evaluation smoke check verified predictions, metrics, plots, and refusal to overwrite final results. Pretrained downloads are deliberately disabled in software tests.
- Streamlit AppTest exercised all five pages with missing artifacts and no exceptions.
- Additional populated-page checks passed for Dataset explorer, Image prediction controls, Model comparison, and Error analysis using synthetic artifacts. Error analysis generated a Grad-CAM view. This does not test a browser file-upload interaction end to end. Streamlit emitted deprecation notices and a sandbox temporary-directory cleanup warning after the checks; all page assertions passed.
- A local Streamlit process reported successful startup on port 8501. A separate sandboxed HTTP health request timed out; browser connectivity is not established by the startup log alone.

Synthetic textures are software fixtures, not CT data. Their metrics and randomly initialized checkpoints are confined to the scratch test directory and are not project research results.

## Real data

The real audit was completed without modifying the source. See `AUDIT_NOTES.md` and the machine-readable files under `artifacts/data`. The user explicitly authorized exploratory image-level training after the absence of reliable patient IDs was explained.

The real exploratory experiment is complete: CNN and ResNet18 ran five epochs; DenseNet121 stopped after four under the configured patience rule. All three final evaluations were completed only after validation selection was locked. `verify_artifacts.py` passed against the real artifacts: all 1,097 source hashes unchanged, no known group/duplicate overlap, checkpoint hashes match selection, and all saved prediction labels, confusion matrices, and accuracies are consistent. This verifies artifact consistency, not unknown patient independence.

The measured-results report generator and the all-model evaluation/artifact verification paths also passed additional checks on synthetic fixtures. GPU execution is still unverified; actual research timings are CPU measurements.

Populated-page checks were repeated with the real dataset audit, measured results, and trained checkpoints. Dataset explorer, Image prediction controls, Model comparison, and Error analysis all passed without application errors. Error analysis was exercised separately for CNN, ResNet18, and DenseNet121, including real-image Grad-CAM computation. The exported DenseNet121 example was visually inspected and its original/heatmap/overlay labels and scores were legible.

## Reproduction

Run `python -m pytest -q` from the project root after the documented installation. Tests use temporary folders and do not change the actual dataset or real experiment artifacts. GPU training, pretrained weights, and final measured results are recorded separately from software-check status.
