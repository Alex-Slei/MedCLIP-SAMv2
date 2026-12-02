# Verification status

Verified on 2 December 2026 using Colab T4 GPU and source commit `bdad572bcab6be9ed7628fc84ab7cabadf135dca`.

[Executed Colab notebook](https://colab.research.google.com/drive/1fYAzcdSkMZXpJigbog4VIrNTgsfEhEj8)

## Checks completed

- Saved-score analysis: all 12 code cells completed in analysis-only mode, producing four figures.
- Original-script demo: three fixed test images (`000001.png`, `000002.png`, `000003.png`) with A01, B06 and the authors' per-image prompts; all nine evaluations completed.
- All four pipeline stages completed for every prompt setting. Masks and references had matching filenames, and original directory ordering matched before SAM ran.
- Demo results contain nine unique image–prompt pairs with finite metrics between 0 and 1.
- Model checkpoint hashes and data coverage checks passed.
- Final `git diff HEAD --name-only` was empty: no tracked repository files were changed. The four source-file hashes recorded by Colab match the original checkout.
- The full 81-prompt experiment was not rerun. Existing prompts and historical score files were preserved.

## Small demonstration results

These means use only three images and do not replace the 113-image results.

| Prompt setting | Dice (%) | NSD (%) | IoU (%) |
|---|---:|---:|---:|
| A01 | 60.79 | 64.20 | 56.07 |
| B06 | 62.90 | 70.42 | 57.04 |
| Authors' per-image prompts | 90.41 | 96.12 | 82.71 |

The executed outputs, masks, manifests and overlays were produced under `outputs/colab_runs/20261202T051316895586Z` in Colab. Download the executed notebook from Colab to retain its live-demo outputs in the GitHub copy.

## Environment setup

The notebook compiles the original PyPI `pydensecrf==1.0rc3` source distribution after regenerating its Cython wrappers with Cython 0.29.37. The archive SHA-256 is `08be1603af2bede05c7697b6018e8e3059de7cc181e4e784b334889dcc749aa5`. Dependency build files are outside the project checkout. SAM is loaded directly from its original source folder via PYTHONPATH, so installation does not regenerate tracked egg-info files. No MedCLIP-SAMv2 scripts are patched.

## Interpretation

We checked original image/coarse-mask ordering and confirmed matching pairs. Our follow-up analysis found tumors smaller than 1% or larger than 15% of image area in 48% of validation images versus 16% of test images. Qualitative inspection found cases where other dark regions were segmented. This likely contributes to the score gap; its contribution has not been quantified by size-group performance.

The separate image/reference dimension mismatch for test image `000062.png` remains a documented limitation. The three-image demo does not independently validate every historical prediction or establish patient independence.
