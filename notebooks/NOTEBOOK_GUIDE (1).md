# Project evaluation notebook

Add this `notebooks` folder to the team repository. Keep the existing README, source scripts, experiment runners, prompts and result CSVs unchanged.

[Open the verified Colab notebook](https://colab.research.google.com/drive/1fYAzcdSkMZXpJigbog4VIrNTgsfEhEj8). Download its executed `.ipynb` to preserve the demo outputs when uploading to GitHub.

## Run modes

- **Complete demonstration:** choose a T4 GPU, set `RUN_LIVE_DEMO = True`, keep `RUN_FULL_EXPERIMENT = False`, then Run all. This regenerates the saved-results analysis and runs three images with A01, B06 and the authors' per-image prompts. This mode passed on T4 with unchanged project scripts.
- **Analysis only:** set both flags to False and Run all. This regenerates four figures and tables without GPU inference. This mode also passed.
- **Full replication:** disabled by default and not needed to reproduce the included project analysis or small demonstration.

The notebook contains Abstract, Proposed Modifications, Experimental Results and Discussion. New demo outputs are separate from the committed historical scores. The small-sample results do not replace full-test results.

## Dependencies

Use the notebook's installation cell. `requirements-inference.txt` records dependency versions; direct installation of the old CRF release may fail on Python 3.10. The notebook downloads that exact PyPI release, verifies its hash and regenerates its Cython wrappers before installing it. SAM is imported from its existing source folder, and original project scripts remain unchanged.

## Submission

Submit the team repository URL and the Colab link with instructor viewing access. Keep the executed outputs. A separate report is not required under the supplied instructor announcement. See VALIDATION_NOTES.md for verified checks and limits.
