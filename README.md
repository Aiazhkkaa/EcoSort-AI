# EcoSort AI

EcoSort AI classifies household waste materials in photographs and provides configurable recycling guidance. The research question is how a small CNN trained from scratch compares with a fine-tuned ResNet18 on phone photos collected by the student. This comparison combines changes in architecture and pretraining.

**Status:** the student has approved a dedicated test collection of 300 personal phone photos, 75 per class. Only the public JPEG copies belong in this repository. The originals and full metadata remain private. This reference implementation uses Codex assistance. The course PDF restricts coding agents for assessed submissions. Disclose AI assistance accurately and follow the instructor's policy.

## Run the notebook in Colab

[Open in Google Colab](https://colab.research.google.com/github/Aiazhkkaa/EcoSort-AI/blob/main/notebooks/EcoSort-Study-Colab.ipynb) · [View the notebook on GitHub](notebooks/EcoSort-Study-Colab.ipynb)

Select a GPU under **Runtime → Change runtime type** and run the cells from top to bottom. The notebook shows the Python code for one training step, all eight experiments, validation, and the final test. It writes new tables and a plot to `/content/ecosort-notebook-results`.

| Split | Source | Images |
| --- | --- | ---: |
| [Training](data/train) | RealWaste | 2,473 |
| [Validation](data/val) | RealWaste | 618 |
| [Test](data/test) | Student phone photos | 300 |

[Experiment results, error analysis, and trained weights](docs/experiment_results.md)

<details>
<summary>Reference implementation and command-line instructions</summary>

## Development data

| ID | Class | Train | Validation | Optional training weight |
|---|---|---:|---:|---:|
| 0 | Plastic | 737 | 184 | 0.8389 |
| 1 | Paper (includes cardboard) | 769 | 192 | 0.8040 |
| 2 | Glass | 336 | 84 | 1.8400 |
| 3 | Metal | 631 | 158 | 0.9798 |
| | Total | 2473 | 618 | |

The eight required runs use ordinary cross-entropy. Optional E09 repeats E04 with weighted training loss. Its weight for each class is the training size divided by four times that class's training count. This gives rarer classes more influence on the loss. Validation always uses ordinary cross-entropy and checkpoints use validation macro-F1. E09 is a validation-only extension. After the public freeze and before locking the final plan, it can be run with `python -m src.train E09 --freeze-commit FULL_COMMIT_SHA`.

The official UCI RealWaste archive was verified and decoded. The audit identified one near-duplicate pair of the same apparent object, and the second image was excluded. Class proportions are preserved across splits. RealWaste supplies train and validation only. TrashNet was downloaded and audited as a reserve source. The audit found three exact duplicate pairs with conflicting source labels. See [sources and attribution](docs/dataset_sources.md), [class mapping](configs/classes.json), [RealWaste audit](data/realwaste_audit.json) and [distribution](results/plots/data_distribution.png).

## Local development

Run commands from this directory. The direct dependencies in `requirements.txt` were pinned using the Mac arm64 Python 3.13 environment. Colab uses a Linux GPU runtime. Its environment must be checked at runtime.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

The repository includes the prepared RealWaste splits in [`data/train`](data/train) and [`data/val`](data/val). Verify them with `python -m scripts.prepare_realwaste --verify`. With the code-only archive, run `python -m scripts.prepare_realwaste` to download the official ZIP and reproduce the split. If you already downloaded the ZIP, supply `--archive /path/to/realwaste.zip`. When Python on macOS cannot verify HTTPS certificates, use the Python installer certificate setup or set `SSL_CERT_FILE` to the certificate bundle from `python -m certifi` before retrying.

```bash
python -m scripts.plot_data
python -m scripts.smoke_check
python -m streamlit run app.py
```

The smoke check performs forward passes on development data and does not update parameters. Streamlit previews images before a trained checkpoint is available. It loads `checkpoints/selected.pt` by default, or a local checkpoint path given in the `ECOSORT_CHECKPOINT` environment variable.

## Freeze the personal test set

The 300 test images and their SHA-256 hashes are kept in a separate commit. Review the [test set notes](docs/test_set.md) for label, privacy and sampling limitations. Use a full clone of the public repository and verify the frozen commit before running any experiment.

```bash
python -m scripts.freeze_test_set --verify-commit FULL_COMMIT_SHA
```

## Train and evaluate

Use [Colab training](notebooks/02_training.ipynb) for the GPU workflow. Replace `FULL_COMMIT_SHA` with the exact verified freeze commit in the command below. On Colab, checkpoint files are ephemeral unless copied to persistent storage.

```bash
for run in E01 E02 E03 E04 E05 E06 E07 E08; do
  python -m src.train "$run" --freeze-commit FULL_COMMIT_SHA --device cuda || break
done
```

E01–E03 train the scratch CNN with seeds 42, 123 and 2026. E04–E06 fine-tune ResNet18 with the same seeds. E07 trains the frozen head. E08 repeats E04 with random rotations up to 8 degrees, horizontal flips and mild brightness and contrast changes applied only to training images. Both use seed 42. All runs share the same splits, evaluation transforms, batch size 32 and 12 epochs. Adam uses a learning rate of 0.001 for the CNN and 0.0001 for the ResNet variants. Set these values in `configs/experiments.json` before running the comparison. Use `--device mps` on a supported Mac or `--device cpu` when needed. For the fairest timing and reproducibility, run the final comparisons on the same backend. MPS warns when an operation lacks a deterministic implementation. Checkpoints use validation macro-F1. The log and per-attempt histories retain unsuccessful attempts.

Once the eight runs are complete and configurations are final, lock your selections and evaluate:

```bash
python -m src.evaluate --lock FULL_COMMIT_SHA
python -m src.evaluate --device cuda
python -m scripts.plot_results
python -m scripts.plot_errors
python -m scripts.recompute_metrics results/final/predictions/E04_seed42.csv
```

The evaluation writes per-run predictions, test metrics, grouped comparison statistics and the list of real wrong predictions. Review at least ten examples in `results/final/error_review.csv` and add suspected causes and explanations. Select the app checkpoint on validation results. To enable the demo, copy the chosen `best.pt` to `checkpoints/selected.pt` locally. See the [one-cell demo](notebooks/04_inference_demo.ipynb) and [methods and defense notes](docs/methods.md). The results and trained weights are available above. The one-cell demo accepts a downloaded validation-selected checkpoint. The [checklist](docs/traceability.md) tracks remaining course evidence.

</details>
