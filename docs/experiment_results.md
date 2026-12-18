# EcoSort AI experiment results

All runs used the verified [300-photo test snapshot](https://github.com/Aiazhkkaa/EcoSort-AI/commit/efaff458b32209ced1c95cd7d8e0fdec064e5852).
All eight training runs and the single final test pass ran in Google Colab on a Tesla T4. The test images were read from `data/test` and were separate from the RealWaste training and validation data. These runs retained Colab's PyTorch 2.14.1+cu130 build. See the run metadata for the exact package versions.
Best checkpoints were selected by validation Macro-F1. Mean and standard deviation are computed over the three declared seeds for each main model. Standard deviation is the sample standard deviation.

| Comparison | Mean test Macro-F1 | Sample SD |
|---|---:|---:|
| CNN from scratch | 0.1950 | 0.0081 |
| Fine-tuned ResNet18 | 0.4246 | 0.0774 |

Difference in mean test Macro-F1, fine-tuned ResNet18 minus CNN: +22.97 percentage points.

| Run | Model | Seed | Best validation Macro-F1 | Test accuracy | Test Macro-F1 | Weights |
|---|---|---:|---:|---:|---:|---|
| E01 | CNN from scratch | 42 | 0.6612 | 0.2867 | 0.1859 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E01_seed42.pt) |
| E02 | CNN from scratch | 123 | 0.6478 | 0.2933 | 0.1977 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E02_seed123.pt) |
| E03 | CNN from scratch | 2026 | 0.6518 | 0.2967 | 0.2014 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E03_seed2026.pt) |
| E04 | Fine-tuned ResNet18 | 42 | 0.9281 | 0.4000 | 0.3410 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E04_seed42.pt) |
| E05 | Fine-tuned ResNet18 | 123 | 0.9383 | 0.5167 | 0.4937 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E05_seed123.pt) |
| E06 | Fine-tuned ResNet18 | 2026 | 0.9353 | 0.4767 | 0.4392 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E06_seed2026.pt) |
| E07 | Frozen ResNet18 | 42 | 0.7694 | 0.5400 | 0.4935 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E07_seed42.pt) |
| E08 | Fine-tuned ResNet18 + augmentation | 42 | 0.9339 | 0.4967 | 0.4591 | [Download](https://github.com/Aiazhkkaa/EcoSort-AI/releases/download/experiment-weights-v1/E08_seed42.pt) |

Predictions, complete per-class precision, recall and F1, confusion matrices, validation logs and run timings are available in [results](../results/).

## Class comparison

| Class | CNN mean F1 | Fine-tuned ResNet18 mean F1 |
|---|---:|---:|
| Plastic | 0.0263 | 0.3374 |
| Paper | 0.4109 | 0.5742 |
| Glass | 0.0000 | 0.2768 |
| Metal | 0.3427 | 0.5102 |

## Controlled comparisons

On seed 42, E08 (with augmentation) minus E04 (without augmentation) changed validation Macro-F1 by +0.57 percentage points. The corresponding test difference was +11.81 percentage points.
E07 (frozen) minus E04 (fine-tuned), both with seed 42, changed test Macro-F1 by +15.25 percentage points.

## Error analysis

| Run | Wrong predictions out of 300 | Most frequent true → predicted errors |
|---|---:|---|
| E01 | 214 | Plastic → Paper (64), Metal → Paper (53), Glass → Paper (48) |
| E02 | 212 | Plastic → Paper (52), Metal → Paper (42), Glass → Metal (39) |
| E03 | 211 | Plastic → Paper (60), Glass → Paper (43), Metal → Paper (42) |
| E04 | 180 | Plastic → Paper (50), Glass → Paper (41), Metal → Paper (41) |
| E05 | 145 | Plastic → Paper (30), Metal → Paper (22), Glass → Plastic (21) |
| E06 | 157 | Plastic → Paper (46), Metal → Paper (33), Glass → Metal (25) |
| E07 | 138 | Glass → Metal (36), Plastic → Paper (35), Glass → Plastic (24) |
| E08 | 151 | Plastic → Paper (36), Metal → Paper (29), Glass → Metal (23) |

These are distinct high-confidence errors selected from the saved predictions. The class assignments describe the observed errors. They do not establish their causes.

| Run | Photo | True | Predicted | Confidence |
|---|---|---|---|---:|
| E04 | [plastic_img_6479](../data/test/plastic/plastic_img_6479.jpg) | Plastic | Paper | 100.0% |
| E04 | [metal_img_6563](../data/test/metal/metal_img_6563.jpg) | Metal | Paper | 100.0% |
| E02 | [metal_img_6604](../data/test/metal/metal_img_6604.jpg) | Metal | Paper | 100.0% |
| E02 | [glass_img_6300](../data/test/glass/glass_img_6300.jpg) | Glass | Paper | 100.0% |
| E02 | [metal_img_6601](../data/test/metal/metal_img_6601.jpg) | Metal | Paper | 100.0% |
| E04 | [plastic_img_6495](../data/test/plastic/plastic_img_6495.jpg) | Plastic | Paper | 100.0% |
| E04 | [metal_img_6562](../data/test/metal/metal_img_6562.jpg) | Metal | Paper | 100.0% |
| E04 | [plastic_img_6480](../data/test/plastic/plastic_img_6480.jpg) | Plastic | Paper | 100.0% |
| E04 | [metal_img_6569](../data/test/metal/metal_img_6569.jpg) | Metal | Paper | 100.0% |
| E04 | [metal_img_6579](../data/test/metal/metal_img_6579.jpg) | Metal | Paper | 100.0% |
| E06 | [metal_img_6550](../data/test/metal/metal_img_6550.jpg) | Metal | Paper | 100.0% |
| E01 | [plastic_img_6477](../data/test/plastic/plastic_img_6477.jpg) | Plastic | Paper | 100.0% |

See the [test-set limitations](test_set.md), including potentially repeated objects, mixed materials and pre-freeze privacy masks. The from-scratch and fine-tuned models also differ in architecture, so the primary comparison cannot isolate pretraining.

[All weights and SHA-256 checks](https://github.com/Aiazhkkaa/EcoSort-AI/releases/tag/experiment-weights-v1)
