# Vision-Based Bottle Cap Quality Control

A prototype that inspects bottle caps with a camera and sorts them with an Arduino-driven ramp. It was built as an interdisciplinary graduation project (Computer, Industrial and Electrical-Electronics Engineering).

[Türkçe geliştirme notları](README.tr.md)

> **Not included:** dataset images and trained model weights. You get the data from its source, add your own photographs and train the models yourself. A fresh clone therefore does not run inspection out of the box.
>
> This is a laboratory prototype. The numbers below come from small or exploratory splits and are **not** production accuracy or an official benchmark.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Data](#data)
- [Training](#training)
- [User guide](#user-guide)
- [Results](#results)
- [Metrics](#metrics)
- [Limitations](#limitations)
- [Credits and license notes](#credits-and-license-notes)

## How it works

1. A cap slides down the ramp and stops at a servo gate under the camera.
2. A TCRT5000 infrared sensor makes the Arduino send a trigger to the PC.
3. The PC captures a sharp frame of the cap and runs the selected model.
4. The PC replies with `1` (intact) or `0` (defective). The selector servo moves and the gate opens.
5. The decision, score and frame are recorded locally.

| Part | Files |
|---|---|
| Operator panel (Streamlit) | `operator_panel.py`, `station.py`, `panel_server.py` |
| Station models | `station_model.py`, `ramp_region.py` |
| Training and evaluation | `prototype.py`, `evaluate.py`, `supersimplenet_types.py`, `experiments/` |
| Arduino firmware | `arduino/CapSorter/` |
| 16 December build and user manual | `final_2026-12-16/` |

## Installation

Windows, Python 3.11 or 3.12. Commands are for PowerShell.

```powershell
git clone --recurse-submodules https://github.com/aeroplein/bottle-cap-quality-control.git
```

```powershell
cd bottle-cap-quality-control
```

```powershell
git -C official-SuperSimpleNet apply ../supersimplenet-compat.patch
```

```powershell
python -m venv .venv_gpu
```

```powershell
.\.venv_gpu\Scripts\python.exe -m pip install -r requirements.txt
```

This installs the default PyTorch build. For GPU training, install the CUDA build that matches your system from [pytorch.org](https://pytorch.org/get-started/locally/); the project used PyTorch 2.12.1 (CUDA 13.0) on an RTX 4050 Laptop GPU. The full list of packages has not been verified on a clean machine; install any module reported as missing.

## Data

**Real-IAD** ([project page](https://realiad4ad.github.io/Real-IAD/), [dataset card](https://huggingface.co/datasets/Real-IAD/Real-IAD)). Access requires accepting the conditions on the dataset card. Download it yourself.

- Only the `bottle_cap` category, **camera view C1 (top view)**, was used: 492 intact images and 511 images in the defect folders.
- 247 defect-folder images without a mask were excluded. 264 masked defective images remain: 65 pits, 125 scratches, 73 contaminations and 1 missing part.
- Binary split (seed 42, grouped by physical cap folder): 355 intact for training, 39 intact for threshold selection, 98 intact + 264 defective for testing.
- Defect-type split: 157 training, 53 validation, 53 test images (pit / scratch / contamination).
- This is a project split, not the official Real-IAD split.

**Local images** were photographs of caps on the project ramp: dents, scratches and marker or paint stains added by hand, plus intact caps. They are not published.

Set the dataset folder in `config.json` (`data_root`; environment variables such as `%USERPROFILE%` are expanded).

## Training

```powershell
.\.venv_gpu\Scripts\python.exe inspect_data.py "$env:USERPROFILE\Downloads\bottle_cap\bottle_cap"
```

```powershell
.\.venv_gpu\Scripts\python.exe prototype.py data
```

```powershell
.\.venv_gpu\Scripts\python.exe prototype.py train
```

`config.json` trains 5 epochs by default; the reported detector used 30 (`experiments/epoch_comparison.py`). Point `app_checkpoint` to the weights you trained.

```powershell
.\.venv_gpu\Scripts\python.exe supersimplenet_types.py train --epochs 30 --patience 8
```

| Model | Data | Settings |
|---|---|---|
| SuperSimpleNet anomaly detector, ImageNet `wide_resnet50_2` features | Real-IAD C1 intact | 256×256, batch 2, 30 epochs, seed 42; learning rate 1e-4 (adaptor) and 2e-4 (heads), multiplied by 0.4 from epoch 5; threshold = 99th percentile of intact validation scores (0.10847) |
| Ramp adaptation (continues the detector) | 69 intact ramp photographs | 10 epochs, learning rates × 0.1, epoch chosen on validation; score taken inside an elliptical cap-surface mask, threshold 1.223 |
| SuperSimpleNet defect-type classifier | Real-IAD masked defects | 256×256, batch 2, up to 30 epochs, patience 8; real masks + class-weighted cross-entropy, no synthetic anomalies, flips; best epoch 16 |
| Station ResNet18 | 106 local cap crops | ImageNet features, StandardScaler + LogisticRegression (C=1, balanced, max_iter=2000) |
| Grouped comparison: ResNet18, EfficientNet-B0, MobileNetV3-Small | local, 29 capture groups | AdamW (backbone 1e-4, head 1e-3), weighted BCE, 8 epochs, seeds 42/43/44, chosen by validation AUROC, Youden J threshold |
| Pixel head (defect localization) | 66 local photographs, 221 masks | frozen ResNet18 layers 1–3, 1×1 convolution head, AdamW 3e-3, `pos_weight` 40, 12 epochs, widths 384 and 640 |

The station models depend on local crops and records that are not published. `station_model.py` shows how they are packaged; with your own photographs you need to prepare the same kind of crops and split.

## User guide

The full step-by-step manual for the 16 December build is here: **[Operator User Manual](final_2026-12-16/CapInspection_User_Manual.md)** ([PDF](final_2026-12-16/CapInspection_User_Manual.pdf)). It refers to model files, sample images and an EXE that are not published. The summary below is for the panel in the repository root.

### Hardware

- USB camera, Arduino, TCRT5000 infrared sensor, two servos, sorting ramp.
- Upload `arduino/CapSorter/CapSorter.ino`, then close the Serial Monitor. Sensor on `A0` (active low), gate servo on `D9`, selector servo on `D10`, 115200 baud.
- Check servo angles on an empty ramp before feeding caps. Power the servos separately from the USB port.

### Start the panel

```powershell
.\Operatoru-Baslat.cmd
```

Open the local address shown in the terminal. In the sidebar choose the operating mode, inspection model, COM port and camera index. Use camera preview first and make sure the whole cap rim is visible.

### Models in the panel

| Model | What it does |
|---|---|
| ResNet18 | Classifies the cap crop. |
| Combined OR | Rejects if **either** ResNet18 **or** the adapted surface score exceeds its threshold. |
| SuperSimpleNet | The unadapted Real-IAD detector. It rejected every local ramp image. |

### Workspaces

| Workspace | Use |
|---|---|
| Station | Automatic inspection, or labelled experiment passes |
| Experiment report | Review sessions and download CSV files |
| Data collection | Capture and label new photographs |
| File analysis | Analyse an uploaded image (always uses the unadapted detector) |
| Model evaluation | Show recorded evaluation results |
| Speed measurement | Estimate cap speed from two marks |

In **Automatic** mode each trigger produces a decision. In **Experiment** mode enter the cap ID and true label, prepare the pass, feed the cap and record where it actually went. Records are saved under `outputs/station/`.

If there is a jam, a wrong outlet or an unexpected servo movement: stop feeding, disconnect, clear the ramp and reset the Arduino.

## Results

## Current station model (26 December 2026)

The results below this section up to *Live timing* describe the earlier pilot. The station now decides PASS/FAIL with a ResNet18 classifier on a grayscale, background-filled cap crop, refitted with 148 labelled ramp frames and combined with a contamination check. SuperSimpleNet no longer decides on the station. The defect type is named by a separate local pixel model after a FAIL.

On 25 December it returned 243 live decisions; 208 passes remained after excluding frames where the cap was mainly touched, hidden or blurred. It rejected 92 of 123 defective passes (74.8%) and none of the 85 intact passes. The same caps passed more than once, the labels were checked with the model decision visible, and the physical outlet was not measured.

| Model, run on the same 208 frames | Defective rejected (of 123) | Intact rejected (of 85) |
|---|---:|---:|
| SuperSimpleNet (public data) | 123 | 85 |
| First ResNet18 | 105 | 50 |
| Combined OR | 113 | 64 |
| ResNet18, background filled | 103 | 20 |
| ResNet18, grayscale + contamination check | 96 | 1 |
| Updated model (decided live) | 92 | 0 |

The scripts and labels are in `experiments/`; the trained weights and images are not published.


### Public test set (Real-IAD C1, 362 images)

| Recall | Specificity | Precision | Image AUROC | Pixel AUROC |
|---:|---:|---:|---:|---:|
| 98.1% (259/264) | 96.9% (95/98) | 98.9% | .990 | .971 |

All five misses were contaminations. The defect-type classifier labelled 51 of 53 test images correctly (accuracy 96.23%, macro F1 .963).

![Confusion matrices of the detector and type classifier](figures_v2/figure06_public_confusion.svg)

![Training curves](figures_v2/figure07_training_curves.svg)

### Local ramp pilot (23 intact, 37 defective)

| Decision rule | TN | FP | FN | TP | Recall | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| Public detector, unadapted | 0 | 23 | 0 | 37 | 100% | 0% |
| Adapted detector, cap surface | 23 | 0 | 26 | 11 | 29.7% | 100% |
| OpenCV CIELAB rule | 22 | 1 | 24 | 13 | 35.1% | 95.7% |
| ResNet18, threshold 0.500 | 18 | 5 | 12 | 25 | 67.6% | 78.3% |
| ResNet18, threshold 0.850 | 21 | 2 | 16 | 21 | 56.8% | 91.3% |
| **Combined OR** | 21 | 2 | 13 | 24 | **64.9%** | **91.3%** |

![Pilot confusion matrices](figures_v2/figure08_pilot_confusion.svg)

![ROC and precision-recall curves](figures_v2/figure10_roc_pr.svg)

### Grouped local split (14 defective, 22 intact test images)

| Model | Val. AUROC | Test AUROC | Recall | Specificity | Balanced acc. |
|---|---:|---:|---:|---:|---:|
| Frozen ResNet18 | .944 | .968 | 71.4% | 100% | 85.7% |
| Fine-tuned ResNet18 | .966 | .950 | 78.6% | 93.9% | 86.3% |
| Fine-tuned EfficientNet-B0 | .957 | .978 | 73.8% | 97.0% | 85.4% |
| Fine-tuned MobileNetV3-Small | .913 | .894 | 71.4% | 86.4% | 78.9% |
| **Background strip only (control)** | .796 | .951 | 85.7% | 90.9% | 88.3% |

The control sees **no cap pixels**, yet scores as well as the real models. The background carries label information, so these scores do not prove that the models recognise defects.

![Grouped comparison](figures_v2/figure13b_grouped_bars.svg)

### Defect localization (10 local test images)

| Model | Macro pixel AP | Median GPU latency |
|---|---:|---:|
| ResNet18 pixel head | .573 | 6.72 ms |
| SuperSimpleNet | .521 | 16.87 ms |
| YOLO11n-seg | .462 | 12.38 ms |

The pixel head reached AP .880 on dents and .775 on stains, but only .064 on thin scratches.

### Live timing (617 completed inspections)

| Case | Events | Median | P95 |
|---|---:|---:|---:|
| Model loaded, first frame accepted | 361 | 0.235 s | 0.406 s |
| Frame had to be captured again | 251 | 4.562 s | 44.641 s |
| Included model loading | 5 | 19.485 s | — |

Waiting for a usable frame was 82.1% of the logged time; model inference was 3.1%. These events used the unadapted detector and have no physical ground truth.

![Latency](figures_v2/figure13_latency.svg)

## Metrics

With "positive" meaning defective:

$$\text{Recall}=\frac{TP}{TP+FN}\qquad \text{Specificity}=\frac{TN}{TN+FP}\qquad \text{Precision}=\frac{TP}{TP+FP}$$

$$F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}\qquad \text{Balanced accuracy}=\frac{\text{Recall}+\text{Specificity}}{2}\qquad J=\text{Recall}+\text{Specificity}-1$$

Combined OR rule:

$$\text{Defective}\iff(s_{\text{surface}}\ge 1.223)\lor(p_{\text{ResNet18}}\ge 0.850)$$

AUROC summarises ranking across all thresholds. Pixel average precision (AP) is computed per defect class over pixels and then averaged.

## Limitations

- Local defects were made by hand and the local data set is small.
- Several splits were inspected more than once; treat them as exploratory.
- The station crops the cap differently from the pilot scripts. On the same 60 images ResNet18 found 21 of 37 defects with the station crop and 25 of 37 with the pilot crop (Combined OR: 23 and 24).
- Informally, shadows on the cap caused small marks to be flagged. This was not measured.
- Physical sorting accuracy was not measured.

## Credits and license notes

- [SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) (Rolih et al.), used as a submodule at commit `98ab4d5`; its own license applies.
- Real-IAD: C. Wang et al., *Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection*, CVPR 2024. The dataset card states CC BY-NC-SA 4.0 and research purposes only.
- AI assistants were used for code, analysis and writing support.
- No license file has been added for the project's own code yet.
