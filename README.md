# EEG-Based Biometric Authentication (Cross-Session)

**B.Sc. thesis in Computer Science, Sapienza University of Rome. Grade: 110/110 cum laude**
Supervisor: Prof. Danilo Avola · Co-supervisor: Prof. Daniele Pannone

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

Can a person be authenticated from a few seconds of **resting-state EEG**, recorded with a consumer-grade headset, **a week after enrolment**?
This project builds a verification system on the [BED dataset](https://doi.org/10.5281/zenodo.4309471) (21 subjects, 14-channel Emotiv EPOC+, three sessions one week apart). EEGNet is used as an embedding extractor, and the evaluation is strictly cross-session.

📄 [Thesis (PDF, Italian)](./Thesis_Final_Report.pdf) · [Slides (PDF, Italian)](./Thesis_Final_Presentation.pdf)

---

## Key result

| Best configuration | EER | AUC | FAR / FRR at operating threshold |
| --- | ---: | ---: | ---: |
| 2 s windows · 20 s enrolment · 8 s probe | **14.29%** | **0.911** | 12.38% / 14.29% |

For context, the BED baseline (hand-crafted features + classical models) reports **≈25% EER** for the same resting-state, eyes-closed protocol, and a later cross-session study on BED reports **≈28%**. The comparison is not apples-to-apples (different features and pipelines; the thesis discusses this), but it places the result well above the published baselines on this dataset.

![Per-subject score distribution at the EER threshold](Experiments/2sec/Fe20_Ft8/DistribuzioneScore.png)

*Genuine (orange) vs. impostor (blue) cosine scores for each of the 21 subjects on the unseen session 3, with the EER threshold.*

---

## Pipeline

```
BED .mat recordings ─► windowing + preprocessing ─► EEGNet (trained as a 21-class identifier on S1+S2)
                                                         │
                                                         ▼ 64-d embedding (classification head dropped)
                           enrolment: average embeddings from session 1  ─►  user template
                           probe:     embeddings from session 3          ─►  cosine similarity ─► accept / reject
```

1. **Protocol:** resting state, eyes closed (EC), chosen for signal stability and few artefacts.
2. **Preprocessing (HAPPE-inspired):** 50 Hz notch → 8–30 Hz band-pass → common average reference → downsampling 256 → 128 Hz. Z-score statistics are computed on the training set only.
3. **Feature extractor:** EEGNet (temporal conv → depthwise spatial conv → separable conv), with a 64-dimensional embedding layer before the classifier.
4. **Cross-session split:** training on sessions 1 and 2, enrolment templates from session 1, testing on **session 3**, which the network never sees.
5. **Decision:** cosine similarity between template and probe. The operating point is set by EER minimisation; FAR, FRR, HTER, ROC and DET curves are reported.

---

## Experiments

The study varies **window length** and the amount of signal used for **enrolment (Fe)** and **probing (Ft)**. Each folder in `Experiments/` contains scores, ROC and DET curves, threshold sweeps and training curves.

| Window | Enrolment Fe | Best probe Ft | EER | AUC |
| ---: | ---: | ---: | ---: | ---: |
| 1 s | 10 s | 5 s | 23.81% | 0.864 |
| 1.5 s | 15 s | 7.5 s | 17.62% | 0.888 |
| **2 s** | **20 s** | **8 s** | **14.29%** | **0.911** |
| 4 s | 40 s | 20 s | 16.43% | 0.912 |

Main takeaways:
- Shorter windows and shorter probes degrade performance, but **2 s windows are the best trade-off** between accuracy and authentication time.
- For the same total probe time, **many short windows beat few long ones**: 2 s × 4 outperforms 4 s × 2 at 8 s, because aggregating more samples reduces intra-window variance.
- More probe signal is not always better: at 2 s, going from 8 s to 10 s of probe gives no further improvement.

---

## Repository structure

```
src/
  bed_events.py        reading BED .mat files and their event tables (EC / EO / REST segments)
  preproc.py           notch, band-pass, CAR, downsampling, z-score
  eegnet.py            EEGNet with embedding head + classifier
tools/
  build_windows.py     segment + preprocess one session/protocol → .npy windows + index CSV
  split_csv.py         per-subject train/validation split
  train_eegnet.py      train EEGNet on S1+S2, save model and normalisation stats
  verify.py            build S1 templates, score S3 probes, dump scores CSV
  plot_eval.py         EER / AUC / FAR / FRR, ROC and DET curves
  plot_scores_by_subject.py   per-subject score scatter plot
baseline.yaml          preprocessing configuration
Experiments/           results for every window / Fe / Ft configuration
```

---

## How to run

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy pandas scikit-learn matplotlib pyyaml
```

### 2. Data

BED is distributed through Zenodo with **restricted access**: request it at
<https://doi.org/10.5281/zenodo.4309471> and place the `RAW_PARSED/` folder at the path set in `baseline.yaml` (default `../BED_Dataset/RAW_PARSED`).

### 3. Pipeline (example: 2 s windows, Fe = 20 s, Ft = 8 s)

```bash
# windows for the three sessions (eyes-closed protocol)
for s in s1 s2 s3; do
  python tools/build_windows.py --root ../BED_Dataset/RAW_PARSED --out_dir ./windows_ec_$s \
                                --session $s --protocol EC --config baseline.yaml --win_sec 2
done

# train / validation split for the training sessions
python tools/split_csv.py --csv windows_ec_s1/index_s1_EC.csv --out-train s1_train.csv --out-val s1_val.csv
python tools/split_csv.py --csv windows_ec_s2/index_s2_EC.csv --out-train s2_train.csv --out-val s2_val.csv

# train EEGNet
python tools/train_eegnet.py --train1_csv s1_train.csv --train2_csv s2_train.csv \
                             --val1_csv s1_val.csv --val2_csv s2_val.csv \
                             --model_out models/eegnet_ec_s1.pth --norm_out models/norm_stats_ec_s1.npz

# enrol on S1, verify on S3
python tools/verify.py --csv_train windows_ec_s1/index_s1_EC.csv --csv_test windows_ec_s3/index_s3_EC.csv \
                       --model models/eegnet_ec_s1.pth --norm models/norm_stats_ec_s1.npz \
                       --win_sec 2 --enroll_sec 20 --test_sec 8 --dump-test scores_test.csv

# metrics and plots
python tools/plot_eval.py --csv-test scores_test.csv --out ./eval_out
```

---

## Tech stack

Python · PyTorch · NumPy / SciPy (signal processing) · pandas · scikit-learn (ROC/DET metrics) · Matplotlib

## Reference

P. Arnau-González, S. Katsigiannis, M. Arevalillo-Herráez, N. Ramzan, *"BED: A new dataset for EEG-based biometrics"*, IEEE Internet of Things Journal, 8(15), 2021.
