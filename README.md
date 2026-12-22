<div align="center">

<img src="docs/images/banner.svg" alt="BlueFish" width="100%">

# BlueFish

## ***"Who is singing in the deep?"***

**Identify marine species from underwater sound, in MATLAB.**<br>
Benchmark three classifiers with 10-fold cross-validation, or drop in one recording and see which animal it is.

![MATLAB: R2021a or newer](https://img.shields.io/badge/MATLAB-R2021a%20or%20newer-e16737)
![features: 52 per clip](https://img.shields.io/badge/features-52%20per%20clip-1f6feb)
![dataset: 30 species folders](https://img.shields.io/badge/dataset-30%20species%20folders-0a7ea4)
![validation: 10-fold CV](https://img.shields.io/badge/validation-10--fold%20CV-2ea44f)

**[Two modes](#two-modes)** · **[Run it yourself](#run-it-yourself)** · **[Dataset](#dataset)**

<table>
  <tr>
    <td align="center" width="25%"><h3>🎧 Listen</h3><sub>419 WAV clips across 30 species folders, included</sub></td>
    <td align="center" width="25%"><h3>🧬 Describe</h3><sub>MFCC mean, spread, skewness and kurtosis</sub></td>
    <td align="center" width="25%"><h3>🌲 Classify</h3><sub>Random Forest, Gaussian SVM (ECOC) and kNN</sub></td>
    <td align="center" width="25%"><h3>🔬 Two modes</h3><sub>A repeatable experiment, or a single-file demo</sub></td>
  </tr>
</table>

> **What sets it apart:** each clip is summarised by the *shape* of its sound statistics, not only the average,
> and the experiment and the demo share the same feature code.

</div>

---

## Contents

[The problem](#the-problem) · [How it works](#how-it-works) · [Two modes](#two-modes) · [Versions](#versions) · [Run it yourself](#run-it-yourself) · [Dataset](#dataset) · [Repository map](#repository-map) · [What is and is not verified](#what-is-and-is-not-verified) · [Extending BlueFish](#extending-bluefish) · [Citation](#citation) · [Tech stack](#tech-stack) · [Licence](#licence)

## The problem

> [!IMPORTANT]
> Whales, dolphins and seals are far easier to hear than to see. Listening by hand does not scale:
> somebody has to replay hours of recordings and recognise every call.

**BlueFish turns each recording into a compact set of numbers and lets a classifier name the species.**

## How it works

```mermaid
flowchart LR
    A([WAV clip]) --> B[First channel,<br/>peak-normalised]
    B --> C[13 MFCCs<br/>per frame]
    C --> D[Mean · Std ·<br/>Skewness · Kurtosis]
    D --> E{Mode}
    E -->|Experiment| F[10-fold CV<br/>RF vs ECOC-SVM vs kNN]
    F --> G([Accuracy table +<br/>confusion matrix])
    E -->|Demo| H[Random Forest<br/>on all clean data]
    H --> I([Species, spectrogram,<br/>audio playback])
```

Species with fewer than 5 usable clips are removed before training (`minSamples = 5`).

## Two modes

| | 🔬 Experiment | 🎶 Demo |
|---|---|---|
| **Choose** | *Run Experiment (for Paper)* | *Run Demo (Test Single File)* |
| **Trains on** | 9 of 10 folds, ten times | Every clean clip |
| **Models** | Random Forest (100 trees), ECOC with Gaussian SVM, kNN (k = 5) | Random Forest (100 trees) |
| **Gives you** | Mean accuracy and standard deviation per model, Random Forest confusion matrix | Predicted species, spectrogram, playback |
| **Saves** | Nothing; copy the printed table | `bluefish_demo_model_rf.mat` |

## Versions

| | `bluefish.m` (v1.0) | `bluefish2.m` (v2.0, recommended) |
|---|---|---|
| Features | MFCC mean only | MFCC mean, standard deviation, skewness, kurtosis |
| Classifier | ECOC | Random Forest in the demo; three compared in the experiment |
| Cleaning | None | Drops classes under 5 samples |
| Evaluation | None | 10-fold cross-validation |

## Run it yourself

You need MATLAB R2021a or newer with **Audio Toolbox** (for `mfcc`), **Signal Processing Toolbox** and
**Statistics and Machine Learning Toolbox**.

1. Clone the repository and open the folder in MATLAB.
2. Run `bluefish2.m`.
3. Pick a mode, then select the `marine_input` folder (or your own, laid out as `<root>/<species>/*.wav`).
4. In demo mode, choose any `.wav` file to identify.

<details>
<summary><b>Tips and troubleshooting</b></summary>

- Raise `minSamples` for stricter class inclusion, lower it for small datasets.
- Avoid clipped or very noisy recordings. Peak normalisation is automatic; noise removal is not.
- Stereo files use the first channel only.
- No desktop? Replace `uigetdir` / `uigetfile` with fixed paths.

</details>

## Dataset

`marine_input/` holds **419 WAV clips and 20 MP3 clips** in **30 species folders**: dolphins, toothed and
baleen whales, seals and walrus. The scripts read only the WAV files.

> [!NOTE]
> Five folders have fewer than 5 WAV clips (Blue Whale, Fin Whale, North Atlantic Right Whale,
> Short-Beaked Common Dolphin and Weddell Seal), so v2.0 leaves them out. **25 species remain for training.**

## Repository map

| Path | What is in it |
|---|---|
| `bluefish2.m` | v2.0: experiment and demo modes |
| `bluefish.m` | v1.0: the first, simpler version |
| `bluefish.asv` | MATLAB autosave copy |
| `bluefish_demo_model_rf.mat` | Trained Random Forest saved by demo mode |
| `marine_input/` | Audio dataset, one folder per species |

## What is and is not verified

| Piece | Status |
|---|---|
| Experiment and demo code | Included and readable end to end |
| Accuracy figures | **Not stored in this repository.** Run experiment mode to produce them |
| Independent recordings | Not tested; cross-validation uses one dataset, and clips from the same original recording may fall in different folds |

## Extending BlueFish

Swap classifiers by editing the anonymous functions in the experiment section, add a hyperparameter search or new
features, or export the trained model to a MATLAB app or embedded target.

## Citation

If this workflow supports your research, please cite this repository or the corresponding paper.

## Tech stack

MATLAB · MFCC · Random Forest · ECOC with Gaussian SVM · k-nearest neighbours

## Licence

No licence file is included yet, so default copyright applies. Please ask before reusing the code or the audio.
