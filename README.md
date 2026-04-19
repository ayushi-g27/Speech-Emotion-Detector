# Speech Emotion Detection for Symbolic Systems

![Python](https://img.shields.io/badge/Python-3.10-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end speech emotion recognition project built with Python, MFCC-based acoustic features, classical machine learning, and an interactive Gradio demo. This project was developed as a Symbolic Systems-style portfolio piece at the intersection of artificial intelligence, cognitive science, and human-centered healthcare technology.

## Abstract

This project asks a Symbolic Systems question: how can emotionally meaningful human behavior be represented computationally without losing sight of interpretation, uncertainty, and real-world context? Using the RAVDESS emotional speech dataset, I built a complete pipeline that converts speech recordings into acoustic features, trains an emotion classifier, evaluates class-specific behavior, and exposes the result through a working interactive demo.

The final system achieved **61.46% accuracy** with an MFCC + Random Forest baseline and surfaced a useful modeling insight: a simpler, interpretable pipeline outperformed the pretrained comparison model I tested in this environment. That result made the project stronger, because it demonstrated not only implementation ability, but also experimental judgment.

## Overview

Human emotion is not only perceived subjectively. It is also reflected in measurable acoustic structure: loudness, rhythm, pitch variation, and spectral energy. This project explores whether those patterns can be captured computationally from speech alone.

Using the RAVDESS emotional speech dataset, I built a pipeline that:

- loads and parses labeled speech recordings
- visualizes waveform and spectrogram structure
- extracts MFCC-based acoustic features
- trains a baseline `RandomForestClassifier`
- evaluates class-level performance
- serves predictions through a Gradio interface

The broader motivation is Symbolic Systems-aligned: understanding how human mental states are represented in behavior, then turning that understanding into computational systems that support real-world decision-making.

## Why this fits Symbolic Systems

This project was intentionally designed as a Symbolic Systems portfolio piece rather than only a machine learning exercise.

- `AI`: it uses supervised learning, feature engineering, evaluation, and interactive model deployment.
- `Cognitive science`: it is grounded in the question of how emotion is encoded and perceived in speech.
- `Human-centered systems`: it frames emotion recognition as a tool for support, interpretation, and monitoring rather than automation for its own sake.

In a Symbolic Systems context, the interesting question is not simply "Can a model classify audio?" but:

- what aspects of human emotional expression become legible to computation
- what gets lost when emotional behavior is reduced to labels
- how to design systems that assist human interpretation rather than replace it

## Research motivation

A practical motivation for the project is mental health support. In a future telehealth or clinical setting, a speech-based model might help:

- flag possible distress in voice interactions
- summarize mood trends across sessions
- support clinicians with a second signal, not a replacement for judgment

This project does **not** claim clinical validity. Instead, it serves as a prototype for reasoning about emotionally meaningful signals in speech and the design tradeoffs involved in building such systems. In other words, it is intentionally both a technical build and a systems-thinking exercise.

## Dataset

This project uses the **RAVDESS** dataset (Ryerson Audio-Visual Database of Emotional Speech and Song), specifically the speech audio subset.

- 24 actors
- 8 emotion classes used in this project:
  - `neutral`
  - `calm`
  - `happy`
  - `sad`
  - `angry`
  - `fearful`
  - `disgust`
  - `surprised`
- professionally acted emotional speech recordings

Because RAVDESS is acted and relatively clean, it is useful for controlled experiments but does not fully reflect spontaneous real-world emotional speech.

## Data source and citation

This project uses the RAVDESS dataset. If you reference or build on this work, the dataset should also be cited separately from the code in this repository.

Citation:

Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English*. PLOS ONE, 13(5), e0196391.

Dataset links:

- [RAVDESS paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0196391)
- [RAVDESS on Zenodo](https://zenodo.org/record/1188976)

## System design and build process

The project was built in a staged research-style workflow rather than jumping directly to a final app.

### 1. Data familiarization

The first step was understanding the dataset before modeling:

- inspect folder structure and filename-based labels
- listen to sample recordings
- visualize raw waveforms and spectrograms

This matters because emotion classification is not just a coding problem. It starts with understanding what the data actually represents and how acoustic differences map onto emotional categories.

### 2. Audio visualization

I built a small visualization tool to inspect a single `.wav` file as:

- a waveform
- a log-frequency spectrogram

This made it possible to connect subjective emotion labels to objective acoustic patterns such as pauses, amplitude changes, and frequency distribution.

Example output:

![Sample audio visualization](outputs/sample_visualization.png)

### 3. Feature engineering

The baseline model uses **MFCCs** (Mel-frequency cepstral coefficients), a standard representation in speech analysis. MFCCs compress the spectral structure of a voice signal into a compact feature representation that is often effective for classical audio machine learning pipelines.

The feature extraction process:

- load raw audio
- convert to mono if needed
- frame the signal into short windows
- compute a mel-scaled filter bank
- apply a discrete cosine transform to derive MFCCs
- average frame-level MFCCs into a fixed-length vector per audio clip

This project currently extracts `40` MFCC values per sample.

### 4. Baseline modeling

After feature extraction, I trained a `RandomForestClassifier` as a baseline model. The goal was not to build the most advanced possible classifier immediately, but to establish a robust interpretable reference point.

This is an important project decision: a clean baseline often teaches more than jumping straight to a large pretrained model. For a Symbolic Systems audience, this matters because it shows methodological reasoning, not just tool usage.

### 5. Evaluation

The model was evaluated with a train/test split and confusion matrix analysis. Instead of only reporting one accuracy number, I examined which emotions were consistently recognized and which ones were confusable.

### 6. Interactive deployment

Finally, I wrapped the working baseline model in a Gradio app so that users can upload or record speech and see the model’s predicted emotion plus class-level probability scores.

## Results and analysis

### Baseline model performance

The MFCC + Random Forest baseline achieved:

- **Accuracy: 61.46%**

This is a solid first result for a classical speech emotion recognition pipeline and shows that meaningful emotional structure is present in the acoustic signal.

### What the confusion matrix showed

The model performed relatively well on:

- `calm`
- `angry`
- `fearful`
- `surprised`

It struggled more with:

- `neutral`
- `happy`
- some overlap between `sad`, `fearful`, and `disgust`

This is consistent with the nature of the task. Some emotions have stronger acoustic signatures, while others overlap in pitch contour, energy, and speaking style.

### Interpretation

The baseline result suggests that even a relatively simple feature-engineered pipeline can recover meaningful emotional patterns from speech. At the same time, the weaker categories show that emotion is not cleanly separable in all cases, which is exactly the kind of limitation that matters in human-centered AI work.

From a Symbolic Systems perspective, that ambiguity is part of the point. Human emotional expression is structured enough to be modeled, but noisy enough that any practical system must be interpreted cautiously.

## Pretrained model comparison

I also tested a pretrained Hugging Face audio emotion model as a comparison point. In practice, the checkpoint used here produced nearly uniform class probabilities and did not behave as a reliable out-of-the-box replacement for the baseline system.

That outcome was still useful:

- it showed that pretrained models are not automatically better in every setup
- it highlighted the importance of checkpoint quality and compatibility
- it reinforced the value of building and understanding a strong baseline first

This became part of the project’s research story rather than a failed branch: not every "more advanced" model is more trustworthy.

## Demo

The repository includes a Gradio demo in `app.py`.

Features:

- upload a speech recording
- record directly from microphone
- receive a predicted emotion label
- view class probability scores

Temporary Gradio share links expire, so for long-term portfolio use the recommended setup is:

- keep this repository on GitHub
- include screenshots in the README
- optionally deploy the demo permanently on Hugging Face Spaces

## Screenshots

### Demo interface and prediction output

![Speech Emotion Detection demo](assets/emotion-detector-demo.png)

## Portfolio value

This project is a strong Symbolic Systems portfolio piece because it demonstrates:

- computational modeling of human behavior
- reasoning about representation and measurement
- experimental comparison rather than blind tool selection
- awareness of deployment, limitation, and ethics
- the ability to turn a research-style workflow into a usable artifact

## Repository structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── data
│   ├── raw
│   └── processed
├── docs
│   └── portfolio_writeup_template.md
├── models
├── notebooks
├── outputs
└── src
    ├── __init__.py
    ├── baseline_inference.py
    ├── config.py
    ├── data_utils.py
    ├── feature_extraction.py
    ├── hf_inference.py
    ├── train_baseline.py
    └── visualize_audio.py
```

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/ayushi-g27/Speech-Emotion-Detector.git
cd "Emotion Detection from Speech"
python3 -m pip install -r requirements.txt
```

## Dataset setup

Download the RAVDESS speech audio dataset and extract it into:

```text
data/raw/RAVDESS/
```

The project expects actor folders containing `.wav` files under that directory.

## Reproducing the project

### 1. Inspect the dataset

```bash
python3 -m src.data_utils
```

### 2. Visualize one audio file

```bash
python3 -m src.visualize_audio --file "data/raw/RAVDESS/Actor_01/03-01-05-01-01-01-01.wav" --save "outputs/sample_visualization.png"
```

### 3. Train the baseline model

```bash
python3 -m src.train_baseline
```

Artifacts produced:

- `data/processed/mfcc_features.csv`
- `models/random_forest_emotion.joblib`
- `outputs/baseline_metrics.json`

### 4. Run pretrained-model comparison

```bash
python3 -m src.hf_inference --file "data/raw/RAVDESS/Actor_01/03-01-05-01-01-01-01.wav"
```

### 5. Launch the demo

```bash
python3 app.py
```

## Key technical decisions

### Why MFCCs?

MFCCs are a strong classical representation for speech because they compress perceptually meaningful spectral structure into a fixed-size vector. They are especially useful when working with smaller datasets where large end-to-end deep models may be harder to justify.

### Why a Random Forest?

Random forests are robust, easy to train, and strong enough to produce a meaningful baseline without requiring extensive hyperparameter tuning or GPU infrastructure.

### Why keep the baseline central?

For a Symbolic Systems portfolio, showing reasoning matters. The baseline demonstrates:

- understanding of the signal
- understanding of feature engineering
- understanding of evaluation
- ability to reason about model failure modes

That makes the project stronger than a black-box demo alone.

## Limitations

- RAVDESS is acted speech, not natural therapy or telehealth speech.
- Emotion categories are simplified and discrete.
- Acoustic emotion signals vary by speaker, context, accent, and recording quality.
- The system should not be interpreted as a clinical diagnostic tool.
- Real deployment would require privacy review, fairness analysis, calibration, and human oversight.

## Future work

- evaluate on more naturalistic emotional speech datasets
- improve temporal modeling instead of averaging MFCCs across the clip
- compare additional pretrained speech encoders
- add speaker-level longitudinal mood tracking
- deploy the Gradio demo to Hugging Face Spaces for a permanent public link
- study fairness across demographics and recording conditions

## GitHub-ready notes

Before pushing, a good final repository checklist is:

- add 1-2 screenshots of the Gradio app to the README
- add your GitHub repository URL in the clone command above
- optionally add a Hugging Face Spaces demo link once deployed
- keep the large raw dataset out of version control

Suggested commit sequence:

```bash
git add .
git commit -m "build speech emotion detection pipeline and Gradio demo"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Project summary

This project treats speech emotion recognition as a Symbolic Systems problem: how to represent emotionally meaningful human behavior in a computational system without losing sight of interpretation, limitation, and context. The result is a complete end-to-end prototype that combines data understanding, signal processing, classical machine learning, interactive deployment, and human-centered framing.
