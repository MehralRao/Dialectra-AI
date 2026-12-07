# Dialectra AI — Arabic Dialect Identification

**AI speech intelligence · Arabic NLP · Machine learning · Streamlit**

Dialectra is a collaborative university NLP project that identifies Egyptian, Saudi and Levantine Arabic from written text and transcribed speech. It combines statistical text classification with linguistic markers and an ambiguity-handling rule.

## Application preview

![Dialectra landing page](screenshots/01-landing-page.png)

### Arabic dialect classification interface

![Dialectra classification tool](screenshots/02-classification-tool.png)

These original application screenshots were extracted from the team's academic report.

## Features

- Arabic text input, uploaded WAV/MP3 audio and live microphone recording.
- Whisper Base speech-to-text, with audio resampling to 16 kHz using Librosa.
- Arabic text normalization, character and word TF-IDF features, and a balanced LinearSVC classifier.
- Dialect-specific lexical rules and ambiguous/neutral output for conflicting or low-margin predictions.
- Streamlit interface with original logo and Lottie animation.

## Workflow

```mermaid
flowchart LR
 A[Arabic text] --> D[Text normalization]
 B[Uploaded audio] --> C[Whisper transcription]
 R[Live recording] --> C
 C --> D
 D --> E[TF-IDF features]
 E --> F[Linear SVM]
 F --> G[Linguistic rules and ambiguity check]
 D --> G
 G --> H[Dialect prediction]
```

## Recorded notebook evaluation

Results below are from the supplied final training notebook, not a new independent replication or validation of the entire voice application.

| Evaluation set | Samples | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Internal 20% test split | 8,298 | 90.03% | 0.90 |
| YouTube benchmark | 320 | 85.62% | 0.72 |
| QADI test subset | 1,140 | 73.07% | 0.65 |

Performance differs across domains. Saudi recall was 0.30 on the YouTube benchmark and 0.41 on the QADI subset. The results should not be interpreted as general accuracy across all Arabic dialects or speech recordings.

### Confusion matrices

| Internal test split | YouTube benchmark | QADI test subset |
| --- | --- | --- |
| ![Internal test confusion matrix](screenshots/03-internal-confusion-matrix.png) | ![YouTube confusion matrix](screenshots/04-youtube-confusion-matrix.png) | ![QADI confusion matrix](screenshots/05-qadi-confusion-matrix.png) |

[View the original evaluation figures and screenshots](screenshots/README.md). These figures document the original project evaluation, not a new test run.

## Technology stack

Python, scikit-learn, TF-IDF, Linear SVM, Whisper, Librosa, SoundFile, Joblib, Streamlit, Lottie, Pandas, NumPy and Matplotlib.

## Run locally

Use a compatible Python environment (Python 3.13 was recorded in the training notebook). Install FFmpeg and make it available on PATH for audio processing.

```powershell
git clone https://github.com/MehralRao/Dialectra-AI.git
cd Dialectra-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run trainapp.py
```

The first run downloads Whisper Base weights. The app expects the original `svm_modelx.pkl` and `vectorizerx.pkl` files in the working directory; scikit-learn 1.8.0 matches the serialized model metadata. Only load trusted model files. A clean-environment installation and live audio test have not yet been independently verified.

## Training and data

The notebooks cover preprocessing, TF-IDF and model training, exploratory comparisons, and external benchmark evaluation. They refer to MADAR city-level corpora, additional Saudi tweets, YouTube comments and the QCRI Arabic Dialect Identification (QADI) dataset. Original dataset files are not redistributed here; obtain them from the original providers under their respective terms. Training requires the source datasets at the paths used by the notebooks. Exploratory notebook outputs were cleared for publication, and embedded credentials were replaced with environment-variable references. Set the relevant environment variables before running API-dependent collection cells; the local inference app itself does not need those API keys.

## Limitations

- Three modeled dialect categories; not a comprehensive Arabic dialect classifier.
- Text-domain shift and overlapping vocabulary can affect predictions.
- Whisper transcription errors may propagate to classification.
- Rule-based overrides and ambiguity detection are heuristic.
- Saved notebook metrics do not establish end-to-end speech accuracy.

## Project team

**Al-Anood Hussain — Project Lead**

**Project partners:** Mehral Arif Rao & Ujala Sharief

Collaborative academic project in Natural Language Processing.
