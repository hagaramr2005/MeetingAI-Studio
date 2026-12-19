<div align="center">

# 🎙️ MeetingAI Studio

**Speaker-aware meeting transcription · Automatic speech recognition · Audio intelligence**

Alexandria National University · Speech Recognition Final Project

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ASR%20%26%20Diarization-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-Small.en%20%2B%20LoRA-147D77?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Studio-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![AMI](https://img.shields.io/badge/AMI-60%20Meetings-45627B?style=flat-square)

[Demo Video](#demo-video) · [Quick Start](#quick-start) · [Architecture](#system-architecture) · [Results](#experimental-results) · [Examples](#audio-examples) · [Team](#team-members)

</div>

---

## Overview

MeetingAI Studio converts meeting audio into searchable, speaker-labelled transcripts. The system combines voice activity detection (VAD), Whisper automatic speech recognition (ASR), ECAPA-TDNN speaker embeddings, K-means diarization and timestamp alignment in one interactive application.

The repository includes the full inference source, a trained LoRA adapter, a reproducible Kaggle notebook, AMI benchmark evidence, and complete audio examples with generated transcripts.

<div align="center">

| **28.30% WER** | **17.59% Relative WER Reduction** | **83.01% Speaker Agreement** |
| :---: | :---: | :---: |
| Fine-tuned model evaluated on 8 held-out meetings | Compared with Whisper-small.en baseline | Label-matched diarization |

</div>

## Demo Video

[**Download the full MeetingAI Studio demonstration (MP4)**](https://github.com/hagaramr2005/MeetingAI-Studio/releases/download/v1.0.0/MeetingAI_Studio_Demo.mp4)

The original screen recording is available in the [final submission release](https://github.com/hagaramr2005/MeetingAI-Studio/releases/tag/v1.0.0). The self-contained [Kaggle notebook](training/meeting-ai.ipynb) contains the reproducible training workflow.

## Features

- Transcribe WAV and MP3 with baseline and fine-tuned English Whisper models.
- Detect spoken language per chunk with multilingual Whisper, or translate speech into English.
- Identify speaker turns using ECAPA-TDNN embeddings and configurable K-means clustering.
- Inspect waveform, energy, VAD, STFT, Mel spectrograms and MFCCs.
- Search and filter timestamped transcripts, play recording segments, and export TXT or JSON.
- Explore dataset statistics, model evaluation, training state and local hardware.

## System Architecture

The inference pipeline shares the resampled signal and speech regions between ASR and speaker diarization. Their outputs are aligned by time before display and export.

```mermaid
flowchart TD
    A["Input recording<br/>WAV or MP3"] --> B["Audio decoding + 16 kHz mono resampling"]
    B --> C["Energy-based VAD<br/>Speech regions and chunks"]
    B --> F["Acoustic analysis<br/>Waveform · STFT · Mel · MFCC"]
    C --> D{"ASR mode"}
    D --> D1["Whisper-small.en<br/>Baseline"]
    D --> D2["Whisper-small.en<br/>Fine-tuned LoRA"]
    D --> D3["Whisper-base<br/>Multilingual / translation"]
    D1 --> E["Timestamped text"]
    D2 --> E
    D3 --> E
    C --> G["Frozen ECAPA-TDNN<br/>Speaker embeddings"]
    G --> H["L2 normalization + K-means"]
    H --> I["Speaker turns"]
    E --> J["Time-based transcript alignment"]
    I --> J
    F --> K["Streamlit workspace"]
    J --> K
    K --> L["Search · Playback · TXT / JSON"]
```

| Component | Implementation |
| --- | --- |
| Audio preprocessing | SoundFile, FFmpeg fallback, SciPy resampling, 16 kHz mono |
| Speech boundaries | Energy-based VAD with configurable sensitivity |
| English ASR | `openai/whisper-small.en` |
| Adaptation | PEFT LoRA on decoder query and value projections |
| Multilingual ASR | `openai/whisper-base`, per-chunk language detection |
| Speaker diarization | SpeechBrain ECAPA-TDNN, normalized embeddings and K-means |
| Alignment | Temporal overlap with the dominant predicted speaker |
| Frontend | Streamlit, pandas, Matplotlib |

## Quick Start

**Python 3.11 or 3.12** is required.

### 1. Clone and create an environment

```bash
git clone https://github.com/hagaramr2005/MeetingAI-Studio.git
cd MeetingAI-Studio
python -m venv .venv
```

Activate the environment in Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `source .venv/bin/activate`.

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

<details>
<summary><strong>Optional NVIDIA GPU setup (Windows, CUDA 12.6)</strong></summary>

For a compatible NVIDIA GPU and driver, install the CUDA-enabled PyTorch build before the remaining dependencies.

```powershell
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Select **cuda** in the application. CPU execution is also supported. FFmpeg is useful for audio decoding when the primary reader cannot decode a file.

</details>

### 3. Launch the studio

```bash
python app.py
```

Open [http://localhost:8501](http://localhost:8501) if the interface does not launch automatically. The included LoRA adapter is available locally. First use may download the pretrained Whisper and ECAPA model weights.

### 4. Analyze a recording

1. Open **Meeting Studio** and upload a WAV or MP3 file from [examples/](examples/).
2. Choose a recognition mode and the expected number of speakers (2–4).
3. Select CPU or CUDA and click **Analyze meeting**.
4. Inspect the transcript, play an associated time region, filter by speaker or text, and download TXT or JSON.

## Dataset & Training

The AMI experiment used a fixed meeting-level split to keep recordings distinct across training, validation and test sets.

```mermaid
flowchart TD
    A["AMI Meeting Corpus<br/>60 mixed-headset recordings"] --> B["XML annotations<br/>Speech segments and lexical words"]
    B --> C["Validate audio and build manifests"]
    C --> TR["Training<br/>44 meetings · 12,092 clips"]
    C --> VA["Validation<br/>8 meetings · 1,988 clips"]
    C --> TE["Held-out test<br/>8 meetings · 3,691 reference clips"]
    TR --> FT["Whisper-small.en<br/>LoRA fine-tuning"]
    FT --> CK["Checkpoint candidates<br/>Steps 378 and 756"]
    VA --> SEL["Full-meeting validation WER"]
    CK --> SEL
    SEL --> BEST["Selected adapter<br/>Step 378"]
    BEST --> EV["Held-out test evaluation"]
    TE --> EV
```

| Split | Meetings | Accepted clips | Manifest audio hours |
| --- | ---: | ---: | ---: |
| Training | 44 | 12,092 | 13.17 |
| Validation | 8 | 1,988 | 2.48 |
| Held-out test | 8 | 3,691 | 4.15 |
| **Total** | **60** | **17,771** | **19.79** |

[Split IDs](dataset_splits/manifests/split_ids.json) · [Dataset statistics](dataset_splits/manifests/dataset_statistics.json) · [Acquisition provenance](dataset_splits/acquisition_sources.json)

### Training configuration

| Parameter | Recorded setting |
| --- | --- |
| GPU | NVIDIA Tesla T4 |
| Base checkpoint | Whisper-small.en |
| Method | LoRA, decoder query/value projections |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Trainable parameters | 589,824 of 242,323,968 |
| Effective batch size | 16 (micro-batch 2 × gradient accumulation 8) |
| Optimizer | AdamW |
| Learning rate | 2 × 10⁻⁵ |
| Epochs / optimizer steps | 1 / 756 |
| Precision | FP16 |
| Seed | 42 |
| Selection criterion | WER on eight complete validation meetings |
| Selected checkpoint | Step 378, validation WER 29.30% |

Validation WER was 29.50% for the baseline, 29.30% at step 378 and 30.42% at step 756. The selected adapter is packaged in [checkpoints/colab_efficient/final_adapter/](checkpoints/colab_efficient/final_adapter/).

### Reproduce training in Kaggle

Open the [self-contained training notebook](training/meeting-ai.ipynb) in Kaggle, enable Internet, select a GPU, and run all cells. The notebook orchestrates dataset acquisition, preparation, smoke training with resume verification, full fine-tuning, validation and test evaluation.

The [training configuration](training_config.json), [training status](checkpoints/colab_efficient/training_status.json), and [validation predictions](checkpoints/colab_efficient/validation_predictions.json) document the completed experiment. Some AMI recordings were acquired through the documented fallback mirror when the official server was unavailable. Their official byte-for-byte equivalence was unverified.

## Experimental Results

The completed AMI held-out benchmark contains eight meetings, 45,470 reference words and approximately 4.61 hours of recording, evaluated on a Tesla T4.

![Held-out word error rate by meeting, comparing Whisper-small.en with the fine-tuned adapter](docs/assets/wer-results.png)

### Automatic speech recognition

| Metric | Whisper-small.en baseline | Fine-tuned LoRA |
| --- | ---: | ---: |
| **Word error rate (WER)** | 34.35% | **28.30%** |
| Substitutions | 3,703 | 4,170 |
| Insertions | 1,075 | 2,324 |
| Deletions | 10,839 | 6,376 |
| Processing time | 462.25 s | 515.85 s |
| Real-time factor (RTF) | 0.0278 | 0.0311 |

**Absolute WER reduction:** 6.04 percentage points. **Relative WER reduction:** 17.59%.

WER is the sum of substitutions, insertions and deletions divided by reference word count. RTF is processing seconds divided by recording seconds. Lower values are preferable for both measures.

### Speaker diarization

| Metric | Result |
| --- | ---: |
| Label-matched speaker agreement | **83.01%** |
| Diarization error rate (DER) | **25.07%** |
| Protocol | Four known speakers, zero collar, reference overlap excluded |

### Evaluation artifacts

| File | Contents |
| --- | --- |
| [`wer_results.csv`](evaluation/wer_results.csv) | Per-meeting and aggregate recognition errors |
| [`speaker_results.json`](evaluation/speaker_results.json) | Speaker agreement, DER, durations and confusion matrices |
| [`processing_time.csv`](evaluation/processing_time.csv) | Processing seconds, duration, RTF and initialization time |
| [`evaluation.json`](training/results/metrics/evaluation.json) | Full benchmark with hardware details |
| [Predictions](training/results/predictions/) | Saved baseline, fine-tuned and speaker predictions |

## Audio Examples

The supplied recordings are accompanied by their speaker-labelled TXT and structured JSON transcripts.

| Example | Duration | Recognition mode | Outputs |
| --- | ---: | --- | --- |
| [English demo WAV](examples/demo_audio.wav) | 1:00 | Fine-tuned | [TXT](examples/transcript.txt) · [JSON](examples/transcript.json) |
| [Do you speak English?](examples/do_you_speak_english/) | 5:14 | Multilingual (auto) | [TXT](examples/do_you_speak_english/transcript.txt) · [JSON](examples/do_you_speak_english/transcript.json) |
| [English conversation](examples/english_conversation/) | 4:34 | Fine-tuned | [TXT](examples/english_conversation/transcript.txt) · [JSON](examples/english_conversation/transcript.json) |
| [WhatsApp recording](examples/whatsapp_recording/) | 2:08 | Multilingual (auto) | [TXT](examples/whatsapp_recording/transcript.txt) · [JSON](examples/whatsapp_recording/transcript.json) |

These examples use two expected speaker clusters. Select the corresponding mode and upload the recording to reproduce the example. The transcripts preserve generated model output, including recognition and language-detection errors.

## Repository Structure

```text
MeetingAI-Studio/
├── app.py                     # Streamlit entry point
├── src/
│   └── meetingai/
│       ├── audio/             # Audio processing, VAD, features
│       ├── asr/               # Whisper, LoRA and multilingual ASR
│       ├── diarization/       # ECAPA embeddings and clustering
│       ├── alignment/         # Speaker and transcript alignment
│       ├── dataset/           # AMI acquisition and preparation
│       ├── evaluation/        # WER, speaker metrics, benchmark
│       ├── pipeline/          # End-to-end inference and export
│       └── ui/                # Application helpers and charts
├── training/
│   ├── meeting-ai.ipynb        # Self-contained Kaggle notebook
│   ├── configs/               # Training profiles
│   └── results/               # Benchmark evidence and predictions
├── checkpoints/              # Selected adapter and training records
├── dataset_splits/            # Manifests and acquisition evidence
├── evaluation/
│   ├── wer_results.csv
│   ├── speaker_results.json
│   └── processing_time.csv
├── examples/                 # WAV files and transcript exports
├── docs/assets/              # Evaluation visualization
├── training_config.json
├── team_members.pdf
├── requirements.txt
└── README.md
```

## Scope & Limitations

- English benchmark inference uses reference-free VAD, greedy decoding and chunks of up to 15 seconds. Timestamps approximate chunk boundaries.
- Speaker counts are supplied by the user. Diarization assigns a dominant speaker, and overlapping voices are not separated.
- Multilingual recognition detects language per chunk and can misidentify short or noisy speech. This mode is outside the English AMI benchmark.
- The pretrained model weights and raw AMI recordings are obtained separately. The included adapter, manifests and evaluation artifacts record the completed training run.

## Team Members

**Alexandria National University — Speech Recognition Final Project**

| Name | Student ID |
| --- | --- |
| Hagar Amr Ali | 2305197 |
| Aya Aziz | 2305282 |
| Mohanad Tarek Farouk Ragab | 2305519 |
| Youssef Hesham | 2305205 |
| Mohamed Nouh Ali | 2305247 |
| Jana Kareem | 2305283 |

[Team members PDF](team_members.pdf) · [Contact: hgereino@gmail.com](mailto:hgereino@gmail.com)

## References & Attribution

- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) — audio and manual annotations.
- [OpenAI Whisper](https://github.com/openai/whisper) — automatic speech recognition.
- [Whisper-small.en](https://huggingface.co/openai/whisper-small.en) and [Whisper-base](https://huggingface.co/openai/whisper-base) — pretrained checkpoints.
- [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) — speaker embeddings.
- [PEFT](https://github.com/huggingface/peft) — parameter-efficient fine-tuning.

See [third-party licenses and attribution](training/LICENSES.md) for the original sources and terms.

---

<div align="center">

**MeetingAI Studio** · Speech Recognition · Alexandria National University

</div>
