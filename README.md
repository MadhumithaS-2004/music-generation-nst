# 🎵 Music Generation using Neural Style Transfer

> Blend and transform musical styles using deep learning — transfer the timbre and texture of one genre onto the melodic structure of another.

---

## Overview

This project applies **Neural Style Transfer (NST)** — originally developed for images — to the domain of audio. By operating on **mel-spectrograms** rather than pixels, the system learns to separate and recombine:

| Component | What it captures | Source |
|-----------|-----------------|--------|
| **Content** | Melodic structure, harmonic progression | Content audio |
| **Style** | Timbre, texture, rhythmic feel | Style audio(s) |

The optimisation loop adjusts a generated spectrogram until its deep-feature content matches the content audio, while its Gram-matrix style statistics match the style audio. The result is then inverted back to a waveform via **Griffin-Lim phase reconstruction**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    MusicFeatureExtractor (CNN)                   │
│                                                                  │
│  Input Mel-Spec                                                  │
│       │                                                          │
│  ┌────▼────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐   │
│  │ Block 1 │→ │ Block 2│→ │ Block 3│→ │ Block 4│→ │ Block 5│   │
│  │(onsets) │  │(timbre)│  │(harmny)│  │(rhythm)│  │(phrase)│   │
│  └────┬────┘  └───┬────┘  └───┬────┘  └───┬────┘  └───┬────┘   │
│       │           │           │            │            │        │
│    Style       Style       Content      Style        Style      │
│     Loss        Loss         Loss        Loss          Loss      │
└─────────────────────────────────────────────────────────────────┘
```

### Loss Function

```
L_total = α · L_content + β · L_style + γ · L_tv

L_content = MSE(content_features, generated_features)        [block3]
L_style   = Σ MSE(gram(style_feat), gram(generated_feat))   [blocks 1,2,4,5]
L_tv      = |∇x spec| + |∇y spec|   (smoothness regulariser)
```

---

## Project Structure

```
music-nst/
├── src/
│   ├── music_nst.py          # Core NST model, Gram matrix, loss functions
│   ├── audio_processor.py    # Mel-spectrogram pipeline & Griffin-Lim inversion
│   ├── train.py              # Feature extractor pre-training on GTZAN
│   ├── generate.py           # CLI inference script
│   └── visualise.py          # Spectrogram & loss curve plotting
├── notebooks/
│   └── Music_NST_Demo.ipynb  # End-to-end walkthrough
├── models/                   # Saved checkpoints
├── audio_samples/            # Demo WAV files
├── static/                   # Generated visualisations
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Basic style transfer
```bash
python src/generate.py \
  --content audio_samples/beethoven.wav \
  --style   audio_samples/miles_davis.wav \
  --output  output/result.wav
```

### 3. Multi-style blending
```bash
python src/generate.py \
  --content audio_samples/piano.wav \
  --style   audio_samples/jazz.wav audio_samples/electronic.wav \
  --weights 0.6 0.4 \
  --output  output/blend.wav
```

### 4. Interactive demo
```bash
jupyter notebook notebooks/Music_NST_Demo.ipynb
```

---

## Key Parameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `--style_weight` | `1e6` | Higher → more style influence |
| `--content_weight` | `1.0` | Higher → preserve more content structure |
| `--n_iter` | `300` | More iterations → better convergence |
| `--init` | `content` | Start from content/style/noise spectrogram |
| `--lr` | `0.02` | Adam learning rate |

---

## Pre-training the Feature Extractor

For best results, pre-train the CNN on the **GTZAN genre dataset** (10 genres, 1000 tracks):

```bash
# Download GTZAN dataset first
python src/train.py \
  --data  data/gtzan \
  --save  models/ \
  --epochs 50 \
  --device cuda
```

Then use the checkpoint:
```bash
python src/generate.py \
  --content a.wav --style b.wav \
  --checkpoint models/best_extractor.pt
```

---

## How it Works

1. **Spectrogram extraction** — raw audio → mel-spectrogram (128 mel bins × T frames)
2. **Feature extraction** — CNN processes spectrograms at 5 hierarchical scales
3. **Style representation** — Gram matrices capture inter-filter correlations (timbre, texture)
4. **Content representation** — mid-level feature maps preserve melodic structure
5. **Optimisation** — Adam minimises the combined content + style + TV loss
6. **Audio synthesis** — Griffin-Lim iteratively reconstructs phase from the magnitude spectrogram

---

## Results

| Transfer | Content | Style | Description |
|----------|---------|-------|-------------|
| Classical → Jazz | Piano melody | Jazz voicings | Preserves harmonic progression, adds swing texture |
| Rock → Classical | Guitar riff | Orchestral timbre | Riff structure with orchestral colouring |
| Pop → Electronic | Pop melody | Synthesizer texture | Clean melody with EDM timbres |

---

## References

- Gatys et al. (2016) — *A Neural Algorithm of Artistic Style*
- Ulyanov & Lebedev (2016) — *Texture Networks*
- Griffin & Lim (1984) — *Signal estimation from modified short-time Fourier transform*
- Wyse (2017) — *Audio Spectrogram Representations for Processing with CNNs*
- GTZAN Genre Dataset — Tzanetakis & Cook (2002)
