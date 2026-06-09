# Training - Deepfake Voice Detector

Model training pipeline for deepfake voice detection using 3 datasets.

## Datasets

1. **ASVspoof 2019 LA** - Academic benchmark with TTS/VC attacks
2. **Multi-TTS** - Modern AI voice generators (OpenAI, VALLE, xTTS, etc.)
3. **FoR (Fake-or-Real)** - Community dataset with multiple splits

## Training

```bash
# From project root
python -m training.train_model
```

## Evaluation

```bash
python -m training.evaluate
```

## Architecture

- ResNet-based 2D CNN on Mel spectrograms
- 4 residual blocks (32→64→128→256 channels)
- AdamW optimizer with cosine annealing LR
- Early stopping with patience=7
