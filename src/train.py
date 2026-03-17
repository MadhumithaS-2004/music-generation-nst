"""
Pre-training the Spectral Feature Extractor
=============================================
Trains MusicFeatureExtractor on a genre classification task,
then the learned representations are used for NST.
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional

from music_nst import MusicFeatureExtractor
from audio_processor import AudioProcessor, AudioConfig


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

GENRE2IDX = {g: i for i, g in enumerate(GENRES)}


class GTZANDataset(Dataset):
    """
    Expects GTZAN directory layout:
        data/
          blues/  blues.00000.wav ...
          jazz/   jazz.00000.wav ...
          ...
    """

    def __init__(self, root: str, processor: AudioProcessor, augment: bool = False):
        self.processor = processor
        self.augment   = augment
        self.samples   = []

        root = Path(root)
        for genre in GENRES:
            genre_dir = root / genre
            if not genre_dir.exists():
                continue
            for wav in sorted(genre_dir.glob("*.wav")):
                self.samples.append((str(wav), GENRE2IDX[genre]))

        print(f"Dataset: {len(self.samples)} samples across {len(GENRES)} genres")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        audio = self.processor.load_audio(path)

        if self.augment:
            audio = self._augment(audio)

        spec  = self.processor.waveform_to_melspec(audio)       # (H, W)
        spec  = torch.tensor(spec, dtype=torch.float32).unsqueeze(0)  # (1, H, W)
        return spec, label

    @staticmethod
    def _augment(audio: np.ndarray) -> np.ndarray:
        """Time-shift + additive noise."""
        shift = np.random.randint(0, max(1, len(audio) // 10))
        audio = np.roll(audio, shift)
        audio += np.random.randn(len(audio)) * 0.005
        return audio.astype(np.float32)


# ─────────────────────────────────────────────
#  Classifier head
# ─────────────────────────────────────────────

class MusicClassifier(nn.Module):

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = MusicFeatureExtractor(in_channels=1)
        self.pool      = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats  = self.features(x)
        pooled = self.pool(feats["block5"])
        return self.classifier(pooled)


# ─────────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────────

def train(
    data_root:   str,
    save_dir:    str  = "models",
    epochs:      int  = 50,
    batch_size:  int  = 32,
    lr:          float = 1e-3,
    device:      str  = "cuda",
    val_split:   float = 0.15,
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    cfg       = AudioConfig()
    processor = AudioProcessor(cfg)
    dataset   = GTZANDataset(data_root, processor, augment=True)

    # Train / val split
    n_val  = int(len(dataset) * val_split)
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=4)

    model     = MusicClassifier(n_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # ── training ──
        model.train()
        train_loss, train_correct = 0.0, 0
        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(specs)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss    += loss.item() * specs.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()

        # ── validation ──
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for specs, labels in val_loader:
                specs, labels = specs.to(device), labels.to(device)
                logits = model(specs)
                val_loss    += criterion(logits, labels).item() * specs.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()

        scheduler.step()

        t_loss  = train_loss / n_train;  t_acc  = train_correct / n_train
        v_loss  = val_loss   / n_val;    v_acc  = val_correct   / n_val
        elapsed = time.time() - t0

        history["train_loss"].append(t_loss);  history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc);    history["val_acc"].append(v_acc)

        print(f"Epoch {epoch:3d}/{epochs}  "
              f"train_loss={t_loss:.4f} acc={t_acc:.3f}  "
              f"val_loss={v_loss:.4f} acc={v_acc:.3f}  "
              f"({elapsed:.1f}s)")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            ckpt = os.path.join(save_dir, "best_extractor.pt")
            torch.save(model.features.state_dict(), ckpt)
            print(f"  ✓ Saved best feature extractor → {ckpt}")

    # Save full history
    with open(os.path.join(save_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.3f}")
    return history


# ─────────────────────────────────────────────
#  CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pre-train music feature extractor")
    parser.add_argument("--data",   default="data/gtzan",  help="GTZAN dataset root")
    parser.add_argument("--save",   default="models",      help="Directory to save checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--lr",     type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    train(
        data_root  = args.data,
        save_dir   = args.save,
        epochs     = args.epochs,
        batch_size = args.batch,
        lr         = args.lr,
        device     = args.device,
    )
