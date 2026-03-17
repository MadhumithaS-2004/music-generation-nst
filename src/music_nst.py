"""
Music Generation using Neural Style Transfer
=============================================
Core deep learning model for blending musical styles via spectrogram-based NST.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple, Optional


# ─────────────────────────────────────────────
#  Spectral Feature Extractor (VGG-inspired)
# ─────────────────────────────────────────────

class SpectralBlock(nn.Module):
    """Conv block operating on mel-spectrograms."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn   = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MusicFeatureExtractor(nn.Module):
    """
    Deep CNN that extracts hierarchical timbral and rhythmic features
    from mel-spectrograms — used for both content and style representations.

    Architecture mirrors VGG style but tuned for audio:
      Block 1 (edges / onset transients)
      Block 2 (timbral texture)
      Block 3 (harmonic structure)
      Block 4 (rhythmic patterns)
      Block 5 (high-level musical phrases)
    """

    def __init__(self, in_channels: int = 1):
        super().__init__()

        self.block1 = nn.Sequential(
            SpectralBlock(in_channels, 32),
            SpectralBlock(32, 32),
        )
        self.pool1 = nn.MaxPool2d(2, 2)

        self.block2 = nn.Sequential(
            SpectralBlock(32, 64),
            SpectralBlock(64, 64),
        )
        self.pool2 = nn.MaxPool2d(2, 2)

        self.block3 = nn.Sequential(
            SpectralBlock(64, 128),
            SpectralBlock(128, 128),
            SpectralBlock(128, 128),
        )
        self.pool3 = nn.MaxPool2d(2, 2)

        self.block4 = nn.Sequential(
            SpectralBlock(128, 256),
            SpectralBlock(256, 256),
            SpectralBlock(256, 256),
        )
        self.pool4 = nn.MaxPool2d(2, 2)

        self.block5 = nn.Sequential(
            SpectralBlock(256, 256),
            SpectralBlock(256, 256),
            SpectralBlock(256, 256),
        )

    def forward(self, x: torch.Tensor) -> dict:
        """Return intermediate feature maps for NST loss computation."""
        f1 = self.block1(x);            p1 = self.pool1(f1)
        f2 = self.block2(p1);           p2 = self.pool2(f2)
        f3 = self.block3(p2);           p3 = self.pool3(f3)
        f4 = self.block4(p3);           p4 = self.pool4(f4)
        f5 = self.block5(p4)
        return {
            "block1": f1,   # low-level onset / transient features
            "block2": f2,   # timbral texture
            "block3": f3,   # harmonic content  ← used for content loss
            "block4": f4,   # rhythmic patterns ← used for style loss
            "block5": f5,   # high-level phrasing ← used for style loss
        }


# ─────────────────────────────────────────────
#  Gram Matrix — Style Representation
# ─────────────────────────────────────────────

def gram_matrix(feature_map: torch.Tensor) -> torch.Tensor:
    """
    Compute the Gram matrix of a feature map.
    Captures correlations between filter responses → musical style signature.

    Args:
        feature_map: shape (B, C, H, W)
    Returns:
        gram: shape (B, C, C)
    """
    B, C, H, W = feature_map.shape
    F = feature_map.view(B, C, H * W)
    gram = torch.bmm(F, F.transpose(1, 2))
    return gram / (C * H * W)


# ─────────────────────────────────────────────
#  NST Loss Functions
# ─────────────────────────────────────────────

class ContentLoss(nn.Module):
    """MSE between content features of generated and target content audio."""

    def forward(self, gen_features: torch.Tensor, content_features: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(gen_features, content_features)


class StyleLoss(nn.Module):
    """
    MSE between Gram matrices of generated and style audio.
    Captures timbral texture & rhythmic patterns without copying structure.
    """

    def forward(self, gen_features: torch.Tensor, style_features: torch.Tensor) -> torch.Tensor:
        gen_gram   = gram_matrix(gen_features)
        style_gram = gram_matrix(style_features)
        return F.mse_loss(gen_gram, style_gram)


class TotalVariationLoss(nn.Module):
    """Encourages smooth spectral transitions → fewer audio artifacts."""

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        diff_h = torch.abs(spectrogram[:, :, 1:, :] - spectrogram[:, :, :-1, :])
        diff_w = torch.abs(spectrogram[:, :, :, 1:] - spectrogram[:, :, :, :-1])
        return diff_h.mean() + diff_w.mean()


# ─────────────────────────────────────────────
#  Neural Style Transfer Engine
# ─────────────────────────────────────────────

class MusicNST:
    """
    Neural Style Transfer for music.

    Optimises a generated mel-spectrogram such that:
      • Its deep content features match the *content audio* (melody / structure)
      • Its Gram-matrix style features match the *style audio*  (timbre / texture)

    Usage:
        nst = MusicNST(device='cuda')
        result_spec = nst.transfer(content_spec, style_spec)
    """

    CONTENT_LAYERS = ["block3"]
    STYLE_LAYERS   = ["block1", "block2", "block4", "block5"]

    # Relative weighting of style vs content (higher → more style influence)
    STYLE_WEIGHT   = 1e6
    CONTENT_WEIGHT = 1.0
    TV_WEIGHT      = 1e-4

    def __init__(self, device: str = "cpu", n_iter: int = 300, lr: float = 0.02):
        self.device  = torch.device(device)
        self.n_iter  = n_iter
        self.lr      = lr

        self.extractor    = MusicFeatureExtractor().to(self.device).eval()
        self.content_loss = ContentLoss()
        self.style_loss   = StyleLoss()
        self.tv_loss      = TotalVariationLoss()

        # Freeze extractor weights — we only optimise the spectrogram
        for p in self.extractor.parameters():
            p.requires_grad_(False)

    # ── helpers ─────────────────────────────

    def _to_tensor(self, spec: np.ndarray) -> torch.Tensor:
        """numpy (H, W) → (1, 1, H, W) float tensor on device."""
        t = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return t.to(self.device)

    def _extract_style_targets(self, style_tensor: torch.Tensor) -> dict:
        feats = self.extractor(style_tensor)
        return {layer: feats[layer].detach() for layer in self.STYLE_LAYERS}

    def _extract_content_targets(self, content_tensor: torch.Tensor) -> dict:
        feats = self.extractor(content_tensor)
        return {layer: feats[layer].detach() for layer in self.CONTENT_LAYERS}

    # ── main transfer ────────────────────────

    def transfer(
        self,
        content_spec: np.ndarray,
        style_spec:   np.ndarray,
        init:         str = "content",
        verbose:      bool = True,
        log_every:    int  = 50,
    ) -> Tuple[np.ndarray, list]:
        """
        Run NST optimisation.

        Args:
            content_spec: mel-spectrogram of content audio  (H, W)
            style_spec:   mel-spectrogram of style audio    (H, W)
            init:         'content' | 'style' | 'noise'
            verbose:      print loss log
            log_every:    log interval

        Returns:
            generated_spec: optimised spectrogram (H, W)
            loss_history:   list of (iter, total, content, style, tv) tuples
        """
        content_t = self._to_tensor(content_spec)
        style_t   = self._to_tensor(style_spec)

        style_targets   = self._extract_style_targets(style_t)
        content_targets = self._extract_content_targets(content_t)

        # Initialise generated spectrogram
        if init == "content":
            gen = content_t.clone().requires_grad_(True)
        elif init == "style":
            gen = style_t.clone().requires_grad_(True)
        else:
            gen = torch.randn_like(content_t, requires_grad=True)

        optimizer   = optim.Adam([gen], lr=self.lr)
        loss_history = []

        for i in range(1, self.n_iter + 1):
            optimizer.zero_grad()

            gen_feats = self.extractor(gen)

            # Content loss
            c_loss = sum(
                self.content_loss(gen_feats[l], content_targets[l])
                for l in self.CONTENT_LAYERS
            ) * self.CONTENT_WEIGHT

            # Style loss
            s_loss = sum(
                self.style_loss(gen_feats[l], style_targets[l])
                for l in self.STYLE_LAYERS
            ) * self.STYLE_WEIGHT

            # Total-variation regularisation
            tv = self.tv_loss(gen) * self.TV_WEIGHT

            total = c_loss + s_loss + tv
            total.backward()
            optimizer.step()

            # Clamp to valid spectrogram range
            with torch.no_grad():
                gen.clamp_(content_spec.min(), content_spec.max())

            if verbose and i % log_every == 0:
                print(
                    f"[{i:4d}/{self.n_iter}] "
                    f"total={total.item():.4f}  "
                    f"content={c_loss.item():.4f}  "
                    f"style={s_loss.item():.4f}  "
                    f"tv={tv.item():.6f}"
                )
                loss_history.append((i, total.item(), c_loss.item(), s_loss.item(), tv.item()))

        result = gen.detach().squeeze().cpu().numpy()
        return result, loss_history


# ─────────────────────────────────────────────
#  Multi-Style Blending
# ─────────────────────────────────────────────

class MultiStyleBlender:
    """
    Blend multiple style references with per-style weights.

    Example:
        blender = MultiStyleBlender(nst_engine)
        result  = blender.blend(
            content_spec,
            styles=[jazz_spec, classical_spec],
            weights=[0.6, 0.4],
        )
    """

    def __init__(self, nst: MusicNST):
        self.nst = nst

    def blend(
        self,
        content_spec: np.ndarray,
        styles:       list,
        weights:      Optional[list] = None,
    ) -> Tuple[np.ndarray, list]:
        if weights is None:
            weights = [1.0 / len(styles)] * len(styles)
        assert len(styles) == len(weights), "styles and weights must have equal length"
        assert abs(sum(weights) - 1.0) < 1e-6, "weights must sum to 1"

        # Build a weighted composite style spectrogram
        composite = np.zeros_like(content_spec, dtype=np.float32)
        for spec, w in zip(styles, weights):
            composite += w * np.array(spec, dtype=np.float32)

        return self.nst.transfer(content_spec, composite)
