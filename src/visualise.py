"""
Visualisation Utilities
=======================
Plot spectrograms, loss curves, and style similarity matrices.
"""

import numpy as np
from typing import Optional, List, Tuple


try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import LinearSegmentedColormap
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _check_mpl():
    if not HAS_MPL:
        raise ImportError("matplotlib required: pip install matplotlib")


# ─────────────────────────────────────────────
#  Custom colourmap — dark neon
# ─────────────────────────────────────────────

NEON_CMAP = LinearSegmentedColormap.from_list(
    "neon", ["#0d0221", "#1a0533", "#3d0754", "#7b2d8b", "#c653c6",
             "#ff79c6", "#ffcc5c", "#ffe29a"]
) if HAS_MPL else None


# ─────────────────────────────────────────────
#  Spectrogram
# ─────────────────────────────────────────────

def plot_spectrogram(
    spec:    np.ndarray,
    title:   str = "Mel-Spectrogram",
    sr:      int = 22050,
    hop:     int = 512,
    n_mels:  int = 128,
    ax=None,
    cmap:    str = "neon",
):
    _check_mpl()
    cmap = NEON_CMAP if cmap == "neon" else cmap

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    img = ax.imshow(
        spec, origin="lower", aspect="auto",
        cmap=cmap, interpolation="nearest",
        vmin=-1, vmax=1,
    )
    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bins")
    if ax.figure is not None:
        ax.figure.colorbar(img, ax=ax, format="%.1f")
    return ax


def compare_spectrograms(
    content_spec:  np.ndarray,
    style_spec:    np.ndarray,
    result_spec:   np.ndarray,
    save_path:     Optional[str] = None,
):
    _check_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#0d0221")

    for ax in axes:
        ax.set_facecolor("#0d0221")
        for spine in ax.spines.values():
            spine.set_edgecolor("#c653c6")
        ax.tick_params(colors="#ff79c6")
        ax.yaxis.label.set_color("#ff79c6")
        ax.xaxis.label.set_color("#ff79c6")
        ax.title.set_color("#ffcc5c")

    plot_spectrogram(content_spec, "Content Audio",  ax=axes[0])
    plot_spectrogram(style_spec,   "Style Audio",    ax=axes[1])
    plot_spectrogram(result_spec,  "Generated Audio", ax=axes[2])

    plt.tight_layout(pad=2)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ─────────────────────────────────────────────
#  Loss curve
# ─────────────────────────────────────────────

def plot_loss_curves(
    history:   List[Tuple],
    save_path: Optional[str] = None,
):
    """
    history: list of (iter, total, content, style, tv)
    """
    _check_mpl()
    iters    = [h[0] for h in history]
    total    = [h[1] for h in history]
    content  = [h[2] for h in history]
    style    = [h[3] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d0221")

    palette = ["#ff79c6", "#50fa7b", "#8be9fd", "#ffb86c"]

    for ax in axes:
        ax.set_facecolor("#131221")
        for spine in ax.spines.values():
            spine.set_edgecolor("#44475a")
        ax.tick_params(colors="#f8f8f2")
        ax.yaxis.label.set_color("#f8f8f2")
        ax.xaxis.label.set_color("#f8f8f2")
        ax.title.set_color("#ffcc5c")

    axes[0].semilogy(iters, total,   color=palette[0], lw=2, label="Total")
    axes[0].semilogy(iters, content, color=palette[1], lw=1.5, linestyle="--", label="Content")
    axes[0].semilogy(iters, style,   color=palette[2], lw=1.5, linestyle=":",  label="Style")
    axes[0].set_title("Training Loss (log scale)")
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Loss")
    axes[0].legend(facecolor="#0d0221", labelcolor="#f8f8f2")
    axes[0].grid(True, color="#44475a", alpha=0.3)

    axes[1].plot(iters, total, color=palette[0], lw=2)
    axes[1].set_title("Total Loss (linear scale)")
    axes[1].set_xlabel("Iteration"); axes[1].set_ylabel("Loss")
    axes[1].grid(True, color="#44475a", alpha=0.3)

    plt.tight_layout(pad=2)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ─────────────────────────────────────────────
#  Genre similarity heatmap
# ─────────────────────────────────────────────

def plot_style_similarity(
    genre_features:  dict,   # {genre_name: gram_matrix_np}
    save_path:       Optional[str] = None,
):
    """
    Visualise pairwise cosine similarity between genre Gram matrices.
    """
    _check_mpl()
    genres = list(genre_features.keys())
    n      = len(genres)
    sim    = np.zeros((n, n))

    for i, gi in enumerate(genres):
        fi = genre_features[gi].flatten()
        for j, gj in enumerate(genres):
            fj = genre_features[gj].flatten()
            sim[i, j] = np.dot(fi, fj) / (np.linalg.norm(fi) * np.linalg.norm(fj) + 1e-8)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0d0221")
    ax.set_facecolor("#0d0221")

    im = ax.imshow(sim, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(genres, rotation=45, ha="right", color="#ff79c6")
    ax.set_yticks(range(n)); ax.set_yticklabels(genres, color="#ff79c6")
    ax.set_title("Genre Style Similarity (Gram Matrix Cosine Similarity)",
                 color="#ffcc5c", fontsize=13, pad=12)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors="#f8f8f2")

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if sim[i,j] < 0.7 else "black")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved: {save_path}")
    plt.show()
    return fig
