"""Latent space visualization utilities.

Produces diagnostic plots for the paper:
- t-SNE / PCA of z_vis vs z_amodal vs z_nuis
- Severity vs OIC score scatter / curve
- Reappearance event traces
"""

from __future__ import annotations

from pathlib import Path

import torch
import numpy as np


def _ensure_matplotlib():
    """Lazy import to avoid errors on headless nodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    return plt, mpatches


def plot_severity_vs_oic(
    severity_centroids: list[float],
    oic_scores: list[float],
    baseline_curves: dict[str, list[float]] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Paper Figure: OIC score vs occlusion severity.

    Shows ICOWM's flat curve vs baselines' steep degradation.
    """
    plt, _ = _ensure_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(severity_centroids, oic_scores, "o-", color="#2196F3",
            linewidth=2.5, markersize=8, label="ICOWM (Ours)", zorder=5)

    if baseline_curves:
        colors = ["#F44336", "#FF9800", "#4CAF50", "#9C27B0", "#795548"]
        for i, (name, scores) in enumerate(baseline_curves.items()):
            c = colors[i % len(colors)]
            ax.plot(severity_centroids, scores, "s--", color=c,
                    linewidth=1.5, markersize=6, label=name, alpha=0.8)

    ax.set_xlabel("Occlusion Severity", fontsize=12)
    ax.set_ylabel("OIC Score (↑)", fontsize=12)
    ax.set_title("Amodal Consistency under Occlusion", fontsize=13)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_latent_pca(
    z_vis: np.ndarray,
    z_amodal: np.ndarray,
    z_nuis: np.ndarray | None = None,
    save_path: str | Path | None = None,
) -> None:
    """PCA scatter of the three latent channels.

    z_vis and z_amodal should cluster differently;
    z_nuis should be separated from z_amodal (factorization).
    """
    from sklearn.decomposition import PCA

    plt, mpatches = _ensure_matplotlib()

    # Combine and fit PCA
    arrays = [z_vis, z_amodal]
    labels = ["z_vis", "z_amodal"]
    colors_list = ["#2196F3", "#F44336"]

    if z_nuis is not None:
        arrays.append(z_nuis)
        labels.append("z_nuis")
        colors_list.append("#4CAF50")

    combined = np.concatenate(arrays, axis=0)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(combined)

    fig, ax = plt.subplots(figsize=(6, 6))
    offset = 0
    patches = []
    for arr, label, color in zip(arrays, labels, colors_list):
        n = arr.shape[0]
        ax.scatter(coords[offset:offset + n, 0],
                   coords[offset:offset + n, 1],
                   c=color, s=10, alpha=0.5)
        patches.append(mpatches.Patch(color=color, label=label))
        offset += n

    ax.legend(handles=patches, fontsize=10)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})", fontsize=11)
    ax.set_title("Latent Channel Factorization (PCA)", fontsize=13)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reappearance_trace(
    z_amodal_ts: np.ndarray,
    visibility_ts: np.ndarray,
    save_path: str | Path | None = None,
) -> None:
    """Plot z_amodal norm and visibility over time for a single sample.

    Shows how z_amodal remains stable during low-visibility windows.
    """
    plt, _ = _ensure_matplotlib()

    T = len(visibility_ts)
    t_axis = np.arange(T)

    norms = np.linalg.norm(z_amodal_ts, axis=-1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True)

    ax1.plot(t_axis, visibility_ts, color="#4CAF50", linewidth=2)
    ax1.fill_between(t_axis, 0, visibility_ts, alpha=0.2, color="#4CAF50")
    ax1.set_ylabel("Visibility", fontsize=11)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Reappearance Trace", fontsize=13)
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_axis, norms, color="#2196F3", linewidth=2)
    ax2.set_ylabel("‖z_amodal‖", fontsize=11)
    ax2.set_xlabel("Time Step", fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_drift_histogram(
    drifts: list[float],
    save_path: str | Path | None = None,
) -> None:
    """Histogram of hidden-state drift values across occlusion segments."""
    plt, _ = _ensure_matplotlib()
    fig, ax = plt.subplots(figsize=(5, 3.5))

    ax.hist(drifts, bins=30, color="#2196F3", alpha=0.8, edgecolor="white")
    ax.axvline(np.mean(drifts), color="#F44336", linestyle="--",
               linewidth=2, label=f"Mean: {np.mean(drifts):.3f}")
    ax.set_xlabel("Drift (1 − cos_sim)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Hidden-State Drift Distribution", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
