"""Shared helpers for *Siamese Networks, Explained*.

The notebooks re-derive each idea step by step. This module keeps the model,
the pair and triplet samplers, the losses, and a consistent plotting style in
one place so every figure in the repo is drawn the same way.
"""
from __future__ import annotations

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Folder where `save_fig` writes the course figures (created if missing).
DOCS_DIR = os.path.join("docs", "figures")

# A small, consistent palette used by every notebook.
COLORS = {
    "encoder": "#2C5F8A",
    "encoder_fill": "#D6E6F2",
    "embed": "#1B7A6E",
    "embed_fill": "#D4EFEA",
    "distance": "#C45C26",
    "distance_fill": "#F4D7C8",
    "pos": "#2A9D8F",
    "neg": "#E76F51",
    "shared": "#6C4B9B",
    "shared_fill": "#E8DFF3",
    "anchor": "#3D5A80",
    "bg": "#F7F7F5",
    "text": "#1D1D1B",
    "muted": "#5C5C5C",
    "line": "#B0B0B0",
    "box": "#333333",
}


# --------------------------------------------------------------------------- setup
def set_docs_dir(path: str) -> None:
    """Folder where `save_fig` writes figures (created if missing)."""
    global DOCS_DIR
    DOCS_DIR = path
    os.makedirs(DOCS_DIR, exist_ok=True)


def save_fig(fig, name: str, dpi: int = 140) -> str:
    """Save a figure into docs/figures/ so the README shows what the notebooks computed."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    path = os.path.join(DOCS_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def set_seed(seed: int = 0) -> None:
    """Make numpy, random and torch reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_plot_style() -> None:
    """Clean default matplotlib style for every notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 11,
        }
    )


# --------------------------------------------------------------- data: pairs / triplets
def split_by_class(y: np.ndarray, train_classes) -> tuple[np.ndarray, np.ndarray]:
    """Split samples by *class label*, not by pair.

    If you first build pairs and then shuffle-split them, the same image (and
    the same class) can leak into both sides. Splitting by class first is the
    honest way to test one-shot / held-out identities.
    """
    train_classes = np.asarray(list(train_classes))
    train_mask = np.isin(y, train_classes)
    return train_mask, ~train_mask


def _indices_by_class(y: np.ndarray) -> dict:
    return {int(c): np.flatnonzero(y == c) for c in np.unique(y)}


def make_pairs(
    X: np.ndarray,
    y: np.ndarray,
    n_pos: int = 400,
    n_neg: int = 400,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample balanced positive (same class) and negative (different class) pairs.

    Returns
    -------
    x1, x2 : arrays of shape (n_pos + n_neg, ...)
    labels : int array of shape (n_pos + n_neg,), 1 = same class, 0 = different
    """
    if rng is None:
        rng = np.random.default_rng(0)
    by_class = _indices_by_class(y)
    classes = [c for c, idx in by_class.items() if len(idx) >= 1]
    classes_pos = [c for c, idx in by_class.items() if len(idx) >= 2]
    if len(classes_pos) == 0:
        raise ValueError("Need at least one class with two examples to build positive pairs.")
    if len(classes) < 2:
        raise ValueError("Need at least two classes to build negative pairs.")

    def sample_pos():
        c = int(rng.choice(classes_pos))
        i, j = rng.choice(by_class[c], size=2, replace=False)
        return i, j

    def sample_neg():
        c1, c2 = rng.choice(classes, size=2, replace=False)
        i = int(rng.choice(by_class[int(c1)]))
        j = int(rng.choice(by_class[int(c2)]))
        return i, j

    idx1, idx2, labels = [], [], []
    for _ in range(n_pos):
        i, j = sample_pos()
        idx1.append(i)
        idx2.append(j)
        labels.append(1)
    for _ in range(n_neg):
        i, j = sample_neg()
        idx1.append(i)
        idx2.append(j)
        labels.append(0)
    idx1 = np.asarray(idx1)
    idx2 = np.asarray(idx2)
    # shuffle so batches mix positives and negatives
    order = rng.permutation(len(labels))
    return X[idx1][order], X[idx2][order], np.asarray(labels, dtype=np.int64)[order]


def make_triplets(
    X: np.ndarray,
    y: np.ndarray,
    n_triplets: int = 400,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample (anchor, positive, negative) triplets.

    The anchor and the positive share a class; the negative comes from another
    class. No hard-negative mining — the set is tiny and the goal is clarity.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    by_class = _indices_by_class(y)
    classes = [c for c, idx in by_class.items() if len(idx) >= 1]
    classes_pos = [c for c, idx in by_class.items() if len(idx) >= 2]
    if len(classes_pos) == 0 or len(classes) < 2:
        raise ValueError("Need two classes, and one class with at least two examples.")

    a_idx, p_idx, n_idx = [], [], []
    for _ in range(n_triplets):
        c_pos = int(rng.choice(classes_pos))
        c_neg = int(rng.choice([c for c in classes if c != c_pos]))
        i, j = rng.choice(by_class[c_pos], size=2, replace=False)
        k = int(rng.choice(by_class[c_neg]))
        a_idx.append(i)
        p_idx.append(j)
        n_idx.append(k)
    return X[np.asarray(a_idx)], X[np.asarray(p_idx)], X[np.asarray(n_idx)]


# -------------------------------------------------------------------- model + losses
class MLPEncoder(nn.Module):
    """A tiny two-layer MLP that maps a flat vector to a low-dimensional embedding."""

    def __init__(self, in_dim: int, hidden: int = 64, embed_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, D) or (B, H, W) images — we always flatten.
        x = x.reshape(x.shape[0], -1).float()
        return self.net(x)


class SiameseNetwork(nn.Module):
    """Two branches, one encoder: the weights are literally the same module.

    Calling the encoder twice is what makes the network *Siamese* — there is
    only one set of parameters, so both inputs are mapped by the same function.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        dist = euclidean_distance(z1, z2)
        return z1, z2, dist

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def euclidean_distance(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """Pairwise Euclidean distance, one value per row: ||z1 - z2||_2."""
    return torch.norm(z1 - z2, dim=-1)


def contrastive_loss(dist: torch.Tensor, label: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Hadsell et al. contrastive loss (2006).

    ``label`` is 1 for a positive (same class) pair and 0 for a negative pair::

        L = y * d^2  +  (1 - y) * max(0, margin - d)^2

    Positive pairs are pulled together; negative pairs are pushed apart only
    until they are at least ``margin`` away (the hinge).
    """
    label = label.float()
    pos = label * dist.pow(2)
    neg = (1.0 - label) * F.relu(margin - dist).pow(2)
    return (pos + neg).mean()


def triplet_loss(
    z_anchor: torch.Tensor,
    z_positive: torch.Tensor,
    z_negative: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Triplet hinge loss.

        L = max(0,  d(anchor, positive) - d(anchor, negative) + margin)

    The anchor should end up closer to the positive than to the negative by
    at least ``margin``.
    """
    d_pos = euclidean_distance(z_anchor, z_positive)
    d_neg = euclidean_distance(z_anchor, z_negative)
    return F.relu(d_pos - d_neg + margin).mean()


def contrastive_loss_numpy(dist, label, margin: float = 1.0):
    """NumPy twin of ``contrastive_loss``, used to plot the loss curves."""
    dist = np.asarray(dist, dtype=float)
    label = np.asarray(label, dtype=float)
    pos = label * dist**2
    neg = (1.0 - label) * np.clip(margin - dist, 0, None) ** 2
    return pos + neg


def triplet_loss_numpy(d_pos, d_neg, margin: float = 1.0):
    """NumPy twin of ``triplet_loss`` for a single (d_pos, d_neg) or arrays."""
    d_pos = np.asarray(d_pos, dtype=float)
    d_neg = np.asarray(d_neg, dtype=float)
    return np.clip(d_pos - d_neg + margin, 0, None)


# ----------------------------------------------------------------- training helpers
def _batches(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def train_contrastive(
    model: SiameseNetwork,
    x1: np.ndarray,
    x2: np.ndarray,
    labels: np.ndarray,
    epochs: int = 15,
    lr: float = 1e-3,
    batch_size: int = 64,
    margin: float = 1.0,
    seed: int = 0,
    snapshot_x: np.ndarray | None = None,
    snapshot_epochs: tuple[int, ...] | None = None,
) -> dict:
    """A plain Adam loop on contrastive pairs. Returns a history dict.

    If ``snapshot_x`` is given, embeddings of those points are stored at
    epoch 0 (before any step), at each epoch in ``snapshot_epochs``, and
    after the last epoch.
    """
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x1_t = torch.from_numpy(np.asarray(x1)).float()
    x2_t = torch.from_numpy(np.asarray(x2)).float()
    y_t = torch.from_numpy(np.asarray(labels)).float()
    n = len(labels)
    history = {"loss": []}
    snapshots = {}

    def take_snapshot(epoch_label: int):
        if snapshot_x is None:
            return
        model.eval()
        with torch.no_grad():
            z = model.embed(torch.from_numpy(np.asarray(snapshot_x)).float()).numpy()
        snapshots[epoch_label] = z

    take_snapshot(0)
    model.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        seen = 0
        for idx in _batches(n, batch_size, rng):
            opt.zero_grad()
            _, _, dist = model(x1_t[idx], x2_t[idx])
            loss = contrastive_loss(dist, y_t[idx], margin=margin)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(idx)
            seen += len(idx)
        history["loss"].append(running / max(seen, 1))
        if snapshot_epochs and epoch in snapshot_epochs:
            take_snapshot(epoch)
            model.train()
    if snapshot_x is not None and epochs not in snapshots:
        take_snapshot(epochs)
    history["snapshots"] = snapshots
    return history


@torch.no_grad()
def pairwise_distances(model: SiameseNetwork, X: np.ndarray) -> np.ndarray:
    """Euclidean distances between every pair of embeddings of ``X``."""
    model.eval()
    z = model.embed(torch.from_numpy(np.asarray(X)).float()).numpy()
    diff = z[:, None, :] - z[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def threshold_accuracy(dist: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    """Predict 'same' when distance < threshold; return accuracy."""
    pred = (np.asarray(dist) < threshold).astype(int)
    return float((pred == np.asarray(labels)).mean())


def best_threshold(dist: np.ndarray, labels: np.ndarray, n_grid: int = 101) -> tuple[float, float]:
    """Sweep a linear grid of thresholds; return (best_threshold, best_accuracy)."""
    dist = np.asarray(dist, dtype=float)
    labels = np.asarray(labels)
    lo, hi = float(dist.min()), float(dist.max())
    if lo == hi:
        acc = threshold_accuracy(dist, labels, lo)
        return lo, acc
    grid = np.linspace(lo, hi, n_grid)
    scores = [threshold_accuracy(dist, labels, t) for t in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), float(scores[k])


# ------------------------------------------------------------------- plot helpers
def show_digit_panel(ax, images, titles=None, cmap="gray_r"):
    """Draw a row of 8x8 (or any H×W) images on a single axes-like grid.

    ``ax`` should be an array of axes, one per image.
    """
    axes = np.atleast_1d(ax).ravel()
    for i, a in enumerate(axes):
        a.set_axis_off()
        if i < len(images):
            img = np.asarray(images[i])
            a.imshow(img, cmap=cmap, interpolation="nearest")
            if titles is not None and i < len(titles):
                a.set_title(titles[i], fontsize=10, color=COLORS["text"])


def plot_embedding_2d(ax, z, y, title="", legend=True, s=28, alpha=0.85):
    """Scatter a 2-D embedding, coloured by class label."""
    z = np.asarray(z)
    y = np.asarray(y)
    classes = np.unique(y)
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        mask = y == c
        ax.scatter(
            z[mask, 0],
            z[mask, 1],
            s=s,
            alpha=alpha,
            color=cmap(int(i) % 10),
            label=str(c),
            edgecolors="none",
        )
    ax.set_title(title)
    ax.set_xlabel("z₁")
    ax.set_ylabel("z₂")
    ax.set_aspect("equal", adjustable="datalim")
    if legend:
        ax.legend(title="class", fontsize=8, frameon=False, loc="best", markerscale=1.2)


def draw_siamese_architecture(ax=None, title="A Siamese network"):
    """Draw the twin-encoder architecture with a single shared-weight box."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0.15, 4.55)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])

    def box(x, y, w, h, facecolor, edgecolor, text, fontsize=10, lw=1.4, radius=0.12, text_color=None):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            linewidth=lw,
            edgecolor=edgecolor,
            facecolor=facecolor,
            zorder=2,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color or COLORS["text"],
            zorder=3,
            linespacing=1.3,
        )
        return p

    def arrow(x1, y1, x2, y2, color=COLORS["box"]):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.4,
                color=color,
                zorder=1,
            )
        )

    # Twin rows
    row_y = [2.85, 0.85]
    labels_in = ["input  $x_1$", "input  $x_2$"]
    labels_z = ["embedding  $z_1 = f(x_1; W)$", "embedding  $z_2 = f(x_2; W)$"]
    for y, lin, lz in zip(row_y, labels_in, labels_z):
        box(0.25, y, 1.9, 0.95, "#FFFFFF", COLORS["box"], lin, fontsize=10)
        arrow(2.2, y + 0.47, 2.7, y + 0.47)
        box(
            2.75,
            y,
            2.7,
            0.95,
            COLORS["encoder_fill"],
            COLORS["encoder"],
            "encoder  $f(\\cdot; W)$",
            fontsize=10,
            lw=1.6,
        )
        arrow(5.5, y + 0.47, 6.0, y + 0.47)
        box(6.05, y, 2.7, 0.95, COLORS["embed_fill"], COLORS["embed"], lz, fontsize=9)

    # Shared-weights bracket around both encoders
    box(
        2.55,
        0.55,
        3.1,
        3.55,
        COLORS["shared_fill"],
        COLORS["shared"],
        "",
        lw=1.5,
        radius=0.16,
    )
    # redraw encoders on top of the shared box
    for y in row_y:
        box(
            2.75,
            y,
            2.7,
            0.95,
            COLORS["encoder_fill"],
            COLORS["encoder"],
            "encoder  $f(\\cdot; W)$",
            fontsize=10,
            lw=1.6,
        )
    ax.text(
        4.1,
        2.35,
        "shared weights  $W$\n(one encoder, used twice)",
        ha="center",
        va="center",
        fontsize=8.5,
        color=COLORS["shared"],
        fontstyle="italic",
        zorder=4,
    )

    # Merge to distance
    ax.plot([8.75, 9.15], [3.32, 2.35], color=COLORS["box"], lw=1.4, zorder=1)
    ax.plot([8.75, 9.15], [1.32, 2.35], color=COLORS["box"], lw=1.4, zorder=1)
    arrow(9.15, 2.35, 9.4, 2.35)
    box(
        9.4,
        1.85,
        2.5,
        1.0,
        COLORS["distance_fill"],
        COLORS["distance"],
        "distance\n$d = \\|z_1 - z_2\\|$",
        fontsize=10,
        lw=1.6,
    )
    if created:
        return ax.figure, ax
    return ax


def draw_classifier_vs_siamese(fig=None):
    """Side-by-side schematic: a 10-way classifier vs. a same/different network."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    if fig is None:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    else:
        axes = fig.axes

    def box(ax, x, y, w, h, fc, ec, text, fs=9.5):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.1",
                linewidth=1.3,
                edgecolor=ec,
                facecolor=fc,
                zorder=2,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3)

    def arr(ax, x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=COLORS["box"], zorder=1
            )
        )

    # Left: classifier
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_axis_off()
    ax.set_title("Classifier: “what class is this?”", fontsize=12)
    box(ax, 3.2, 4.7, 3.6, 0.9, "#FFFFFF", COLORS["box"], "one image  $x$")
    arr(ax, 5, 4.7, 5, 4.15)
    box(ax, 2.6, 3.15, 4.8, 1.0, COLORS["encoder_fill"], COLORS["encoder"], "encoder + class head")
    arr(ax, 5, 3.15, 5, 2.55)
    # 10 logits
    for i, lab in enumerate(["0", "1", "2", "…", "9"]):
        box(ax, 1.3 + i * 1.5, 1.35, 1.2, 0.85, "#FFF6D8", "#C4A35A", lab, fs=9)
    arr(ax, 5, 1.35, 5, 0.75)
    box(ax, 2.7, 0.15, 4.6, 0.6, "#FFFFFF", COLORS["box"], "argmax  →  a class label", fs=9)

    # Right: siamese
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_axis_off()
    ax.set_title("Siamese: “are these the same?”", fontsize=12)
    box(ax, 0.6, 4.7, 3.6, 0.9, "#FFFFFF", COLORS["box"], "image  $x_1$")
    box(ax, 5.8, 4.7, 3.6, 0.9, "#FFFFFF", COLORS["box"], "image  $x_2$")
    arr(ax, 2.4, 4.7, 2.4, 4.15)
    arr(ax, 7.6, 4.7, 7.6, 4.15)
    box(ax, 0.5, 3.15, 3.8, 1.0, COLORS["encoder_fill"], COLORS["encoder"], "encoder  $f(\\cdot;W)$")
    box(ax, 5.7, 3.15, 3.8, 1.0, COLORS["encoder_fill"], COLORS["encoder"], "encoder  $f(\\cdot;W)$")
    ax.text(5, 3.65, "shared $W$", ha="center", va="center", fontsize=8.5, color=COLORS["shared"], fontstyle="italic")
    arr(ax, 2.4, 3.15, 2.4, 2.55)
    arr(ax, 7.6, 3.15, 7.6, 2.55)
    box(ax, 0.7, 1.7, 3.4, 0.85, COLORS["embed_fill"], COLORS["embed"], "$z_1$")
    box(ax, 5.9, 1.7, 3.4, 0.85, COLORS["embed_fill"], COLORS["embed"], "$z_2$")
    arr(ax, 4.1, 2.1, 4.7, 2.1)
    arr(ax, 5.9, 2.1, 5.3, 2.1)
    box(ax, 3.3, 0.2, 3.4, 1.15, COLORS["distance_fill"], COLORS["distance"], "distance $d$\nthen a threshold", fs=9.5)
    return fig


def draw_oneshot_idea(ax=None):
    """Schematic of the one-shot problem: a query and a tiny support set."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(10.5, 3.6))
    else:
        fig = ax.figure
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.set_axis_off()
    ax.set_title("One-shot recognition: compare a query to one example per class", fontsize=12, pad=8)

    def box(x, y, w, h, fc, ec, text, fs=10):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.1",
                lw=1.3,
                edgecolor=ec,
                facecolor=fc,
                zorder=2,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3)

    box(0.3, 1.4, 2.2, 1.5, "#FFFFFF", COLORS["box"], "query\n(unseen class)", fs=10)
    ax.annotate(
        "",
        xy=(3.0, 2.15),
        xytext=(2.5, 2.15),
        arrowprops=dict(arrowstyle="-|>", color=COLORS["box"], lw=1.3),
    )
    ax.text(3.9, 3.7, "support set  (one example each)", ha="center", fontsize=9, color=COLORS["muted"])
    # three support cards
    supports = [
        (3.2, "class A", COLORS["encoder_fill"], COLORS["encoder"], "d = 1.4"),
        (5.5, "class B", COLORS["embed_fill"], COLORS["embed"], "d = 0.3  ← nearest"),
        (7.8, "class C", "#FDE8E2", COLORS["neg"], "d = 1.1"),
    ]
    for x, name, fc, ec, dist in supports:
        box(x, 1.5, 2.0, 1.4, fc, ec, name, fs=10)
        ax.text(x + 1.0, 0.7, dist, ha="center", fontsize=9, color=COLORS["text"])
        ax.annotate(
            "",
            xy=(x + 1.0, 2.9),
            xytext=(1.4, 2.9),
            arrowprops=dict(arrowstyle="-", color=COLORS["line"], lw=1.0, ls="--"),
        )
    ax.text(
        5.5,
        0.22,
        "The label of the nearest support example is the prediction. No class head is needed.",
        ha="center",
        fontsize=9,
        color=COLORS["muted"],
    )
    if created:
        return fig, ax
    return ax


def draw_applications(fig=None):
    """Four small schematics of where Siamese networks are used."""
    from matplotlib.patches import Circle, FancyBboxPatch, Ellipse, FancyArrowPatch

    if fig is None:
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.3))
    titles = [
        "Face verification",
        "Signature check",
        "Duplicate detection",
        "Scaffold hopping",
    ]
    sub = [
        "same person?",
        "same writer?",
        "same product / question?",
        "same activity, new core?",
    ]

    def card(ax, title, subtitle):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, pad=6)
        ax.text(5, 0.5, subtitle, ha="center", fontsize=8.5, color=COLORS["muted"])

    # 1. two face ellipses
    ax = axes[0]
    card(ax, titles[0], sub[0])
    for cx in (3.0, 7.0):
        ax.add_patch(Ellipse((cx, 6.2), 2.6, 3.4, facecolor="#F3E6D8", edgecolor="#6A4A3A", lw=1.3))
        ax.add_patch(Circle((cx - 0.55, 6.6), 0.28, color="#3A2A20"))
        ax.add_patch(Circle((cx + 0.55, 6.6), 0.28, color="#3A2A20"))
        ax.add_patch(FancyBboxPatch((cx - 0.55, 5.15), 1.1, 0.25, boxstyle="round,pad=0.02", fc="#3A2A20", ec="none"))
    ax.annotate("", xy=(5.5, 6.2), xytext=(4.5, 6.2), arrowprops=dict(arrowstyle="<->", color=COLORS["distance"], lw=1.4))
    ax.text(5, 7.9, "d", ha="center", color=COLORS["distance"], fontsize=10)

    # 2. two signatures
    ax = axes[1]
    card(ax, titles[1], sub[1])
    xs = np.linspace(1.2, 4.4, 40)
    ax.plot(xs, 6.3 + 0.55 * np.sin(2.6 * xs) + 0.15 * np.sin(7 * xs), color=COLORS["encoder"], lw=1.8)
    xs = np.linspace(5.6, 8.8, 40)
    ax.plot(xs, 6.3 + 0.5 * np.sin(2.4 * xs + 0.4) + 0.18 * np.sin(6.5 * xs), color=COLORS["embed"], lw=1.8)
    ax.add_patch(FancyBboxPatch((1.0, 5.1), 3.6, 2.6, boxstyle="round,pad=0.04", fill=False, ec=COLORS["line"], lw=1.0))
    ax.add_patch(FancyBboxPatch((5.4, 5.1), 3.6, 2.6, boxstyle="round,pad=0.04", fill=False, ec=COLORS["line"], lw=1.0))
    ax.annotate("", xy=(5.4, 6.4), xytext=(4.6, 6.4), arrowprops=dict(arrowstyle="<->", color=COLORS["distance"], lw=1.4))

    # 3. two document rectangles
    ax = axes[2]
    card(ax, titles[2], sub[2])
    for x0 in (1.4, 5.6):
        ax.add_patch(FancyBboxPatch((x0, 4.6), 3.0, 3.6, boxstyle="round,pad=0.04,rounding_size=0.15", fc="#FFFFFF", ec=COLORS["box"], lw=1.2))
        for k, w in enumerate((2.2, 1.7, 2.0, 1.3)):
            ax.add_patch(FancyBboxPatch((x0 + 0.35, 7.4 - 0.7 * k), w, 0.22, boxstyle="round,pad=0.01", fc=COLORS["line"], ec="none"))
    ax.annotate("", xy=(5.6, 6.4), xytext=(4.4, 6.4), arrowprops=dict(arrowstyle="<->", color=COLORS["distance"], lw=1.4))

    # 4. two different "scaffolds" (simple rings) with a shared marker
    ax = axes[3]
    card(ax, titles[3], sub[3])
    ax.add_patch(Circle((3.0, 6.3), 1.15, fill=False, ec=COLORS["encoder"], lw=2.0))
    ax.add_patch(Circle((3.0, 6.3), 0.15, fc=COLORS["pos"], ec=COLORS["pos"]))
    # hex-like second scaffold: a square + a triangle feeling
    square = np.array([[6.2, 5.3], [8.2, 5.3], [8.2, 7.3], [6.2, 7.3], [6.2, 5.3]])
    ax.plot(square[:, 0], square[:, 1], color=COLORS["shared"], lw=2.0)
    ax.add_patch(Circle((7.2, 6.3), 0.15, fc=COLORS["pos"], ec=COLORS["pos"]))
    ax.annotate("", xy=(5.9, 6.3), xytext=(4.3, 6.3), arrowprops=dict(arrowstyle="<->", color=COLORS["distance"], lw=1.4))
    ax.text(5, 8.2, "different cores, same class", ha="center", fontsize=8, color=COLORS["pos"])
    return fig
