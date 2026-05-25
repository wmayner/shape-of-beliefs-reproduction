"""Notebook entry 01 — probe geometry depends on the optimizer.

Demonstrates that the per-layer intrinsic-dimensionality pattern reported in
Sarfati et al. 2026 Fig 4A is partly an artifact of training the probes with
AdamW + weight decay. A second-order optimizer that finds the regularised
max-margin solution (sklearn `LogisticRegression(solver="lbfgs")`) produces
clean low-dim Gram structure at every layer.

Run: uv run python notebook/01_adamw_vs_lbfgs.py
Inputs:  data/vary_mu.npz  (produced by 00_sweeps.py)
Outputs: cache/note_01_adamw_vs_lbfgs__seed{SEED}.npz
         figures/note_01_adamw_vs_lbfgs.png

See NOTEBOOK.md "Paper Fig 4A 'intrinsic-dim varies with layer' is partly an
optimizer artifact" for the writeup.
"""

# %% Imports
import sys
from pathlib import Path

# Allow running this script from anywhere; `lib.py` lives one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from lib import CACHE, DATA, FIGURES, MIN_POS, SEED, maybe_show

EPOCHS = 100  # paper protocol
LR = 1e-2
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 2048
SKLEARN_C = 10.0  # gives paper-like Gram structure across all layers
LAYERS_TO_SHOW = [0, 4, 8, 12, 14, 15]

# %% Load static cache
d_mu = np.load(DATA / "vary_mu.npz")
m = d_mu["pos"] >= MIN_POS
H = d_mu["h"][m]  # (N, L, d)
y_mu = d_mu["mu"][m].astype(np.int64)
seeds = d_mu["seed"][m].astype(np.int64)
mu_values = np.array(sorted(np.unique(y_mu)))
y_idx = np.searchsorted(mu_values, y_mu)
n_layers, d_model = H.shape[1], H.shape[2]
n_classes = len(mu_values)

TRAIN_SEEDS = set(range(0, 8))
train_mask = np.isin(seeds, list(TRAIN_SEEDS))
print(
    f"N_train={train_mask.sum()}, d={d_model}, n_classes={n_classes}, "
    f"layers tested={LAYERS_TO_SHOW}"
)


# %% Probe-training helpers
def train_adamw(X: np.ndarray, y: np.ndarray, *, seed: int = SEED) -> np.ndarray:
    """Paper protocol: nn.Linear + AdamW(lr=1e-2, wd=1e-2), 100 epochs."""
    torch.manual_seed(seed)
    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    probe = torch.nn.Linear(X.shape[1], n_classes, bias=False)
    opt = torch.optim.AdamW(probe.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_t, y_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    for _ in range(EPOCHS):
        for bx, by in loader:
            opt.zero_grad()
            F.cross_entropy(probe(bx), by).backward()
            opt.step()
    return probe.weight.detach().numpy().astype(np.float32)


def train_lbfgs(X: np.ndarray, y: np.ndarray, *, seed: int = SEED) -> np.ndarray:
    """Sklearn LogReg with L-BFGS solver — converges to regularised global optimum.

    Matches the paper's no-feature-scaling and no-bias setup so the only
    difference vs `train_adamw` is the optimiser.
    """
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        C=SKLEARN_C,
        fit_intercept=False,
        random_state=seed,
    )
    clf.fit(X, y)
    return clf.coef_.astype(np.float32)


def centered_unit_norm_gram(W: np.ndarray) -> np.ndarray:
    Wc = W - W.mean(axis=0, keepdims=True)
    n = np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12
    Wn = Wc / n
    return Wn @ Wn.T


def top_k_var_frac(K: np.ndarray, k: int = 3) -> float:
    eig = np.sort(np.linalg.eigvalsh(K))[::-1]
    eig = np.clip(eig, 0, None)
    return float(eig[:k].sum() / max(eig.sum(), 1e-12))


def cumulative_var(K: np.ndarray) -> np.ndarray:
    eig = np.sort(np.linalg.eigvalsh(K))[::-1]
    eig = np.clip(eig, 0, None)
    total = max(eig.sum(), 1e-12)
    return np.cumsum(eig) / total


# %% Train both probes at each layer and compute Gram + intrinsic dim
cache_path = CACHE / f"note_01_adamw_vs_lbfgs__seed{SEED}.npz"
if cache_path.exists():
    print(f"Loading cache: {cache_path}")
    d = np.load(cache_path)
    K_adamw = d["K_adamw"]  # (n_show, C, C)
    K_lbfgs = d["K_lbfgs"]
    cum_adamw = d["cum_adamw"]  # (n_show, C)
    cum_lbfgs = d["cum_lbfgs"]
    top3_adamw = d["top3_adamw"]
    top3_lbfgs = d["top3_lbfgs"]
else:
    K_adamw = np.empty((len(LAYERS_TO_SHOW), n_classes, n_classes), dtype=np.float32)
    K_lbfgs = np.empty_like(K_adamw)
    cum_adamw = np.empty((len(LAYERS_TO_SHOW), n_classes), dtype=np.float32)
    cum_lbfgs = np.empty_like(cum_adamw)
    top3_adamw = np.empty(len(LAYERS_TO_SHOW), dtype=np.float32)
    top3_lbfgs = np.empty(len(LAYERS_TO_SHOW), dtype=np.float32)

    for i, L in enumerate(LAYERS_TO_SHOW):
        X = H[train_mask, L]
        y = y_idx[train_mask]

        W_a = train_adamw(X, y, seed=SEED)
        W_l = train_lbfgs(X, y, seed=SEED)

        K_adamw[i] = centered_unit_norm_gram(W_a)
        K_lbfgs[i] = centered_unit_norm_gram(W_l)
        cum_adamw[i] = cumulative_var(K_adamw[i])
        cum_lbfgs[i] = cumulative_var(K_lbfgs[i])
        top3_adamw[i] = top_k_var_frac(K_adamw[i])
        top3_lbfgs[i] = top_k_var_frac(K_lbfgs[i])
        print(
            f"  L{L:2d}: top-3 frac  AdamW={top3_adamw[i]:.3f}  "
            f"L-BFGS={top3_lbfgs[i]:.3f}"
        )

    np.savez(
        cache_path,
        layers=np.array(LAYERS_TO_SHOW),
        mu_values=mu_values,
        K_adamw=K_adamw,
        K_lbfgs=K_lbfgs,
        cum_adamw=cum_adamw,
        cum_lbfgs=cum_lbfgs,
        top3_adamw=top3_adamw,
        top3_lbfgs=top3_lbfgs,
        seed=np.int64(SEED),
        epochs=np.int64(EPOCHS),
        weight_decay=np.float32(WEIGHT_DECAY),
        sklearn_C=np.float32(SKLEARN_C),
    )
    print(f"Saved: {cache_path}")


# %% Plot: 3 panels
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

# (A) top-3 eig fraction vs layer, both methods
ax = axes[0]
ax.plot(LAYERS_TO_SHOW, top3_adamw, "o-", color="C0", label="AdamW (paper)")
ax.plot(LAYERS_TO_SHOW, top3_lbfgs, "s-", color="C1", label="L-BFGS (max-margin)")
ax.set_xlabel("layer")
ax.set_ylabel("top-3 eigenvalue fraction")
ax.set_title("A — geometry vs layer\n(higher = more low-dim structure)")
ax.set_ylim(0, 1.0)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# (B) Gram matrix at layer 14, AdamW
L14_idx = LAYERS_TO_SHOW.index(14)
ax = axes[1]
im = ax.imshow(K_adamw[L14_idx], cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(n_classes))
ax.set_yticks(range(n_classes))
ax.set_xticklabels([str(int(m)) for m in mu_values], rotation=45, fontsize=7)
ax.set_yticklabels([str(int(m)) for m in mu_values], fontsize=7)
ax.set_title(f"B — Gram at L14, AdamW\n(top-3 frac={top3_adamw[L14_idx]:.2f})")
plt.colorbar(im, ax=ax, fraction=0.046)

# (C) Gram matrix at layer 14, L-BFGS
ax = axes[2]
im = ax.imshow(K_lbfgs[L14_idx], cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(n_classes))
ax.set_yticks(range(n_classes))
ax.set_xticklabels([str(int(m)) for m in mu_values], rotation=45, fontsize=7)
ax.set_yticklabels([str(int(m)) for m in mu_values], fontsize=7)
ax.set_title(f"C — Gram at L14, L-BFGS\n(top-3 frac={top3_lbfgs[L14_idx]:.2f})")
plt.colorbar(im, ax=ax, fraction=0.046)

plt.savefig(FIGURES / "note_01_adamw_vs_lbfgs.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Verification summary
print("\n=== Probe-geometry-by-optimizer summary ===")
print(f"  {'layer':<6}{'AdamW top-3':<14}{'L-BFGS top-3':<14}")
for i, L in enumerate(LAYERS_TO_SHOW):
    print(f"  L{L:<5}{top3_adamw[i]:<14.3f}{top3_lbfgs[i]:<14.3f}")
print(
    "\nIf the layer-dependence in 'AdamW top-3' is large and 'L-BFGS top-3' "
    "is flat (~0.8 everywhere), the finding is reproduced."
)
