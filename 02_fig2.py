"""Stage 02 — reproduces paper Figure 2 (distribution-switch dynamics).

Input (preferred): data/summary/fig2_dynamics.npz   (produced by 0a_summarize.py)
Input (fallback):  data/dynamics.npz                (2.7 GB raw — only the L=LAYER slice is used)
Output: figures/fig2_dynamics.png  — 4-panel figure
        A: input scatter
        B: output (mean, std) over t (twin y-axes)
        C: 2D PCA of layer-14 activations colored by t
        D: trajectory in (mean, std) plane
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from sklearn.decomposition import PCA

from lib import (
    DATA,
    FIGURES,
    LAYER,
    N_PER_REGIME,
    N_SEEDS_DYN,
    SEED,
    SWITCH,
    emp_stats,
    maybe_show,
)

# %% Load summary if available, else fall back to the 2.7 GB raw dynamics
summary_path = DATA / "summary" / "fig2_dynamics.npz"
if summary_path.exists():
    print(f"Loading summary: {summary_path}")
    d = np.load(summary_path)
    H_layer = d["H_dyn"]  # (S, T, 2048) — already at LAYER
    P_dyn = d["P_dyn"]
    X_dyn = d["X_dyn"]
else:
    print(f"No summary at {summary_path} — loading raw dynamics.npz (2.7 GB)")
    d = np.load(DATA / "dynamics.npz")
    H_dyn, P_dyn, X_dyn = d["h"], d["p"], d["x"]
    H_layer = H_dyn[:, :, LAYER, :]
    del H_dyn
print(f"H_layer: {H_layer.shape}, P {P_dyn.shape}, X {X_dyn.shape}")

# %% Compute (mean, std) trajectories
P_means, P_stds = emp_stats(P_dyn)  # both (S, T_com)
P_mean_avg = P_means.mean(0)  # (T_com,)
P_std_avg = P_stds.mean(0)
N_COM = P_means.shape[1]  # 1999 com2num positions
SWITCH_COM = N_PER_REGIME  # com index where new regime starts

# %% Fig 2 — 4-panel
fig = plt.figure(figsize=(8, 6))

# (A) input scatter
ax = fig.add_subplot(2, 2, 1)
for s in range(N_SEEDS_DYN):
    ax.scatter(np.arange(X_dyn.shape[1]), X_dyn[s], s=2, alpha=0.3)
ax.axvline(N_PER_REGIME, color="red", linestyle="--", lw=1, alpha=0.6)
ax.set_xlabel("input number index")
ax.set_ylabel("value")
ax.set_title(
    "(A) Input: $\\mathcal{N}("
    + f"{SWITCH[0]},{SWITCH[1]}"
    + ") \\rightarrow \\mathcal{N}("
    + f"{SWITCH[2]},{SWITCH[3]}"
    + ")$"
)

# (B) output mean & std (twin y-axes)
ax = fig.add_subplot(2, 2, 2)
ts = np.arange(N_COM)
ax.plot(ts, P_mean_avg, color="C0", lw=1.2, alpha=0.7)
ax.set_ylabel("softmax mean", color="C0")
ax.tick_params(axis="y", labelcolor="C0")
ax.set_xlabel("input number index")
ax2 = ax.twinx()
ax2.plot(ts, P_std_avg, color="C1", lw=1.2, alpha=0.7)
ax2.set_ylabel("softmax std", color="C1")
ax2.tick_params(axis="y", labelcolor="C1")
ax.axvline(SWITCH_COM, color="red", linestyle="--", lw=1, alpha=0.6)
ax.set_title("(B) Output dynamics (average over seeds)")

# (C) 2D PCA of activations, colored by t — H_layer is already L=14.
H_flat = H_layer.reshape(-1, H_layer.shape[-1])
pca_dyn = PCA(n_components=2, random_state=SEED).fit(H_flat)
H_2d = pca_dyn.transform(H_flat).reshape(N_SEEDS_DYN, N_COM, 2)
ax = fig.add_subplot(2, 2, 3)
cols = cm.viridis(np.arange(N_COM) / N_COM)
for s in range(N_SEEDS_DYN):
    ax.scatter(H_2d[s, :, 0], H_2d[s, :, 1], c=cols, s=3, alpha=0.3, edgecolor="none")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title(f"(C) Layer {LAYER} activations (PCA), colored by $t$")

# (D) trajectory in (mean, std) plane
ax = fig.add_subplot(2, 2, 4)
for s in range(N_SEEDS_DYN):
    ax.plot(P_means[s], P_stds[s], color="gray", alpha=0.1, lw=0.4)
    ax.scatter(P_means[s], P_stds[s], c=cols, s=3, alpha=0.3, edgecolor="none")
ax.set_xlabel("softmax mean")
ax.set_ylabel("softmax std")
ax.set_title("(D) Trajectory in (mean, std) plane")

plt.tight_layout()
plt.savefig(FIGURES / "fig2_dynamics.png", dpi=300, bbox_inches="tight")
maybe_show()

# %% Verification: pre-switch, post-switch, equilibration timescale
print("\n=== Fig 2 verification ===")
print(
    f"  pre-switch  (com t=900-999):    "
    f"μ̂={P_mean_avg[900:1000].mean():.1f},  σ̂={P_std_avg[900:1000].mean():.1f}  "
    f"(target μ=300, σ=100)"
)
print(
    f"  post-switch (com t=1100-1200):  "
    f"μ̂={P_mean_avg[1100:1200].mean():.1f},  σ̂={P_std_avg[1100:1200].mean():.1f}"
)
print(
    f"  late        (com t=1799-1998):  "
    f"μ̂={P_mean_avg[-200:].mean():.1f},  σ̂={P_std_avg[-200:].mean():.1f}  "
    f"(target μ=700, σ=100)"
)

post = N_PER_REGIME
mean_cross = np.argmax(P_mean_avg[post:] > 600)
std_recovered_idx = np.argmax(P_std_avg[post + 50 :] < 120)  # skip immediate spike
print(f"  mean reaches >600 within {mean_cross} positions after switch")
print(f"  std recovers to <120 within {50 + std_recovered_idx} positions after switch")
