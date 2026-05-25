"""Stage 04 — reproduces paper Figure 4 (field geometry).

Both panels operate on the per-layer LFP Gram matrices K[L] (9 × 9 cosine
similarities of multiclass probe rows) produced by `03_fig3_lfp.py`.

  A — Cumulative variance explained by Gram-matrix eigenvalues per layer.
      Intrinsic dimensionality of the field rises with depth but drops at
      the last layer ("last-layer anomaly", footnote 2 in the paper).
  B — Kernel-PCA embedding of the 9 μ classes at LAYER, using the top 3
      eigenvectors of K weighted by sqrt(λ): each μ_i is placed at
      ( sqrt(λ_1) u_1(μ_i),  sqrt(λ_2) u_2(μ_i),  sqrt(λ_3) u_3(μ_i) ).
      Reveals the dual (field) geometry of the data manifold.

Inputs:  data/lfp_probes__seed{SEED}.npz
Outputs: cache/field_geometry__seed{SEED}_layer{LAYER}.npz  — eigenvalues, embedding
         figures/fig4_field_geometry.png         — 2 panels A/B
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from lib import CACHE, DATA, FIGURES, LAYER, SEED, maybe_show

# %% Load Gram matrices produced by 03_fig3_lfp.py
probes_path = DATA / f"lfp_probes__seed{SEED}.npz"
if not probes_path.exists():
    raise FileNotFoundError(f"Run 03_fig3_lfp.py first to produce {probes_path}")
d = np.load(probes_path)
K_all = d["gram"]  # (n_layers, n_classes, n_classes)
mu_values = d["mu_values"]
n_layers, n_classes = K_all.shape[:2]
print(f"K loaded: shape={K_all.shape}, mu={mu_values.tolist()}")


# %% Per-layer eigendecomposition
def gram_eigh(K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending eigenvalues + eigenvectors of a real-symmetric Gram K."""
    w, V = np.linalg.eigh(K)
    order = np.argsort(w)[::-1]
    return w[order], V[:, order]


eigvals = np.empty((n_layers, n_classes), dtype=np.float32)
eigvecs = np.empty((n_layers, n_classes, n_classes), dtype=np.float32)
for L in range(n_layers):
    w, V = gram_eigh(K_all[L])
    eigvals[L] = w
    eigvecs[L] = V

# Normalize per-layer: cumulative explained variance over positive eigenvalues
pos = np.clip(eigvals, 0, None)
totals = pos.sum(axis=1, keepdims=True)
explained = np.where(totals > 0, pos / np.where(totals > 0, totals, 1.0), 0.0)
cum_explained = explained.cumsum(axis=1)


# %% Kernel-PCA embedding at LAYER
def kernel_pca_embed(K: np.ndarray, dim: int = 3) -> np.ndarray:
    """sqrt(λ_k) u_k(μ_i) for k=1..dim. Returns (n_classes, dim)."""
    w, V = gram_eigh(K)
    w_pos = np.clip(w[:dim], 0, None)
    return V[:, :dim] * np.sqrt(w_pos)[None, :]


embedding = kernel_pca_embed(K_all[LAYER], dim=3)
print(f"\nKernel-PCA embedding at layer {LAYER}: shape={embedding.shape}")
print(f"  eigenvalues at layer {LAYER}: {np.round(eigvals[LAYER], 3).tolist()}")


# %% Plot Fig 4 — 2 panels
fig = plt.figure(figsize=(6, 3))

# (A) cumulative explained variance per layer
ax = fig.add_subplot(1, 2, 1)
ranks = np.arange(1, n_classes + 1)
# Highlight a few layers; faded background for the rest
highlights = {0, 5, 13, 14, 15}
for L in range(n_layers):
    if L in highlights:
        ax.plot(
            ranks,
            cum_explained[L],
            "o-",
            color=cm.viridis(L / (n_layers - 1)),
            lw=1.5,
            label=f"L{L}",
            zorder=3,
        )
ax.set_xlabel("eigenvalue rank")
ax.set_ylabel("cumulative explained variance")
ax.set_title(
    "(A) Cumulative variance per layer\n($n_{\\mathrm{classes}}="
    + str(n_classes)
    + "$)"
)
ax.set_ylim(0, 1.02)
ax.set_xticks(ranks)
ax.legend(fontsize=8, ncol=2, loc="lower right")

# (B) Kernel-PCA embedding at LAYER (3D scatter)
ax = fig.add_subplot(1, 2, 2, projection="3d")
mu_norm = (mu_values.astype(float) - mu_values.min()) / (
    mu_values.max() - mu_values.min()
)
colors = cm.cool(mu_norm)
ax.scatter(
    embedding[:, 0],
    embedding[:, 1],
    embedding[:, 2],
    c=colors,
    s=80,
    edgecolor="black",
    linewidth=0.5,
)
# Connect successive μ classes to make the field curve visible
ax.plot(
    embedding[:, 0],
    embedding[:, 1],
    embedding[:, 2],
    color="gray",
    lw=0.7,
    alpha=0.6,
    zorder=1,
)
for i, mu in enumerate(mu_values):
    ax.text(
        embedding[i, 0],
        embedding[i, 1],
        embedding[i, 2] + 0.02,
        str(int(mu)),
        fontsize=7,
        ha="center",
    )
ax.set_xlabel("$\\mathrm{sqrt}(λ_1) \\cdot u_1$")
ax.set_ylabel("$\\mathrm{sqrt}(λ_2) \\cdot u_2$")
ax.set_zlabel("$\\mathrm{sqrt}(λ_3) \\cdot u_3$")
ax.set_title(f"(B) Kernel-PCA embedding at layer {LAYER}")
ax.view_init(elev=22, azim=-65)

plt.savefig(FIGURES / "fig4_field_geometry.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Save raw data
out_path = CACHE / f"field_geometry__seed{SEED}_layer{LAYER}.npz"
if not out_path.exists():
    np.savez(
        out_path,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        cumulative_explained=cum_explained,
        embedding_layer=embedding,
        layer=np.int64(LAYER),
        mu_values=mu_values,
        seed=np.int64(SEED),
    )
    print(f"Saved: {out_path}")


# %% Verification
print("\n=== Fig 4 verification ===")
print("  top-3 cumulative explained variance per layer:")
for L in range(n_layers):
    print(
        f"    L{L:2d}: λ_1={eigvals[L, 0]:.3f}  "
        f"cum1={cum_explained[L, 0]:.3f}  "
        f"cum3={cum_explained[L, 2]:.3f}  "
        f"cum5={cum_explained[L, 4]:.3f}"
    )
intrinsic_dim = (cum_explained < 0.9).sum(axis=1) + 1  # # of eigvals to reach 90%
print("\n  approx intrinsic dim (rank to reach 90% variance):")
for L in range(n_layers):
    print(f"    L{L:2d}: {int(intrinsic_dim[L])}")
