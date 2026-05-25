"""Stage 08 — extension beyond paper: per-layer decodability of (μ, σ).

The paper analyzes layer 14. With all-layer activations now cached, we ask
whether layer 14 is uniquely informative or just one of several late layers
where (μ, σ) is linearly decodable.

Per-layer metrics:
  - top-3 PCA explained-variance ratio  (manifold compactness)
  - 5-fold CV Ridge r² for μ ~ H[layer]   (μ-sweep)
  - 5-fold CV Ridge r² for log σ ~ H[layer] (σ-sweep)

Inputs:  data/vary_mu.npz, data/vary_sigma.npz
Outputs: cache/layer_sweep.npz   — per-layer metric arrays
         figures/ext_layers.png  — 3-panel figure
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import CACHE, DATA, FIGURES, LAYER, MIN_POS, SEED, maybe_show

# %% Per-layer metrics (cached). Check cache BEFORE the 24 GB data load —
# the figure only needs the per-layer summary arrays.
cache_path = CACHE / "layer_sweep.npz"

if cache_path.exists():
    print(f"Loading cache: {cache_path}")
    d = np.load(cache_path)
    var_mu, var_sig = d["var_mu"], d["var_sig"]
    r2_mu, r2_sig = d["r2_mu"], d["r2_sig"]
    r2_mu_pca3, r2_sig_pca3 = d["r2_mu_pca3"], d["r2_sig_pca3"]
    n_layers = len(var_mu)
else:
    # Cache miss → load the 24 GB of activations and compute.
    print(f"No cache at {cache_path} — loading vary_mu + vary_sigma (24 GB)...")
    d_mu = np.load(DATA / "vary_mu.npz")
    H_mu, mu_labels, pos_mu, seed_mu = (
        d_mu["h"],
        d_mu["mu"],
        d_mu["pos"],
        d_mu["seed"],
    )
    d_sig = np.load(DATA / "vary_sigma.npz")
    H_sig, sig_labels, pos_sig, seed_sig = (
        d_sig["h"],
        d_sig["sigma"],
        d_sig["pos"],
        d_sig["seed"],
    )

    m_mu = pos_mu >= MIN_POS
    m_sig = pos_sig >= MIN_POS
    H_mu_ = H_mu[m_mu]  # (N_mu, n_layers, d)
    M_mu_ = mu_labels[m_mu].astype(np.float32)
    H_sig_ = H_sig[m_sig]  # (N_sig, n_layers, d)
    log_S_ = np.log(sig_labels[m_sig].astype(np.float32))

    # Group-CV groups: one group per (config, seed) pair. Without this,
    # positions from the same sequence land in both train and test folds —
    # adjacent positions share near-identical hidden states, so Ridge
    # memorizes a (config, seed) fingerprint and predicts held-out positions
    # trivially. We saw r² ≈ 0.998 at every layer, including layer 0,
    # confirming the leak.
    groups_mu = M_mu_.astype(np.int64) * 100 + seed_mu[m_mu]
    groups_sig = sig_labels[m_sig].astype(np.int64) * 100 + seed_sig[m_sig]

    n_layers = H_mu_.shape[1]
    print(
        f"n_layers={n_layers}, μ-samples={H_mu_.shape[0]}, σ-samples={H_sig_.shape[0]}"
    )

    def top3_var_ratio(X: np.ndarray) -> float:
        return float(
            PCA(n_components=3, random_state=SEED)
            .fit(X)
            .explained_variance_ratio_.sum()
        )

    def cv_r2(
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        *,
        alpha: float = 1.0,
        k: int = 5,
    ) -> float:
        pipe = make_pipeline(StandardScaler(with_mean=True), Ridge(alpha=alpha))
        cv = GroupKFold(n_splits=k)
        return float(
            cross_val_score(pipe, X, y, groups=groups, cv=cv, scoring="r2").mean()
        )

    def cv_r2_topk(
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        *,
        n_components: int = 3,
        alpha: float = 1.0,
        k: int = 5,
    ) -> float:
        # Decode from only the top-K PCs: tests whether the *dominant*
        # geometry encodes the belief, not just whether some linear
        # projection of all 2048 dims does (over-parameterized → saturates 1.0).
        pipe = make_pipeline(
            StandardScaler(with_mean=True),
            PCA(n_components=n_components, random_state=SEED),
            Ridge(alpha=alpha),
        )
        cv = GroupKFold(n_splits=k)
        return float(
            cross_val_score(pipe, X, y, groups=groups, cv=cv, scoring="r2").mean()
        )

    var_mu = np.empty(n_layers)
    var_sig = np.empty(n_layers)
    r2_mu = np.empty(n_layers)
    r2_sig = np.empty(n_layers)
    r2_mu_pca3 = np.empty(n_layers)
    r2_sig_pca3 = np.empty(n_layers)
    for L in range(n_layers):
        var_mu[L] = top3_var_ratio(H_mu_[:, L])
        var_sig[L] = top3_var_ratio(H_sig_[:, L])
        r2_mu[L] = cv_r2(H_mu_[:, L], M_mu_, groups_mu)
        r2_sig[L] = cv_r2(H_sig_[:, L], log_S_, groups_sig)
        r2_mu_pca3[L] = cv_r2_topk(H_mu_[:, L], M_mu_, groups_mu, n_components=3)
        r2_sig_pca3[L] = cv_r2_topk(H_sig_[:, L], log_S_, groups_sig, n_components=3)
        print(
            f"  layer {L:2d}:  var_mu={var_mu[L]:.3f}  var_sig={var_sig[L]:.3f}  "
            f"r²(μ)={r2_mu[L]:+.3f}/{r2_mu_pca3[L]:+.3f}  "
            f"r²(logσ)={r2_sig[L]:+.3f}/{r2_sig_pca3[L]:+.3f}"
        )
    np.savez(
        cache_path,
        var_mu=var_mu,
        var_sig=var_sig,
        r2_mu=r2_mu,
        r2_sig=r2_sig,
        r2_mu_pca3=r2_mu_pca3,
        r2_sig_pca3=r2_sig_pca3,
    )
    print(f"Saved: {cache_path}")

# %% Plot — 3 panels
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
xs = np.arange(n_layers)

axes[0].plot(xs, var_mu, "o-", label="μ-sweep", color="C0")
axes[0].plot(xs, var_sig, "s-", label="σ-sweep", color="C4")
axes[0].axvline(LAYER, color="red", ls="--", alpha=0.5, label=f"layer {LAYER} (paper)")
axes[0].set_xlabel("layer")
axes[0].set_ylabel("top-3 PCA explained var ratio")
axes[0].set_title("A — manifold compactness")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 1)

axes[1].plot(xs, r2_mu, "o-", color="C0", label="full-dim Ridge")
axes[1].plot(xs, r2_mu_pca3, "o--", color="C0", alpha=0.6, label="top-3 PCs only")
axes[1].axvline(LAYER, color="red", ls="--", alpha=0.5)
axes[1].set_xlabel("layer")
axes[1].set_ylabel("CV r² (group K-fold)")
axes[1].set_title("B — μ decodability  (μ-sweep)")
axes[1].set_ylim(-0.05, 1.05)
axes[1].axhline(0, color="gray", lw=0.5)
axes[1].legend(fontsize=8, loc="lower right")

axes[2].plot(xs, r2_sig, "s-", color="C4", label="full-dim Ridge")
axes[2].plot(xs, r2_sig_pca3, "s--", color="C4", alpha=0.6, label="top-3 PCs only")
axes[2].axvline(LAYER, color="red", ls="--", alpha=0.5)
axes[2].set_xlabel("layer")
axes[2].set_ylabel("CV r² (group K-fold)")
axes[2].set_title("C — log σ decodability  (σ-sweep)")
axes[2].set_ylim(-0.05, 1.05)
axes[2].axhline(0, color="gray", lw=0.5)
axes[2].legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.savefig(FIGURES / "ext_layers.png", dpi=300, bbox_inches="tight")
maybe_show()

# %% Verification
print("\n=== Layer sweep summary (top-3 PC decoder) ===")
print(
    f"  Best layer for μ      (top-3 PCs): {int(np.argmax(r2_mu_pca3)):2d}  "
    f"(r²={r2_mu_pca3.max():.3f})"
)
print(
    f"  Best layer for log σ  (top-3 PCs): {int(np.argmax(r2_sig_pca3)):2d}  "
    f"(r²={r2_sig_pca3.max():.3f})"
)
print(
    f"  Layer 14 (paper):  "
    f"r²(μ) full={r2_mu[LAYER]:.3f}  top3={r2_mu_pca3[LAYER]:.3f}    "
    f"r²(logσ) full={r2_sig[LAYER]:.3f}  top3={r2_sig_pca3[LAYER]:.3f}"
)
