"""Stage 01 — reproduces paper Figure 1 (panels B/C/D).

Input (preferred): data/summary/fig1_subsample.npz  (produced by 0a_summarize.py)
Input (fallback):  data/vary_mu.npz + data/vary_sigma.npz  (24 GB raw)
Outputs: figures/fig1b_belief_manifolds.png   — PCA of LAYER hidden states
         figures/fig1c_softmax_inpca.png      — inPCA (Hellinger) of softmax
         figures/fig1d_softmax_marginals.png  — marginal softmax curves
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
    MIN_POS,
    MUS,
    SEED,
    SIGMAS,
    color_norms,
    emp_stats,
    maybe_show,
    panel_pair,
)

# %% Load summary if available, else fall back to the 24 GB raw sweeps
summary_path = DATA / "summary" / "fig1_subsample.npz"
if summary_path.exists():
    print(f"Loading summary: {summary_path}")
    d = np.load(summary_path)
    H_mu_, M_mu_, P_mu_ = d["H_mu"], d["mu"], d["P_mu"]
    H_sig_, S_sig_, P_sig_ = d["H_sig"], d["sigma"], d["P_sig"]
    layer_used = int(d["layer"])
else:
    print(f"No summary at {summary_path} — loading vary_mu + vary_sigma (24 GB)...")
    d_mu = np.load(DATA / "vary_mu.npz")
    H_mu, P_mu, mu_labels, pos_mu = (d_mu["h"], d_mu["p"], d_mu["mu"], d_mu["pos"])
    d_sig = np.load(DATA / "vary_sigma.npz")
    H_sig, P_sig, sig_labels, pos_sig = (
        d_sig["h"],
        d_sig["p"],
        d_sig["sigma"],
        d_sig["pos"],
    )
    m_mu = pos_mu >= MIN_POS
    m_sig = pos_sig >= MIN_POS
    H_mu_, M_mu_, P_mu_ = H_mu[m_mu, LAYER], mu_labels[m_mu], P_mu[m_mu]
    H_sig_, S_sig_, P_sig_ = H_sig[m_sig, LAYER], sig_labels[m_sig], P_sig[m_sig]
    layer_used = LAYER

print(
    f"After filtering t≥{MIN_POS}, layer {layer_used}: "
    f"{H_mu_.shape[0]} μ-samples, {H_sig_.shape[0]} σ-samples"
)

mu_norm, sig_norm = color_norms(M_mu_, S_sig_)

# %% Fig 1B — separate PCA per panel so each manifold gets its own optimal frame
pca_mu = PCA(n_components=3, random_state=SEED).fit(H_mu_)
pca_sig = PCA(n_components=3, random_state=SEED).fit(H_sig_)
panel_pair(
    pca_mu.transform(H_mu_),
    pca_sig.transform(H_sig_),
    mu_norm,
    sig_norm,
    title_mu=f"Layer {layer_used} hidden states\nvarying μ (σ=100)",
    title_sig=f"Layer {layer_used} hidden states\nvarying σ (μ=500)",
    axis_prefix="PC",
    savepath=FIGURES / "fig1b_belief_manifolds.png",
    elev=20,
    azim=235,
)

# %% Fig 1C — inPCA on softmax outputs (Hellinger geometry on the simplex).
# Replace probability vectors p with sqrt(p), center, PCA.
#
# This is equivalent to the authors' classical-MDS implementation
# (original-paper-code/utils/inpca.py, mode= "hellinger") up to a global
# 1/sqrt(2) scale. Their D_ij = 1 - <sqrt(p_i), sqrt(p_j)> is squared Hellinger;
# since ||sqrt(p)||=1, the squared Euclidean distance between sqrt(p) points is
# 2*D_ij, so MDS double-centering yields W = -1/2 J D J = 1/2 * X_c X_c^T — a
# scalar multiple of the centered sqrt(p) Gram, with identical eigenvectors. W
# is PSD here, so no negative-eigenvalue (Minkowski) effects arise for the
# Hellinger metric.
#
# Plain PCA would skip the sqrt() and operate on the raw simplex vectors
# instead.
sqrt_Pmu = np.sqrt(P_mu_)
sqrt_Psig = np.sqrt(P_sig_)
ipca_mu = PCA(n_components=3, random_state=SEED).fit(
    sqrt_Pmu - sqrt_Pmu.mean(0, keepdims=True)
)
ipca_sig = PCA(n_components=3, random_state=SEED).fit(
    sqrt_Psig - sqrt_Psig.mean(0, keepdims=True)
)
panel_pair(
    ipca_mu.transform(sqrt_Pmu - sqrt_Pmu.mean(0, keepdims=True)),
    ipca_sig.transform(sqrt_Psig - sqrt_Psig.mean(0, keepdims=True)),
    mu_norm,
    sig_norm,
    title_mu="Softmax outputs (inPCA)\nvarying μ (σ=100)",
    title_sig="Softmax outputs (inPCA)\nvarying σ (μ=500)",
    axis_prefix="iPC",
    savepath=FIGURES / "fig1c_softmax_inpca.png",
)

# %% Fig 1D — average softmax over 0-999 tokens, one curve per config
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
xs = np.arange(1000)

for mu in MUS:
    mask = M_mu_ == mu
    p_avg = P_mu_[mask].mean(axis=0)
    axes[0].plot(xs, p_avg, color=cm.cool((mu - 300) / 400), lw=1.2, label=f"μ={mu}")
axes[0].set_xlabel("token (integer)")
axes[0].set_ylabel("p(token)")
axes[0].set_title("Softmax over 0-999, varying μ (σ=100)")
axes[0].legend(fontsize=8, ncol=2)

for sigma in SIGMAS:
    mask = S_sig_ == sigma
    p_avg = P_sig_[mask].mean(axis=0)
    color = cm.plasma(
        0.3 + 0.65 * (np.log(sigma) - np.log(20)) / (np.log(200) - np.log(20))
    )
    axes[1].plot(xs, p_avg, color=color, lw=1.2, label=f"σ={sigma}")
axes[1].set_xlabel("token (integer)")
axes[1].set_ylabel("p(token)")
axes[1].set_title("Softmax over 0-999, varying σ (μ=500)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIGURES / "fig1d_softmax_marginals.png", dpi=300, bbox_inches="tight")
maybe_show()

# %% Verification: empirical mean and std of the softmax should track (μ, σ)
print("\n=== Empirical (μ̂, σ̂) of softmax vs target ===")
print("varying μ (σ=100):")
for mu in MUS:
    mask = M_mu_ == mu
    p_avg = P_mu_[mask].mean(axis=0)
    m_, s_ = emp_stats(p_avg)
    print(f"  target (μ={mu:3d}, σ=100)  →  emp (μ̂={m_:6.1f}, σ̂={s_:6.1f})")
print("varying σ (μ=500):")
for sigma in SIGMAS:
    mask = S_sig_ == sigma
    p_avg = P_sig_[mask].mean(axis=0)
    m_, s_ = emp_stats(p_avg)
    print(f"  target (μ=500, σ={sigma:3d})  →  emp (μ̂={m_:6.1f}, σ̂={s_:6.1f})")
