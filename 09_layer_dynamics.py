"""Stage 09 — extension beyond paper: layer-resolved belief dynamics.

Train a per-layer Ridge decoder on the static sweeps, then read off the
implied (μ̂, σ̂) belief trajectory at every layer during the mid-sequence
distribution switch. Tests *which* layers update first/last after the
switch. The paper's Fig 2 (μ̂, σ̂) trajectory is the model's final-layer
belief; here we extract a per-layer belief by linearly decoding from each
layer's hidden state.

Inputs:  data/vary_mu.npz, data/vary_sigma.npz, data/dynamics.npz
Outputs: cache/layer_dynamics.npz   — (μ̂, σ̂) layer × seed × t arrays
         figures/ext_layer_dynamics.png  — 4-panel: heatmaps + trajectories
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib import (
    CACHE,
    DATA,
    FIGURES,
    LAYER,
    MIN_POS,
    N_PER_REGIME,
    SWITCH,
    emp_stats,
    maybe_show,
)


# %% Train per-layer decoders and predict on dynamics activations
def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    pipe = make_pipeline(StandardScaler(with_mean=True), Ridge(alpha=alpha))
    pipe.fit(X, y)
    return pipe


# Check the per-layer-dynamics cache BEFORE the 27 GB data load — the plot
# only needs (mu_pred, sig_pred) and the small P_dyn array.
cache_path = CACHE / "layer_dynamics.npz"

if cache_path.exists():
    print(f"Loading cache: {cache_path}")
    d = np.load(cache_path)
    mu_pred = d["mu_pred"]
    sig_pred = d["sig_pred"]
    n_layers, n_seeds, n_t = mu_pred.shape

    # Final-layer softmax belief reference. The dynamics softmax P_dyn lives
    # in the shipped summary (fig2_dynamics.npz); fall back to the full
    # dynamics.npz only if the summary isn't present.
    fig2_summary = DATA / "summary" / "fig2_dynamics.npz"
    P_dyn = (
        np.load(fig2_summary)["P_dyn"]
        if fig2_summary.exists()
        else np.load(DATA / "dynamics.npz")["p"]
    )
else:
    # Cache miss → load the 27 GB of activations and compute.
    print(
        f"No cache at {cache_path} — loading "
        "vary_mu + vary_sigma + dynamics (~27 GB)..."
    )
    d_mu = np.load(DATA / "vary_mu.npz")
    H_mu, mu_labels, pos_mu = d_mu["h"], d_mu["mu"], d_mu["pos"]
    d_sig = np.load(DATA / "vary_sigma.npz")
    H_sig, sig_labels, pos_sig = d_sig["h"], d_sig["sigma"], d_sig["pos"]
    d_dyn = np.load(DATA / "dynamics.npz")
    H_dyn, P_dyn = d_dyn["h"], d_dyn["p"]

    m_mu = pos_mu >= MIN_POS
    m_sig = pos_sig >= MIN_POS
    H_mu_ = H_mu[m_mu]
    M_mu_ = mu_labels[m_mu].astype(np.float32)
    H_sig_ = H_sig[m_sig]
    log_S_ = np.log(sig_labels[m_sig].astype(np.float32))

    n_layers = H_mu_.shape[1]
    n_seeds, n_t, _, d_model = H_dyn.shape
    print(
        f"layers={n_layers}, dynamics: seeds={n_seeds}, t={n_t}, d={d_model}, "
        f"μ-train={H_mu_.shape[0]}, σ-train={H_sig_.shape[0]}"
    )

    mu_pred = np.empty((n_layers, n_seeds, n_t), dtype=np.float32)
    sig_pred = np.empty((n_layers, n_seeds, n_t), dtype=np.float32)
    for L in range(n_layers):
        dec_mu = fit_ridge(H_mu_[:, L], M_mu_)
        dec_logsig = fit_ridge(H_sig_[:, L], log_S_)
        for s in range(n_seeds):
            mu_pred[L, s] = dec_mu.predict(H_dyn[s, :, L, :])
            sig_pred[L, s] = np.exp(dec_logsig.predict(H_dyn[s, :, L, :]))
        print(f"  layer {L:2d} decoded")
    np.savez(cache_path, mu_pred=mu_pred, sig_pred=sig_pred)
    print(f"Saved: {cache_path}")

# Seed-averaged trajectories
mu_avg = mu_pred.mean(axis=1)  # (L, T)
sig_avg = sig_pred.mean(axis=1)

# Final-layer softmax belief (Fig 2 reference)
P_means, P_stds = emp_stats(P_dyn)
P_mean_avg = P_means.mean(0)
P_std_avg = P_stds.mean(0)

# %% Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
ts = np.arange(n_t)

# (A) μ̂ heatmap (layer × time)
ax = axes[0, 0]
im = ax.imshow(
    mu_avg,
    aspect="auto",
    origin="lower",
    cmap="viridis",
    extent=[0, n_t, -0.5, n_layers - 0.5],
    vmin=SWITCH[0] - 50,
    vmax=SWITCH[2] + 50,
)
ax.axvline(N_PER_REGIME, color="red", ls="--", lw=1)
ax.set_xlabel("com2num position t")
ax.set_ylabel("layer")
ax.set_title(f"A — μ̂ per layer  (Ridge decoder, switch at t={N_PER_REGIME})")
plt.colorbar(im, ax=ax, label="μ̂")

# (B) σ̂ heatmap (layer × time)
ax = axes[0, 1]
im = ax.imshow(
    sig_avg,
    aspect="auto",
    origin="lower",
    cmap="plasma",
    extent=[0, n_t, -0.5, n_layers - 0.5],
    vmin=0,
    vmax=300,
)
ax.axvline(N_PER_REGIME, color="red", ls="--", lw=1)
ax.set_xlabel("com2num position t")
ax.set_ylabel("layer")
ax.set_title("B — σ̂ per layer")
plt.colorbar(im, ax=ax, label="σ̂")

# (C) μ̂ trajectory for select layers vs softmax-final
ax = axes[1, 0]
select = [0, 4, 8, 12, 14, 15]
for L in select:
    color = cm.viridis(L / (n_layers - 1))
    ax.plot(ts, mu_avg[L], color=color, lw=1.0, label=f"L{L}")
ax.plot(ts, P_mean_avg, color="black", lw=1.5, ls="--", label="softmax (final)")
ax.axvline(N_PER_REGIME, color="red", ls="--", lw=1, alpha=0.6)
ax.axhline(SWITCH[0], color="gray", lw=0.5)
ax.axhline(SWITCH[2], color="gray", lw=0.5)
ax.set_xlabel("com2num position t")
ax.set_ylabel("μ̂")
ax.set_title("C — μ̂ trajectory: select layers vs final-softmax")
ax.legend(fontsize=7, ncol=4)

# (D) Equilibration time per layer (positions for μ̂ to cross midpoint)
ax = axes[1, 1]
midpoint = (SWITCH[0] + SWITCH[2]) / 2  # 500
post = N_PER_REGIME
equilibrium_t = np.full(n_layers, np.nan)
for L in range(n_layers):
    after = mu_avg[L, post:] > midpoint
    if after.any():
        equilibrium_t[L] = int(np.argmax(after))
softmax_eq = int(np.argmax(P_mean_avg[post:] > midpoint))

ax.plot(np.arange(n_layers), equilibrium_t, "o-", color="C2", label="layer decoder")
ax.axhline(
    softmax_eq, color="black", ls="--", lw=1, label=f"softmax-final ({softmax_eq})"
)
ax.axvline(LAYER, color="red", ls="--", alpha=0.5, label=f"layer {LAYER} (paper)")
ax.set_xlabel("layer")
ax.set_ylabel(f"positions until μ̂ > {midpoint:.0f}")
ax.set_title("D — equilibration time per layer")
ax.legend(fontsize=8)

plt.savefig(FIGURES / "ext_layer_dynamics.png", dpi=300, bbox_inches="tight")
maybe_show()

# %% Verification
print("\n=== Layer-resolved dynamics summary ===")
print(
    f"  softmax-final equilibration: {softmax_eq} positions  "
    f"(target μ pre={SWITCH[0]}, post={SWITCH[2]})"
)
for L in range(n_layers):
    pre = mu_avg[L, 900:1000].mean()
    late = mu_avg[L, -100:].mean()
    sigpre = sig_avg[L, 900:1000].mean()
    siglate = sig_avg[L, -100:].mean()
    eq = equilibrium_t[L]
    eqs = f"{eq:3.0f}" if np.isfinite(eq) else "  -"
    print(
        f"  L{L:2d}:  μ̂ pre={pre:6.1f} late={late:6.1f}    "
        f"σ̂ pre={sigpre:6.1f} late={siglate:6.1f}    eq={eqs}"
    )
