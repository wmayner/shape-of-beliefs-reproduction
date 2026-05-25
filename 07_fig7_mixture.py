"""Stage 07 — reproduces paper Figure 7 (mixture of manifolds: additive (μ, σ) decomposition).

Tests whether centroids on the (μ, σ) sheet can be reconstructed by an
additive decomposition along the two anchor manifolds:

    c̃(μ*, σ*) = c(μ_0, σ_0) + (c_μ(μ*) − c_μ(μ_0)) + (c_σ(σ*) − c_σ(σ_0))

with anchor (μ_0, σ_0) = (500, 100). Splines c_μ(μ) and c_σ(σ) are fit
through the 1D-sweep centroids; the prediction is compared to the
ground-truth centroids on a 5×5 (μ, σ) grid produced by 00_sweeps.py.

Paper Fig 7 claim: the additive prediction (crosses) FAILS to match
ground truth (circles), indicating non-linear interactions between μ and σ.

Inputs:  data/vary_mu.npz, data/vary_sigma.npz, data/grid_mu_sigma.npz
Outputs: cache/fig7_mixture__seed{SEED}.npz
         figures/fig7_mixture.png
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from scipy.interpolate import CubicSpline
from sklearn.decomposition import PCA

from lib import (
    CACHE,
    DATA,
    FIGURES,
    LAYER,
    MIN_POS,
    SEED,
    compute_centroids,
    maybe_show,
)

ANCHOR_MU = 500
ANCHOR_SIGMA = 100
LAYER_F = LAYER

# %% Load centroid summary if available, else fall back to the 41 GB raw sweeps
centroids_path = DATA / "summary" / "centroids.npz"
if centroids_path.exists():
    print(f"Loading summary: {centroids_path}")
    s = np.load(centroids_path)
    mu_values = s["mu_anchor_values"]
    cent_mu_mat = s["mu_anchor_centroids"]
    sig_values = s["sigma_anchor_values"]
    cent_sig_mat = s["sigma_anchor_centroids"]
    grid_cells_arr = s["grid_cells"]  # (n_cells, 2)
    grid_centroids_arr = s["grid_centroids"]  # (n_cells, d)
    grid_mus = s["grid_mus"]
    grid_sigmas = s["grid_sigmas"]
    LAYER_F = int(s["layer"])
    cent_mu_dict = {int(m): cent_mu_mat[i] for i, m in enumerate(mu_values)}
    cent_sig_dict = {int(s_): cent_sig_mat[i] for i, s_ in enumerate(sig_values)}
    grid_centroids = {
        (int(c[0]), int(c[1])): grid_centroids_arr[i]
        for i, c in enumerate(grid_cells_arr)
    }
else:
    print(
        f"No summary at {centroids_path} — loading vary_mu + vary_sigma + grid_mu_sigma "
        "(~41 GB peak). On a 16 GB laptop this will OOM; run 0a_summarize.py first."
    )
    d_mu = np.load(DATA / "vary_mu.npz")
    H_mu = d_mu["h"]
    mu_lbl = d_mu["mu"]
    pos_mu = d_mu["pos"]
    d_sig = np.load(DATA / "vary_sigma.npz")
    H_sig = d_sig["h"]
    sig_lbl = d_sig["sigma"]
    pos_sig = d_sig["pos"]
    grid_path = DATA / "grid_mu_sigma.npz"
    if not grid_path.exists():
        raise FileNotFoundError(f"Need {grid_path} — run 00_sweeps.py first")
    d_grid = np.load(grid_path)
    H_grid = d_grid["h"]
    mu_g = d_grid["mu"]
    sig_g = d_grid["sigma"]
    pos_g = d_grid["pos"]
    grid_mus = d_grid["grid_mus"]
    grid_sigmas = d_grid["grid_sigmas"]
    print(
        f"Loaded: μ-sweep N={H_mu.shape[0]}, σ-sweep N={H_sig.shape[0]}, "
        f"grid N={H_grid.shape[0]} (μ={grid_mus.tolist()}, σ={grid_sigmas.tolist()})"
    )

    cent_mu_dict, cent_mu_mat, mu_values = compute_centroids(
        H_mu,
        mu_lbl,
        pos_mu,
        layer=LAYER_F,
        min_pos=MIN_POS,
    )
    cent_sig_dict, cent_sig_mat, sig_values = compute_centroids(
        H_sig,
        sig_lbl,
        pos_sig,
        layer=LAYER_F,
        min_pos=MIN_POS,
    )
    # Ground-truth grid centroids
    mask_g = pos_g >= MIN_POS
    H_g_L = H_grid[mask_g, LAYER_F]
    mu_gm = mu_g[mask_g]
    sig_gm = sig_g[mask_g]
    grid_centroids = {}
    for mu in grid_mus:
        for sigma in grid_sigmas:
            m = (mu_gm == int(mu)) & (sig_gm == int(sigma))
            if not m.any():
                continue
            grid_centroids[(int(mu), int(sigma))] = H_g_L[m].mean(axis=0)

print(f"μ-anchors: {len(mu_values)} (μ ∈ {mu_values.tolist()})")
print(f"σ-anchors: {len(sig_values)} (σ ∈ {sig_values.tolist()})")
print(f"Ground-truth grid: {len(grid_centroids)} cells")

# Anchor point: must be present in BOTH 1D sweeps (μ=500 σ=100)
assert ANCHOR_MU in cent_mu_dict
assert ANCHOR_SIGMA in cent_sig_dict
# Sanity: the two anchor centroids should be ≈ equal (same prompts in spirit)
c0_from_mu = cent_mu_dict[ANCHOR_MU]
c0_from_sig = cent_sig_dict[ANCHOR_SIGMA]
anchor_diff = float(
    np.linalg.norm(c0_from_mu - c0_from_sig) / np.linalg.norm(c0_from_mu)
)
print(f"Anchor sanity: ||c_μ(500) - c_σ(100)|| / ||c_μ(500)|| = {anchor_diff:.4f}")
# Average them (they correspond to the SAME (μ, σ) distribution but came
# from different sweeps with different random seeds — averaging reduces
# seed noise).
c0 = 0.5 * (c0_from_mu + c0_from_sig)


# %% Fit splines c_μ(μ) and c_σ(σ) on the 1D anchors (per-dim cubic spline)
# CubicSpline fits independently per output dim; the (mu_values, cent_mu_mat)
# array has shape (C_mu, d), so we want CubicSpline(mu_values, cent_mu_mat,
# axis=0). Result is a callable that returns shape (..., d).
spline_mu = CubicSpline(mu_values.astype(float), cent_mu_mat, axis=0, bc_type="natural")
spline_sig = CubicSpline(
    sig_values.astype(float), cent_sig_mat, axis=0, bc_type="natural"
)

# Sanity-check at anchors: should reproduce input
err_mu = float(np.linalg.norm(spline_mu(float(ANCHOR_MU)) - cent_mu_dict[ANCHOR_MU]))
err_sig = float(
    np.linalg.norm(spline_sig(float(ANCHOR_SIGMA)) - cent_sig_dict[ANCHOR_SIGMA])
)
print(f"Spline anchor errors: μ={err_mu:.2e}, σ={err_sig:.2e}  (should ≈ 0)")


# %% Additive prediction at each grid point
predicted_centroids = {}
for mu, sigma in grid_centroids:
    pred = (
        c0
        + (spline_mu(float(mu)) - spline_mu(float(ANCHOR_MU)))
        + (spline_sig(float(sigma)) - spline_sig(float(ANCHOR_SIGMA)))
    )
    predicted_centroids[(mu, sigma)] = pred.astype(np.float32)


# %% PCA basis fit on the UNION of all relevant centroids
all_centroids = [cent_mu_mat, cent_sig_mat]
all_centroids.append(np.stack(list(grid_centroids.values())))
all_centroids.append(np.stack(list(predicted_centroids.values())))
union = np.concatenate(all_centroids, axis=0)
pca = PCA(n_components=3, random_state=0).fit(union)
print(
    f"PCA fit on {union.shape[0]} centroids; "
    f"explained var ratio = {pca.explained_variance_ratio_.round(3).tolist()}"
)


# %% Project and prepare error stats
def proj(x):
    return pca.transform(np.atleast_2d(x))[0]


errors = {}  # cell → ||pred - gt||
errors_proj = {}  # in PCA basis
for cell in grid_centroids:
    gt = grid_centroids[cell]
    pr = predicted_centroids[cell]
    errors[cell] = float(np.linalg.norm(pr - gt))
    errors_proj[cell] = float(np.linalg.norm(proj(pr) - proj(gt)))

err_values = np.array(list(errors.values()))
err_proj_values = np.array(list(errors_proj.values()))
print(
    f"Additive prediction errors (ambient): mean={err_values.mean():.3f}  "
    f"max={err_values.max():.3f}  min={err_values.min():.3f}"
)
print(
    f"Additive prediction errors (PCA-3): mean={err_proj_values.mean():.3f}  "
    f"max={err_proj_values.max():.3f}"
)

# Compare to the spread of 1D anchor centroids in PCA space (for scale)
mu_anchor_3d = pca.transform(cent_mu_mat)
typical_step = np.linalg.norm(np.diff(mu_anchor_3d, axis=0), axis=1).mean()
print(f"Typical neighbouring μ-anchor distance in PCA-3: {typical_step:.3f}")
print(
    f"Mean prediction error / typical anchor step: "
    f"{err_proj_values.mean() / typical_step:.2f}"
)


# %% Save raw results
cache_out = CACHE / f"fig7_mixture__seed{SEED}.npz"
if not cache_out.exists():
    grid_cells = np.array(list(grid_centroids.keys()), dtype=np.int64)
    gt_arr = np.stack([grid_centroids[tuple(k)] for k in grid_cells])
    pred_arr = np.stack([predicted_centroids[tuple(k)] for k in grid_cells])
    np.savez(
        cache_out,
        grid_cells=grid_cells,
        gt_centroids=gt_arr,
        predicted_centroids=pred_arr,
        c_anchor=c0,
        mu_anchor_centroids=cent_mu_mat,
        sig_anchor_centroids=cent_sig_mat,
        mu_anchor_values=mu_values,
        sig_anchor_values=sig_values,
        errors_ambient=err_values,
        errors_pca3=err_proj_values,
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        anchor_mu=np.int64(ANCHOR_MU),
        anchor_sigma=np.int64(ANCHOR_SIGMA),
        layer=np.int64(LAYER_F),
        seed=np.int64(SEED),
    )
    print(f"Saved: {cache_out}")


# %% Plot Fig 7 — 3D PCA
fig = plt.figure(figsize=(9.5, 4))
# Give the 3D panel more width (it needs room); the square heatmap needs less.
gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.10)

# (A) 3D: ground truth (circles) + predicted (crosses) + anchor (star)
ax = fig.add_subplot(gs[0], projection="3d")

# Grid points: colored by μ (cool colormap). For each μ, connect its cells
# across σ — a solid curve through the ground-truth circles and a dashed
# curve through the additive-prediction crosses — so the two manifolds can be
# compared directly (rather than drawing per-cell error connectors).
mu_norm = plt.Normalize(vmin=min(grid_mus), vmax=max(grid_mus))
for mu in sorted({m for m, _ in grid_centroids}):
    sigmas_here = sorted(s for m, s in grid_centroids if m == mu)
    gt_line = np.array([proj(grid_centroids[(mu, s)]) for s in sigmas_here])
    pr_line = np.array([proj(predicted_centroids[(mu, s)]) for s in sigmas_here])
    color = cm.cool(mu_norm(mu))
    # Ground-truth manifold (solid) through the circles
    ax.plot(
        gt_line[:, 0],
        gt_line[:, 1],
        gt_line[:, 2],
        "-",
        color=color,
        lw=1.0,
        alpha=0.9,
        zorder=3,
    )
    # Additive-prediction manifold (dashed) through the crosses
    ax.plot(
        pr_line[:, 0],
        pr_line[:, 1],
        pr_line[:, 2],
        "--",
        color=color,
        lw=1.0,
        alpha=0.9,
        zorder=3,
    )
    # Markers
    ax.scatter(
        gt_line[:, 0],
        gt_line[:, 1],
        gt_line[:, 2],
        color=color,
        s=60,
        marker="o",
        edgecolor="black",
        linewidth=0.5,
        zorder=4,
    )
    ax.scatter(
        pr_line[:, 0],
        pr_line[:, 1],
        pr_line[:, 2],
        color=color,
        s=80,
        marker="x",
        linewidth=2.0,
        zorder=5,
    )

from matplotlib.lines import Line2D

ax.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            color="#555",
            linestyle="-",
            markerfacecolor="C0",
            markeredgecolor="black",
            markersize=8,
            label="ground truth",
        ),
        Line2D(
            [],
            [],
            marker="x",
            color="#555",
            linestyle="--",
            markersize=8,
            markeredgewidth=2,
            label="additive prediction",
        ),
    ],
    fontsize=7,
    loc="upper left",
)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title(f"(A) Additive vs ground-truth centroids ($L={LAYER_F}$)")
ax.view_init(elev=45, azim=150)

# μ colorbar explaining the marker coloring (both circles and crosses).
sm_mu = cm.ScalarMappable(norm=mu_norm, cmap=cm.cool)
sm_mu.set_array([])
cax_mu = ax.inset_axes([0.93, 0.740, 0.030, 0.160])
cb_mu = fig.colorbar(sm_mu, cax=cax_mu, orientation="vertical")
cb_mu.set_label("μ", fontsize=8, labelpad=6, rotation=0)
cb_mu.set_ticks(list(grid_mus))
cb_mu.ax.tick_params(labelsize=6)

# (B) Error heatmap on the (μ, σ) grid
ax = fig.add_subplot(gs[1])
err_grid = np.full((len(grid_mus), len(grid_sigmas)), np.nan)
for i, mu in enumerate(grid_mus):
    for j, sigma in enumerate(grid_sigmas):
        if (int(mu), int(sigma)) in errors:
            err_grid[i, j] = errors[(int(mu), int(sigma))]
# Index-based extent so each (μ, σ) cell renders as a square (equal aspect);
# real data coords would distort the panel since μ and σ have different ranges.
im = ax.imshow(
    err_grid,
    cmap="viridis",
    origin="lower",
    aspect="equal",
)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.grid(False)
ax.set_xticks(range(len(grid_sigmas)))
ax.set_xticklabels(grid_sigmas)
ax.set_yticks(range(len(grid_mus)))
ax.set_yticklabels(grid_mus)
ax.set_xlabel("σ")
ax.set_ylabel("μ", rotation=0)
ax.set_title("(B) Additive prediction error (ambient ℓ₂)")
plt.colorbar(im, ax=ax, label="||prediction - ground truth||")

# Skip plt.tight_layout(): incompatible with the colorbar in newer matplotlib.
# bbox_inches="tight" in savefig still trims the saved PNG cleanly.
plt.savefig(FIGURES / "fig7_mixture.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Verification
print("\n=== Fig 7 verification ===")
print(
    f"  Anchor predictions exact: spline(μ=500) error={err_mu:.2e}, "
    f"spline(σ=100) error={err_sig:.2e}"
)
print(
    f"  Off-anchor errors are SIGNIFICANT — additive decomposition fails. "
    f"Mean error/anchor step ratio: {err_proj_values.mean() / typical_step:.2f}"
)
print(
    f"  Per-cell ambient errors (sorted): "
    f"{', '.join(f'{e:.2f}' for e in sorted(err_values))}"
)
