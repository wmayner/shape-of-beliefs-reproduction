"""Stage 06 — paper Figure 6 (field-aware steering via Linear Field Probes).

Reproduces paper Fig 6: kernel-interpolated dual probe direction with a
calibrated magnitude multiplier produces σ-preservation across the
m300→m500 mean range, while the linear baseline arcs through high σ.

Method (paper App D.3 method 3 — kernel interpolation — plus magnitude
calibration to match the residual-stream regime of Fig 5):

  • Load multiclass LFP probes from data/lfp_probes__seed0.npz at L=15
    (trained per 03_fig3_lfp.py). Take probe-weight matrix W ∈ R^{9×d}.

  • Center across classes and unit-normalize rows (App D.3 convention):
        W_c = W − mean(W, axis=0)
        W_n = W_c / ||W_c||_row

  • Form Gram K = W_n W_nᵀ ∈ R^{9×9}. K is rank-8 (centering removes one
    direction), so use pseudoinverse.

  • Kernel interpolation: for interpolation parameter t ∈ [0, 1] with
    u = t·(C−1), bracket i = ⌊u⌋, fraction f = u − i:
        k(μ) = (1−f) · K[:, i] + f · K[:, i+1]
        a(μ) = K_pinv · k(μ)
        w̃(μ) = W_nᵀ · a(μ)
    At training points (t = k/8), w̃ equals the k-th training probe
    exactly. Between training points, smooth interpolation in
    kernel-feature space.

  • Notation: the combined steering scalar α factors as α = t · κ, where
    t ∈ [0, 1] is the interpolation parameter (path progress along the
    field) and κ is the magnitude scale. The paper's Fig 6 colorbar is α
    (range [-5, 15]); here we sweep t and fix κ for clarity.

  • Magnitude calibration. The natural ||w̃(t=1) − w_n[300]|| in
    centered+unit-normed dual space is ~1.5 — too small to perturb the
    residual stream meaningfully. Apply
        KAPPA = 29   # so KAPPA × 1.5 ≈ 43.5 ≈ ||c_700 − c_300|| in primal
    bringing the dual displacement into the residual-stream magnitude
    regime of activation centroids at the same μ separation.

  • Two schemes share the t grid:
      linear (diamonds): direction = κ · (w_n[700] − w_n[300])
      spline (squares):  direction(t) = κ · (w̃(t) − w_n[300])
      steered = x + t · direction       (since direction includes κ,
                                         this is equivalently x + α · unit_dir)
    Both converge at t=1 since w̃(1) = w_n[700].

The result: spline holds σ at ~100–117 across the mean range 328 → 469
while linear at the same t arcs through σ=145–196. Past mean=500 the
spline σ also climbs (paper caption: "at least in a certain regime
between 300 and 500").

Inputs:  data/lfp_probes__seed0.npz, data/vary_mu.npz
Outputs: cache/fig6_field_steering__seed{SEED}.npz
         figures/fig6_field_steering.png
"""

from __future__ import annotations

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from tqdm import tqdm

from lib import (
    CACHE,
    DATA,
    FIGURES,
    LAYER,
    MIN_POS,
    N_NUMBERS,
    N_SEEDS,
    SEED,
    emp_stats,
    load_model,
    make_prompt,
    make_run_batch,
    make_run_batch_steered,
    maybe_show,
)

# %% Hyperparameters
# t — interpolation parameter ∈ [-0.2, 1.2] (extends slightly past trained range)
Ts = np.concatenate([
    np.array([-0.2, -0.1]),
    np.round(np.arange(0.0, 1.21, 0.1), 2),
]).astype(np.float32)
# κ — magnitude scale; calibrated to Fig 5 reach: 29 × 1.5 ≈ 43.5
KAPPA = np.float32(29.0)
STEER_LAYER = LAYER
BASE_MU = 300
BASE_SIGMA = 100
BATCH = 5

cache_path = CACHE / f"fig6_field_steering__seed{SEED}.npz"


# %% Load LFP probes and build kernel-interpolated directions (CPU, fast)
probes_path = DATA / f"lfp_probes__seed{SEED}.npz"
if not probes_path.exists():
    raise FileNotFoundError(f"Need {probes_path} — run 03_fig3_lfp.py first")
d_lfp = np.load(probes_path)
W_all = d_lfp["W"]
mu_values_lfp = d_lfp["mu_values"].astype(np.int64)
W = W_all[STEER_LAYER].astype(np.float32)
C, d_model = W.shape

W_c = W - W.mean(axis=0, keepdims=True)
W_n = (W_c / (np.linalg.norm(W_c, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

mu_list = mu_values_lfp.tolist()
i300 = mu_list.index(300)
i700 = mu_list.index(700)

# K is rank-deficient (centering removes one mode) — use pseudoinverse.
K = (W_n @ W_n.T).astype(np.float64)
K_pinv = np.linalg.pinv(K, rcond=1e-10).astype(np.float64)


def kernel_interp_target(t: float) -> np.ndarray:
    """App D.3 method 3 — kernel interpolation of probe rows.

    At training points (t = k/8 for integer k ∈ [0, 8]), returns the
    k-th centred+normed probe row exactly. Between training points,
    gives a smooth interpolation in the kernel-feature space.
    """
    u = float(t) * (C - 1)
    i = int(np.clip(np.floor(u), 0, C - 2))
    f = u - i
    k_vec = (1.0 - f) * K[:, i] + f * K[:, i + 1]
    a = K_pinv @ k_vec
    return (W_n.T @ a.astype(np.float32)).astype(np.float32)


# Build the two scheme directions, pre-multiplied by κ.
scaled_linear = (KAPPA * (W_n[i700] - W_n[i300])).astype(np.float32)
spline_dirs_scaled = np.zeros((len(Ts), d_model), dtype=np.float32)
for ti, t in enumerate(Ts):
    w_tilde = kernel_interp_target(float(t))
    spline_dirs_scaled[ti] = (KAPPA * (w_tilde - W_n[i300])).astype(np.float32)

print(f"LFP probes at L={STEER_LAYER}: W shape {W.shape}, μ ∈ {mu_list}")
print(f"Kernel interpolation (App D.3 method 3) with κ = {float(KAPPA):.1f}")
print(
    f"  ||κ × (w_n[700] − w_n[300])|| = {float(np.linalg.norm(scaled_linear)):.4f}  "
    "(matches Fig 5 primal reach ≈ 43.5)"
)


# %% Optional base-distribution scatter backdrop.
# The scatter itself is disabled in the plot below; this just loads the data
# for it if available. Prefer the small committed cache; fall back to a lazy
# read of vary_mu.npz; skip gracefully if neither is present (the 12 GB sweep
# file isn't shipped in the reproduction repo).
base_means = base_stds = base_mu_norm = None
base_path = DATA / "summary" / "base_scatter.npz"
if base_path.exists():
    _b = np.load(base_path)
    base_means, base_stds = _b["base_means"], _b["base_stds"]
    base_mu_norm = (_b["base_mu"] - 300) / 400
    print(f"Base scatter from {base_path.name}: {len(base_means)} positions")
elif (DATA / "vary_mu.npz").exists():
    d_mu = np.load(DATA / "vary_mu.npz")
    mask = d_mu["pos"] >= MIN_POS
    base_means, base_stds = emp_stats(d_mu["p"][mask])
    base_mu_norm = (d_mu["mu"][mask] - 300) / 400
    print(f"Base scatter from vary_mu.npz: {int(mask.sum())} positions")
else:
    print("No base-scatter source found — skipping scatter backdrop")


# %% Steered forward passes — load cache, or run GPU sweep if absent
if cache_path.exists():
    print(f"Loading steering cache: {cache_path}")
    d = np.load(cache_path)
    means = d["means"]
    stds = d["stds"]
    # Back-compat: older caches saved this as "alphas" instead of "ts"
    ts_used = d["ts"] if "ts" in d.files else d["alphas"]
    schemes = d["schemes"]
else:
    model, tok, int_ids, comma_id = load_model()
    run_batch = make_run_batch(model, tok, int_ids, comma_id)
    run_batch_steered = make_run_batch_steered(model, tok, int_ids, comma_id)

    # --- Smoke test: t=0 (zero-vector) steering matches unsteered closure ---
    print("\n--- Smoke test: t=0 steered ≡ unsteered ---")
    sm_prompt = make_prompt(BASE_MU, BASE_SIGMA, seed=42)
    _, p_unsteered = run_batch([sm_prompt])[0]
    p_steered_zero = run_batch_steered(
        [sm_prompt],
        np.zeros(d_model, dtype=np.float32),
        layer=STEER_LAYER,
        alpha=0.0,  # `alpha` here is lib.py's parameter name, our t=0
    )[0]
    max_err = float(np.abs(p_unsteered - p_steered_zero).max())
    print(f"  max abs error (t=0, zero steer): {max_err:.2e}")
    assert max_err < 1e-5, f"Smoke test failed: max_err={max_err}"

    # --- Main sweep: 2 schemes × len(Ts) × N_SEEDS forward passes ---
    schemes = np.array(["linear", "spline"])
    n_ts = len(Ts)
    n_schemes = len(schemes)
    n_kept = N_NUMBERS - MIN_POS
    means = np.full((n_schemes, n_ts, N_SEEDS, n_kept), np.nan, dtype=np.float32)
    stds = np.full_like(means, np.nan)

    print(
        f"\n--- Steering sweep: {n_schemes}×{n_ts}×{N_SEEDS} = "
        f"{n_schemes * n_ts * N_SEEDS} forward passes ---"
    )

    base_prompts = [make_prompt(BASE_MU, BASE_SIGMA, seed=s) for s in range(N_SEEDS)]
    pbar = tqdm(total=n_schemes * n_ts, desc="t sweeps")
    for si, scheme in enumerate(schemes):
        for ti, t in enumerate(Ts):
            # `direction` already has κ baked in, so passing alpha=t to
            # run_batch_steered yields a combined steering scalar α = t·κ.
            direction = scaled_linear if scheme == "linear" else spline_dirs_scaled[ti]
            for i0 in range(0, N_SEEDS, BATCH):
                batch_prompts = base_prompts[i0 : i0 + BATCH]
                p_list = run_batch_steered(
                    batch_prompts,
                    direction,
                    layer=STEER_LAYER,
                    alpha=float(t),
                )
                for j, p in enumerate(p_list):
                    sd = i0 + j
                    if p.shape[0] >= MIN_POS + n_kept:
                        p_slice = p[MIN_POS : MIN_POS + n_kept].astype(np.float32)
                        m, s_ = emp_stats(p_slice)
                        means[si, ti, sd] = m
                        stds[si, ti, sd] = s_
            pbar.update(1)
    pbar.close()

    np.savez(
        cache_path,
        means=means,
        stds=stds,
        ts=Ts,
        alphas=Ts,  # deprecated alias, kept for back-compat with older readers
        schemes=schemes,
        kappa=KAPPA,
        scale=KAPPA,  # deprecated alias
        layer=np.int64(STEER_LAYER),
        base_mu=np.int64(BASE_MU),
        seed=np.int64(SEED),
        n_seeds=np.int64(N_SEEDS),
    )
    print(f"Saved: {cache_path}")
    ts_used = Ts


# %% Per-t trajectory averages
traj_means = np.nanmean(means.reshape(len(schemes), len(ts_used), -1), axis=2)
traj_stds = np.nanmean(stds.reshape(len(schemes), len(ts_used), -1), axis=2)


# %% Plot — single panel: (softmax mean, std) trajectories on m_μ backdrop
fig, ax = plt.subplots(figsize=(6, 4))

# Optional activation scatter backdrop (only if vary_mu.npz was loaded above).
# if base_means is not None:
#     ax.scatter(
#         base_means,
#         base_stds,
#         c=base_mu_norm,
#         cmap="cool",
#         alpha=0.25,
#         s=3,
#         edgecolor="none",
#         rasterized=True,
#         zorder=1,
#     )

t_norm = plt.Normalize(vmin=float(ts_used.min()), vmax=float(ts_used.max()))
cmap_t = cm.coolwarm

markers = {"linear": "d", "spline": "s"}
for si, scheme in enumerate(schemes):
    scheme_name = str(scheme)
    marker = markers.get(scheme_name, "o")
    for ti in range(len(ts_used)):
        ax.plot(
            traj_means[si, ti],
            traj_stds[si, ti],
            marker,
            color=cmap_t(t_norm(float(ts_used[ti]))),
            markersize=11,
            markeredgecolor="black",
            markeredgewidth=0.7,
            zorder=4 + si,
        )
    ax.plot(
        traj_means[si],
        traj_stds[si],
        "-",
        color="gray",
        lw=0.7,
        alpha=0.6,
        zorder=3,
    )

legend_handles = [
    Line2D(
        [0],
        [0],
        marker=markers["linear"],
        color="w",
        markerfacecolor="lightgray",
        markeredgecolor="black",
        markersize=11,
        label="Linear steering",
    ),
    Line2D(
        [0],
        [0],
        marker="s",
        color="w",
        markerfacecolor="lightgray",
        markeredgecolor="black",
        markersize=11,
        label="Field-aware steering (spline with kernel interpolation)",
    ),
]
ax.legend(handles=legend_handles, fontsize=9, loc="upper right")

sm = cm.ScalarMappable(norm=t_norm, cmap=cmap_t)
sm.set_array([])
fig.colorbar(sm, ax=ax, label="t (interpolation parameter)")

ax.set_xlabel("softmax mean")
ax.set_ylabel("softmax std")
ax.set_title("Field-aware steering")
# ax.set_title(
#     f"Field-aware steering (kernel interp + κ={float(KAPPA):.0f}, L={STEER_LAYER})\n"
#     f"base = m{BASE_MU}, n_seeds={N_SEEDS}"
# )
ax.set_xlim(180, 800)
ax.set_ylim(60, 230)

plt.savefig(FIGURES / "fig6_field_steering.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Verification — quote per-t numbers from the artifact
print("\n=== Fig 6 verification ===")
i_t_half = int(np.argmin(np.abs(ts_used - 0.5)))
i_t_six = int(np.argmin(np.abs(ts_used - 0.6)))
i_t_one = int(np.argmin(np.abs(ts_used - 1.0)))
i_linear = list(map(str, schemes)).index("linear")
i_spline = list(map(str, schemes)).index("spline")
print(
    f"  linear @ t=0.5: ({traj_means[i_linear, i_t_half]:.1f}, "
    f"{traj_stds[i_linear, i_t_half]:.1f})   (off-manifold arc; high σ)"
)
print(
    f"  spline @ t=0.5: ({traj_means[i_spline, i_t_half]:.1f}, "
    f"{traj_stds[i_spline, i_t_half]:.1f})   (σ near baseline)"
)
print(
    f"  spline @ t=0.6: ({traj_means[i_spline, i_t_six]:.1f}, "
    f"{traj_stds[i_spline, i_t_six]:.1f})   (peak Δσ vs linear)"
)
print(
    f"  both   @ t=1.0: ({traj_means[i_linear, i_t_one]:.1f}, "
    f"{traj_stds[i_linear, i_t_one]:.1f})   (converge at endpoint)"
)
