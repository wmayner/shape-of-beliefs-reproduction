"""Stage 05 — reproduces paper Figure 5 (activation-aware steering).

Reproduces paper Fig 5: compares "linear" (centroid-difference) steering
against "spline" (piecewise-linear along the centroid chain) steering, in
the (softmax mean, softmax std) plane.

Method (matches `original-paper-code/figures/figure_steering_activation_manifold.ipynb`):
  • Compute centroids c_μ at L=15 for μ ∈ {300, 350, …, 700} (σ=100).
  • Re-run the m300 prompts (10 seeds × 1000 numbers each) through the
    model, intervening at the L=15 residual stream with
        h_L ← h_L + α · direction
  • Two directions:
      vector  = c_700 − c_300                       (constant for all α)
      spline  = spline_target(α) − c_300            (varies with α)
  • Read softmax (mean, std) at com2num positions ≥ MIN_POS for each (α, scheme).

Inputs:  data/vary_mu.npz  (for centroids and base scatter)
Outputs: cache/fig5_steering__seed{SEED}.npz   — raw (mean, std) per (alpha, scheme, seed, pos)
         figures/fig5_steering.png             — 2 panels A/B
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from lib import (
    CACHE,
    DATA,
    FIGURES,
    LAYER,
    MIN_POS,
    N_NUMBERS,
    N_SEEDS,
    SEED,
    compute_centroids,
    emp_stats,
    load_model,
    make_prompt,
    make_run_batch,
    make_run_batch_steered,
    maybe_show,
    spline_target_along_centroids,
)

ALPHAS = np.round(np.arange(0.0, 1.1001, 0.1), 2)  # [0, 0.1, ..., 1.1]
STEER_LAYER = LAYER  # paper uses L=15
BASE_MU = 300  # we steer from m300

cache_path = CACHE / f"fig5_steering__seed{SEED}.npz"

# %% Base-distribution (mean, std) scatter for panel B — the cyan→magenta
# cloud. Prefer the small committed cache (data/summary/base_scatter.npz);
# fall back to a lazy read of the full vary_mu.npz; skip if neither is present.
base_path = DATA / "summary" / "base_scatter.npz"
if base_path.exists():
    _b = np.load(base_path)
    base_means, base_stds, base_mu_lbls = (
        _b["base_means"],
        _b["base_stds"],
        _b["base_mu"],
    )
    print(f"Base scatter from {base_path.name}: {len(base_means)} positions")
elif (DATA / "vary_mu.npz").exists():
    _d = np.load(DATA / "vary_mu.npz")
    _mask = _d["pos"] >= MIN_POS
    base_means, base_stds = emp_stats(_d["p"][_mask])
    base_mu_lbls = _d["mu"][_mask]
    print(f"Base scatter from vary_mu.npz: {int(_mask.sum())} positions")
else:
    base_means = base_stds = base_mu_lbls = None
    print("No base-scatter source found — panel B backdrop omitted")

# %% Centroids — from the steering cache if present, else from vary_mu.npz's
# (12 GB) hidden states. The cache holds the centroids directly, so the common
# CPU path never touches the big file.
if cache_path.exists():
    print("Steering cache present; skipping H_mu (12 GB) load.")
    _c = np.load(cache_path)
    centroid_matrix = _c["centroid_matrix"]
    mu_values = _c["mu_values"]
    centroids_dict = {int(m): centroid_matrix[i] for i, m in enumerate(mu_values)}
else:
    d_mu = np.load(DATA / "vary_mu.npz")
    centroids_dict, centroid_matrix, mu_values = compute_centroids(
        d_mu["h"],
        d_mu["mu"],
        d_mu["pos"],
        layer=STEER_LAYER,
        min_pos=MIN_POS,
    )

print(
    f"Centroids at L={STEER_LAYER}: {len(mu_values)} classes, "
    f"d={centroid_matrix.shape[1]}, μ ∈ {mu_values.tolist()}"
)
c_300 = centroids_dict[300]
c_700 = centroids_dict[700]
d_model = c_300.shape[0]

# Sanity: ordering of centroid_matrix matches sorted mu_values
assert (mu_values == np.array(sorted(mu_values))).all()
assert np.allclose(centroid_matrix[mu_values.tolist().index(300)], c_300)

# %% Run steered forward passes (or load cache)
if cache_path.exists():
    print(f"Loading cache: {cache_path}")
    d = np.load(cache_path)
    means = d["means"]
    stds = d["stds"]
    alphas_used = d["alphas"]
    schemes = d["schemes"]
    n_alphas = len(alphas_used)
    n_schemes = len(schemes)
else:
    model, tok, int_ids, comma_id = load_model()
    run_batch = make_run_batch(model, tok, int_ids, comma_id)
    run_batch_steered = make_run_batch_steered(model, tok, int_ids, comma_id)

    # --- Smoke test: α=0 path matches the unsteered closure ---
    print("\n--- Smoke test: alpha=0 steered ≡ unsteered ---")
    sm_prompt = make_prompt(300, 100, seed=42)
    _, p_unsteered = run_batch([sm_prompt])[0]
    p_steered_zero = run_batch_steered(
        [sm_prompt],
        np.zeros(d_model, dtype=np.float32),
        layer=STEER_LAYER,
        alpha=0.0,
    )[0]
    max_err = float(np.abs(p_unsteered - p_steered_zero).max())
    print(f"  max abs error (alpha=0, zero steer):  {max_err:.2e}")
    assert max_err < 1e-5, f"Smoke test failed: max_err={max_err}"

    # And a non-trivial intervention with a real direction should differ
    p_steered_nz = run_batch_steered(
        [sm_prompt],
        (c_700 - c_300).astype(np.float32),
        layer=STEER_LAYER,
        alpha=0.5,
    )[0]
    delta_nz = float(np.abs(p_unsteered - p_steered_nz).max())
    print(f"  max abs error (alpha=0.5, c700-c300): {delta_nz:.2e}  (should be >> 0)")
    assert delta_nz > 1e-3, "Non-trivial steering didn't change probs"

    # --- Main loop: 10 seeds × len(ALPHAS) × 2 schemes ---
    schemes = np.array(["vector", "spline"])
    n_alphas = len(ALPHAS)
    n_schemes = len(schemes)
    # We store per-position (mean, std). Positions per seed = N_NUMBERS, of
    # which we keep those with pos >= MIN_POS.
    n_kept = N_NUMBERS - MIN_POS
    means = np.full((n_schemes, n_alphas, N_SEEDS, n_kept), np.nan, dtype=np.float32)
    stds = np.full_like(means, np.nan)

    print(
        f"\n--- Steering sweep: {n_schemes}×{n_alphas}×{N_SEEDS} = "
        f"{n_schemes * n_alphas * N_SEEDS} forward passes ---"
    )

    # Pre-generate the base m300 prompts (one per seed) so each forward
    # pass at every alpha uses the SAME prompt — only the residual stream
    # at L=STEER_LAYER is intervened on.
    base_prompts = [make_prompt(BASE_MU, 100, seed=s) for s in range(N_SEEDS)]

    from tqdm import tqdm

    total = n_schemes * n_alphas
    pbar = tqdm(total=total, desc="alpha sweeps")
    for si, scheme in enumerate(schemes):
        for ai, alpha in enumerate(ALPHAS):
            if scheme == "vector":
                direction = (c_700 - c_300).astype(np.float32)
                # Apply with the scalar alpha; the direction is constant
                eff_alpha = float(alpha)
            else:  # spline
                target = spline_target_along_centroids(centroid_matrix, float(alpha))
                direction = (target - c_300).astype(np.float32)
                # Reference notebook also multiplies by alpha; preserves
                # alpha=0 → no steering. (Alternatively could fix
                # alpha=1 and let `target` carry all the variation —
                # equivalent only at alpha=1.)
                eff_alpha = float(alpha)

            # Process all 10 seeds in batches
            BATCH = 5
            for i0 in range(0, N_SEEDS, BATCH):
                batch_prompts = base_prompts[i0 : i0 + BATCH]
                p_list = run_batch_steered(
                    batch_prompts,
                    direction,
                    layer=STEER_LAYER,
                    alpha=eff_alpha,
                )
                for j, p in enumerate(p_list):
                    seed = i0 + j
                    # p shape: (n_com_pos, 1000). We want positions
                    # corresponding to com2num index ≥ MIN_POS.
                    # The com_pos extracted in make_run_batch[_steered] are
                    # token-indices of commas in the tokenized prompt. For
                    # our prompts ("a,b,c,..."), there are N_NUMBERS commas
                    # giving N_NUMBERS com2num positions. Index k of the
                    # output corresponds to com2num index k.
                    if p.shape[0] < MIN_POS + n_kept:
                        # Pad or skip — should not happen for our prompt schema
                        avail = p.shape[0] - MIN_POS
                        if avail <= 0:
                            continue
                        m, s_ = emp_stats(p[MIN_POS : MIN_POS + avail])
                        means[si, ai, seed, :avail] = m
                        stds[si, ai, seed, :avail] = s_
                    else:
                        m, s_ = emp_stats(p[MIN_POS : MIN_POS + n_kept])
                        means[si, ai, seed] = m
                        stds[si, ai, seed] = s_
            pbar.update(1)
    pbar.close()

    np.savez(
        cache_path,
        means=means,
        stds=stds,
        alphas=ALPHAS,
        schemes=schemes,
        layer=np.int64(STEER_LAYER),
        base_mu=np.int64(BASE_MU),
        seed=np.int64(SEED),
        # Save centroids for later analysis (small)
        centroid_matrix=centroid_matrix,
        mu_values=mu_values,
    )
    print(f"Saved: {cache_path}")
    alphas_used = ALPHAS

# %% Trajectory averages — one (mean, std) point per (scheme, alpha)
traj_means = np.nanmean(means.reshape(len(schemes), len(alphas_used), -1), axis=2)
traj_stds = np.nanmean(stds.reshape(len(schemes), len(alphas_used), -1), axis=2)
print("\nTrajectory (per-alpha avg means):")
for si, scheme in enumerate(schemes):
    print(
        f"  {scheme:>7s}: "
        + ", ".join(
            f"α={a:.1f}: ({traj_means[si, ai]:.1f}, {traj_stds[si, ai]:.1f})"
            for ai, a in enumerate(alphas_used)
        )
    )


# %% Plot Fig 5 — 2 panels
fig = plt.figure(figsize=(11, 4))

# --- (A) 3D PCA of activations with centroid path + steering directions ---
ax = fig.add_subplot(1, 2, 1, projection="3d")

# PCA basis is fit on the centroids (as before, so the path + view are
# unchanged). The activation-cloud backdrop — a 30K-point L=15 μ-sweep
# subsample from the shipped fig1_subsample summary — is projected into that
# same basis when available.
pca = PCA(n_components=3, random_state=0).fit(centroid_matrix)

cloud_path = DATA / "summary" / "fig1_subsample.npz"
if cloud_path.exists():
    _f = np.load(cloud_path)
    cloud3 = pca.transform(_f["H_mu"])
    ax.scatter(
        cloud3[:, 0],
        cloud3[:, 1],
        cloud3[:, 2],
        c=_f["mu"],
        cmap="cool",
        vmin=300,
        vmax=700,
        alpha=0.12,
        s=3,
        edgecolor="none",
        rasterized=True,
        zorder=1,
    )

# Project centroids + steering directions into the same PCA basis
C3 = pca.transform(centroid_matrix)
ax.plot(
    C3[:, 0],
    C3[:, 1],
    C3[:, 2],
    "o-",
    color="#ffc004",
    lw=2.5,
    markersize=6,
    label="spline (centroid path)",
    zorder=5,
)
# Vector direction: arrow from c300 to c700
i300 = mu_values.tolist().index(300)
i700 = mu_values.tolist().index(700)
ax.plot(
    [C3[i300, 0], C3[i700, 0]],
    [C3[i300, 1], C3[i700, 1]],
    [C3[i300, 2], C3[i700, 2]],
    "-",
    color="#fa5102",
    lw=2.5,
    label="linear ($c_{700}-c_{300}$)",
    zorder=5,
)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title(f"(A) Activations at $L={STEER_LAYER}$ (PCA)")
ax.legend(fontsize=8, loc="upper left")
ax.view_init(elev=60, azim=-60)

# μ colorbar for the activation cloud (cyan → magenta).
sm_mu = plt.cm.ScalarMappable(cmap="cool", norm=plt.Normalize(vmin=300, vmax=700))
sm_mu.set_array([])
cax_mu = ax.inset_axes([1.05, 0.00, 0.03, 0.2])
cb_mu = fig.colorbar(sm_mu, cax=cax_mu, orientation="vertical")
cb_mu.set_label("μ", fontsize=8, labelpad=6, rotation=0)

# --- (B) (softmax mean, std) plane with trajectories ---
ax = fig.add_subplot(1, 2, 2)
if base_means is not None:
    base_mu_norm = (base_mu_lbls - 300) / 400
    ax.scatter(
        base_means,
        base_stds,
        c=base_mu_norm,
        cmap="cool",
        alpha=0.25,
        s=3,
        edgecolor="none",
        rasterized=True,
    )
# Vector trajectory (orange)
ax.plot(
    traj_means[0],
    traj_stds[0],
    "D-",
    color="#fa5102",
    lw=2,
    markersize=6,
    label="linear",
)
# Spline trajectory (yellow)
ax.plot(
    traj_means[1],
    traj_stds[1],
    "o-",
    color="#ffc004",
    lw=2,
    markersize=6,
    label="spline (manifold)",
)
# Annotate alpha values
for ai, a in enumerate(alphas_used):
    if ai % 2 == 0:  # every other label to reduce clutter
        ax.annotate(
            f"{a:.1f}",
            xy=(traj_means[0, ai], traj_stds[0, ai]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
            color="#fa5102",
        )
ax.set_xlabel("softmax mean")
ax.set_ylabel("softmax std")
ax.set_title(f"(B) Steering in (mean, std) plane at $L={STEER_LAYER}$")
ax.set_xlim(250, 800)
ax.set_ylim(50, 230)
ax.legend(fontsize=9)

# tight_layout mishandles the 3D + 2D pair (panel A's PC3 label crowds B);
# set the inter-panel gap explicitly instead. bbox_inches="tight" trims margins.
fig.subplots_adjust(wspace=0.8)
plt.savefig(FIGURES / "fig5_steering.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Verification
print("\n=== Fig 5 verification ===")
i_alpha_half = int(np.argmin(np.abs(alphas_used - 0.5)))
i_alpha_one = int(np.argmin(np.abs(alphas_used - 1.0)))
print(
    f"  vector @ α=0.5: (mean, std) ≈ "
    f"({traj_means[0, i_alpha_half]:.1f}, {traj_stds[0, i_alpha_half]:.1f})  "
    f"(paper: high std around mean=500)"
)
print(
    f"  vector @ α=1.0: (mean, std) ≈ "
    f"({traj_means[0, i_alpha_one]:.1f}, {traj_stds[0, i_alpha_one]:.1f})"
)
print(
    f"  spline @ α=0.5: (mean, std) ≈ "
    f"({traj_means[1, i_alpha_half]:.1f}, {traj_stds[1, i_alpha_half]:.1f})  "
    f"(paper: stays near std≈100)"
)
print(
    f"  spline @ α=1.0: (mean, std) ≈ "
    f"({traj_means[1, i_alpha_one]:.1f}, {traj_stds[1, i_alpha_one]:.1f})  "
    f"(paper: should be near (700, 100))"
)
