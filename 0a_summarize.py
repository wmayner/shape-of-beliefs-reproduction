"""Stage 0a — summarize the big data/*.npz files into small summary caches.

Run this ONCE (on a GPU box or anywhere with ~24+ GB RAM available) to
produce `data/summary/` files. The downstream figure scripts that
otherwise need to load the 12–17 GB sweep files (01, 02, 07) read these
small summaries instead, making local laptop runs feasible.

Pipeline order:
    00_sweeps.py            → data/{vary_mu,vary_sigma,dynamics,grid_mu_sigma}.npz
    0a_summarize.py (here)  → data/summary/*.npz                    (this script)
    01..10_*.py             → figures/*.png

Peak RAM during summarization: ~17 GB (when loading grid_mu_sigma.npz).
Each big file is loaded once, the small summary is extracted, then the
load is released before the next file. CPU-only — no GPU required, but
needs enough system RAM for one big file at a time.

Outputs (~500 MB total):
  data/summary/fig1_subsample.npz   — L14 hidden states + softmax + labels
                                       (~30 K rows × {μ, σ}, for Fig 1B/C)
  data/summary/fig2_dynamics_L14.npz — L14 dynamics activations + probs
                                       + input ints (drops layers 0..13, 15)
  data/summary/centroids.npz        — centroids at L=15 for μ-sweep,
                                       σ-sweep, and 5×5 grid (Fig 7)
"""

# %% Imports
import gc

import numpy as np

from lib import DATA, LAYER, MIN_POS, emp_stats

# %% Output paths
SUMMARY = DATA / "summary"
SUMMARY.mkdir(exist_ok=True)
P_FIG1 = SUMMARY / "fig1_subsample.npz"
P_FIG2 = SUMMARY / "fig2_dynamics.npz"
P_CENTROIDS = SUMMARY / "centroids.npz"
P_BASE = SUMMARY / "base_scatter.npz"

# All summaries are at `LAYER` (lib.py = 15) — the layer the figure scripts
# actually plot. If LAYER changes, the summaries need regeneration.
LAYER_USED = LAYER
SUBSAMPLE_N = 30_000       # rows per sweep kept for Fig 1B/C scatter
SUMMARIZE_SEED = 0


def per_label_centroids(h_layer, labels):
    """Mean over positions per unique label. Returns (sorted_labels, centroids)."""
    sorted_labels = np.array(sorted(np.unique(labels)))
    centroids = np.stack([
        h_layer[labels == lbl].mean(axis=0) for lbl in sorted_labels
    ])
    return sorted_labels, centroids


# Storage for the centroids summary (assembled across all 3 source files)
mu_centroid_values = None
mu_centroids = None
sigma_centroid_values = None
sigma_centroids = None
grid_centroids_arr = None
grid_cells = None

# Storage for the fig1 subsample summary (assembled across vary_mu + vary_sigma)
fig1_mu = {}
fig1_sigma = {}


# %% [1/4] vary_mu.npz → fig1 μ-subsample + Fig 7 μ-centroids
if P_FIG1.exists() and P_CENTROIDS.exists():
    print(f"Both {P_FIG1.name} and {P_CENTROIDS.name} exist — skipping vary_mu")
else:
    print(f"[1/4] Loading vary_mu.npz (12 GB)...")
    d = np.load(DATA / "vary_mu.npz")
    h = d["h"]                                 # (N, 16, 2048) ~12 GB
    p = d["p"]                                 # (N, 1000)
    mu_arr = d["mu"]
    pos_arr = d["pos"]

    mask = pos_arr >= MIN_POS

    # Fig 7 centroids at L=15 (per-μ at σ=100)
    h_l15 = h[mask, LAYER_USED]                # (N_keep, 2048)
    mu_keep = mu_arr[mask]
    mu_centroid_values, mu_centroids = per_label_centroids(h_l15, mu_keep)
    del h_l15
    gc.collect()
    print(f"  μ-centroids: {len(mu_centroid_values)} classes at L={LAYER_USED}")

    # Fig 1 subsample at L=14
    h_l14 = h[mask, LAYER_USED]                # (N_keep, 2048)
    p_keep = p[mask]
    n_keep = len(mu_keep)
    rng = np.random.default_rng(SUMMARIZE_SEED)
    n_sample = min(SUBSAMPLE_N, n_keep)
    idx = rng.choice(n_keep, size=n_sample, replace=False)
    fig1_mu = {
        "H14": h_l14[idx].astype(np.float32).copy(),
        "P": p_keep[idx].astype(np.float32).copy(),
        "mu": mu_keep[idx].copy(),
    }
    print(f"  Fig 1 μ-subsample: {n_sample} rows × ({fig1_mu['H14'].shape[1]} dim, 1000 probs)")

    del d, h, p, mu_arr, pos_arr, mask, h_l14, p_keep, mu_keep, idx
    gc.collect()


# %% [2/4] vary_sigma.npz → fig1 σ-subsample + Fig 7 σ-centroids
if P_FIG1.exists() and P_CENTROIDS.exists():
    print(f"Both {P_FIG1.name} and {P_CENTROIDS.name} exist — skipping vary_sigma")
else:
    print(f"[2/4] Loading vary_sigma.npz (12 GB)...")
    d = np.load(DATA / "vary_sigma.npz")
    h = d["h"]
    p = d["p"]
    sig_arr = d["sigma"]
    pos_arr = d["pos"]

    mask = pos_arr >= MIN_POS

    # Fig 7 centroids at L=15 (per-σ at μ=500)
    h_l15 = h[mask, LAYER_USED]
    sig_keep = sig_arr[mask]
    sigma_centroid_values, sigma_centroids = per_label_centroids(h_l15, sig_keep)
    del h_l15
    gc.collect()
    print(f"  σ-centroids: {len(sigma_centroid_values)} classes at L={LAYER_USED}")

    # Fig 1 σ-subsample at L=14
    h_l14 = h[mask, LAYER_USED]
    p_keep = p[mask]
    n_keep = len(sig_keep)
    rng = np.random.default_rng(SUMMARIZE_SEED + 1)
    n_sample = min(SUBSAMPLE_N, n_keep)
    idx = rng.choice(n_keep, size=n_sample, replace=False)
    fig1_sigma = {
        "H14": h_l14[idx].astype(np.float32).copy(),
        "P": p_keep[idx].astype(np.float32).copy(),
        "sigma": sig_keep[idx].copy(),
    }
    print(f"  Fig 1 σ-subsample: {n_sample} rows × ({fig1_sigma['H14'].shape[1]} dim, 1000 probs)")

    del d, h, p, sig_arr, pos_arr, mask, h_l14, p_keep, sig_keep, idx
    gc.collect()


# %% Save Fig 1 subsample
if P_FIG1.exists():
    print(f"Cache exists: {P_FIG1}  (delete to regenerate)")
else:
    np.savez(
        P_FIG1,
        # μ-side (H at LAYER_USED, subsampled)
        H_mu=fig1_mu["H14"],
        P_mu=fig1_mu["P"],
        mu=fig1_mu["mu"],
        # σ-side (H at LAYER_USED, subsampled)
        H_sig=fig1_sigma["H14"],
        P_sig=fig1_sigma["P"],
        sigma=fig1_sigma["sigma"],
        # meta
        layer=np.int64(LAYER_USED),
        subsample_n=np.int64(SUBSAMPLE_N),
        seed=np.int64(SUMMARIZE_SEED),
    )
    print(f"Saved: {P_FIG1}  ({P_FIG1.stat().st_size / 1e6:.1f} MB)")


# %% [3/4] dynamics.npz → Fig 2 layer-14 summary
if P_FIG2.exists():
    print(f"Cache exists: {P_FIG2}  (delete to regenerate)")
else:
    print(f"[3/4] Loading dynamics.npz (2.7 GB)...")
    d = np.load(DATA / "dynamics.npz")
    H_dyn = d["h"]                             # (S, T, 16, 2048)
    P_dyn = d["p"]                             # (S, T, 1000)
    X_dyn = d["x"]                             # (S, T) input ints
    H_dyn_L = H_dyn[:, :, LAYER_USED, :].astype(np.float32).copy()
    P_dyn_keep = P_dyn.astype(np.float32).copy()
    X_dyn_keep = X_dyn.astype(np.int32).copy()
    del d, H_dyn, P_dyn, X_dyn
    gc.collect()

    np.savez(
        P_FIG2,
        H_dyn=H_dyn_L,
        P_dyn=P_dyn_keep,
        X_dyn=X_dyn_keep,
        layer=np.int64(LAYER_USED),
    )
    print(
        f"Saved: {P_FIG2}  ({P_FIG2.stat().st_size / 1e6:.1f} MB)  "
        f"H {H_dyn_L.shape}, P {P_dyn_keep.shape}, X {X_dyn_keep.shape}"
    )
    del H_dyn_L, P_dyn_keep, X_dyn_keep
    gc.collect()


# %% [4/4] grid_mu_sigma.npz → Fig 7 grid centroids
if P_CENTROIDS.exists():
    print(f"Cache exists: {P_CENTROIDS}  (delete to regenerate)")
else:
    print(f"[4/4] Loading grid_mu_sigma.npz (17 GB)...")
    d = np.load(DATA / "grid_mu_sigma.npz")
    h = d["h"]                                 # (N, 16, 2048) ~17 GB
    mu_arr = d["mu"]
    sig_arr = d["sigma"]
    pos_arr = d["pos"]
    grid_mus = d["grid_mus"]
    grid_sigmas = d["grid_sigmas"]

    mask = pos_arr >= MIN_POS
    h_l15 = h[mask, LAYER_USED]                # (N_keep, 2048)
    mu_keep = mu_arr[mask]
    sig_keep = sig_arr[mask]

    cells = []
    centroids = []
    for mu_v in grid_mus:
        for sig_v in grid_sigmas:
            cell = (mu_keep == int(mu_v)) & (sig_keep == int(sig_v))
            if not cell.any():
                continue
            cells.append([int(mu_v), int(sig_v)])
            centroids.append(h_l15[cell].mean(axis=0))

    grid_cells = np.array(cells, dtype=np.int64)            # (n_cells, 2)
    grid_centroids_arr = np.stack(centroids)                # (n_cells, 2048)
    print(f"  Grid centroids: {len(grid_cells)} cells at L={LAYER_USED}")

    del d, h, mu_arr, sig_arr, pos_arr, mask, h_l15, mu_keep, sig_keep
    gc.collect()

    np.savez(
        P_CENTROIDS,
        # 1D anchors at L=15
        mu_anchor_values=mu_centroid_values,
        mu_anchor_centroids=mu_centroids,
        sigma_anchor_values=sigma_centroid_values,
        sigma_anchor_centroids=sigma_centroids,
        # 2D grid centroids at L=15
        grid_cells=grid_cells,
        grid_centroids=grid_centroids_arr,
        grid_mus=grid_mus,
        grid_sigmas=grid_sigmas,
        layer=np.int64(LAYER_USED),
    )
    print(f"Saved: {P_CENTROIDS}  ({P_CENTROIDS.stat().st_size / 1e3:.1f} KB)")


# %% Base-distribution scatter (Fig 5/7B + Fig 6/8 backdrop).
# Per-position (mean, std) of the μ-sweep softmax outputs — the cyan→magenta
# cloud behind the steering trajectories. Tiny (~0.5 MB); reads only the small
# p/mu/pos arrays from vary_mu.npz (np.load is lazy, so the 12 GB h is never
# touched). Lets the steering figures render their scatter on CPU without the
# full sweep file.
if P_BASE.exists():
    print(f"{P_BASE.name} exists — skipping base-scatter")
else:
    print("[+] Base scatter from vary_mu.npz (small fields only)...")
    d = np.load(DATA / "vary_mu.npz")
    mask = d["pos"] >= MIN_POS
    bm, bs = emp_stats(d["p"][mask])
    np.savez(
        P_BASE,
        base_means=bm.astype(np.float32),
        base_stds=bs.astype(np.float32),
        base_mu=d["mu"][mask].astype(np.int64),
    )
    del d
    gc.collect()
    print(f"  saved {P_BASE.name}: {int(mask.sum())} positions")


# %% Final summary
print("\n=== Summary outputs ===")
for p in (P_FIG1, P_FIG2, P_CENTROIDS, P_BASE):
    if p.exists():
        sz = p.stat().st_size
        unit = "KB" if sz < 1e6 else "MB"
        scale = 1e3 if sz < 1e6 else 1e6
        print(f"  {p.relative_to(DATA.parent)}  ({sz / scale:.1f} {unit})")
    else:
        print(f"  {p.relative_to(DATA.parent)}  MISSING")
