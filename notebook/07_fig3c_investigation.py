"""Notebook entry 07 — properly investigate why paper Fig 3C does not reproduce.

NOTEBOOK.md entry 2 established that the paper's Fig 3C cosine values
(0.55-0.85) cannot be reproduced from the public code (we get 0.0-0.4
across three independent runs). The probe TEST ACCURACY and GRAM
EIGENSTRUCTURE both match — only the kernel-interpolation cosines differ.

This script systematically tests:
  • 4 interpolation methods (paper App D.3): linear, geodesic-SLERP,
    kernel-Gram (with λ sweep), eigenbasis (rank-r truncation).
  • 4+ probe variants: multiclass-centered (existing, L14/L15),
    multiclass-raw (no centering), multiclass-bias=True, OvR-binary.

Outputs:
  cache/note_07_fig3c_investigation.npz       — full cos cube
  figures/note_07_fig3c_investigation.png     — 6-panel summary
  (also: append NOTEBOOK.md entry with conclusion)

The "paper match" criterion (per μ_t in {350, 450, 550, 650}):
  paper values: [0.78, 0.55, 0.62, 0.85].
  - "match"          : cos within ±0.15 of paper at all 4 μ values
  - "qualitative-match": U-shape (edges > middle) AND mean > 0.50
  - otherwise: "miss"
"""

# %% Imports
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from lib import CACHE, DATA, FIGURES, MIN_POS, SEED, maybe_show

EPOCHS = 100
LR = 1e-2
WEIGHT_DECAY = 1e-2
BATCH_SIZE_PROBE = 2048
TRAIN_SEEDS = set(range(0, 8))
TEST_SEEDS = set(range(8, 10))


# %% ----- Interpolation methods (paper App D.3) -----


def _unit(W, eps=1e-12):
    n = np.linalg.norm(W, axis=-1, keepdims=True)
    return W / np.maximum(n, eps)


def interp_linear(W_excl, mu_excl, mu_star):
    """Naive linear blend between bracket pair."""
    order = np.argsort(mu_excl)
    mu_sorted, W_sorted = mu_excl[order], W_excl[order]
    j = int(np.searchsorted(mu_sorted, mu_star))
    if j <= 0 or j >= len(mu_sorted):
        raise ValueError(f"mu*={mu_star} not bracketed")
    i = j - 1
    t = float((mu_star - mu_sorted[i]) / (mu_sorted[j] - mu_sorted[i]))
    w_lin = (1 - t) * W_sorted[i] + t * W_sorted[j]
    return _unit(w_lin[None])[0]


def interp_geodesic(W_excl, mu_excl, mu_star):
    """Spherical SLERP between bracket pair on unit sphere."""
    order = np.argsort(mu_excl)
    mu_sorted, W_sorted = mu_excl[order], W_excl[order]
    j = int(np.searchsorted(mu_sorted, mu_star))
    if j <= 0 or j >= len(mu_sorted):
        raise ValueError(f"mu*={mu_star} not bracketed")
    i = j - 1
    t = float((mu_star - mu_sorted[i]) / (mu_sorted[j] - mu_sorted[i]))
    u_i = _unit(W_sorted[i][None])[0]
    u_j = _unit(W_sorted[j][None])[0]
    cos_theta = float(np.clip(u_i @ u_j, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if np.sin(theta) < 1e-8:
        # nearly parallel — fall back to midpoint
        return _unit(((1 - t) * u_i + t * u_j)[None])[0]
    w = (np.sin((1 - t) * theta) / np.sin(theta)) * u_i + (
        np.sin(t * theta) / np.sin(theta)
    ) * u_j
    return w  # already unit


def interp_kernel(W_excl, mu_excl, mu_star, *, lam=1e-3):
    """Paper's kernel-Gram bracket interpolation (current method)."""
    order = np.argsort(mu_excl)
    mu_sorted, W_sorted = mu_excl[order], W_excl[order]
    Wn = _unit(W_sorted)
    j = int(np.searchsorted(mu_sorted, mu_star))
    if j <= 0 or j >= len(mu_sorted):
        raise ValueError(f"mu*={mu_star} not bracketed")
    i = j - 1
    t = float((mu_star - mu_sorted[i]) / (mu_sorted[j] - mu_sorted[i]))
    G = Wn @ Wn.T
    k_star = (1.0 - t) * G[i] + t * G[j]
    A = G + lam * np.eye(G.shape[0], dtype=G.dtype)
    alpha = np.linalg.solve(A, k_star)
    w_hat = alpha @ Wn
    return _unit(w_hat[None])[0]


def interp_eigenbasis(W_excl, mu_excl, mu_star, *, r=None):
    """Spectral interpolation in kernel-PCA feature space (Yocum 2025 FGET).

    Steps:
      1) Gram K = W_n W_n^T (leave-one-out W).
      2) eigh K → (λ_β, v_β); rank-r truncation if r given.
      3) Embed each μ_i as φ(μ_i) = (sqrt(λ_β) v_β[i]) for β=1..r.
      4) Linearly interpolate per-component at μ_star to get φ_star.
      5) Back-project via dual basis u_β = W_n^T v_β / sqrt(λ_β):
           w_hat = U φ_star.
    """
    order = np.argsort(mu_excl)
    mu_sorted, W_sorted = mu_excl[order], W_excl[order]
    Wn = _unit(W_sorted)
    C = len(mu_sorted)
    K = Wn @ Wn.T
    w_eig, V = np.linalg.eigh(K)
    order2 = np.argsort(w_eig)[::-1]
    w_eig = w_eig[order2]
    V = V[:, order2]
    if r is None:
        r = C
    r = min(r, C)
    # Drop components with non-positive eigenvalues (numerical noise)
    pos = w_eig[:r] > 1e-10
    r_eff = int(pos.sum())
    if r_eff == 0:
        return np.zeros(Wn.shape[1], dtype=Wn.dtype)
    sqrt_lambda = np.sqrt(w_eig[:r_eff])
    V_r = V[:, :r_eff]
    # Feature embedding of each μ_i: φ_i (shape (r_eff,))
    phi = V_r * sqrt_lambda[None, :]  # (C, r_eff)
    # Interpolate per-component at μ_star (linear bracket)
    j = int(np.searchsorted(mu_sorted, mu_star))
    if j <= 0 or j >= len(mu_sorted):
        raise ValueError(f"mu*={mu_star} not bracketed")
    i = j - 1
    t = float((mu_star - mu_sorted[i]) / (mu_sorted[j] - mu_sorted[i]))
    phi_star = (1 - t) * phi[i] + t * phi[j]  # (r_eff,)
    # Dual basis u_β = Wn^T v_β / sqrt(λ_β); ambient direction matrix U
    U = Wn.T @ (V_r / sqrt_lambda[None, :])  # (d, r_eff)
    w_hat = U @ phi_star  # (d,)
    return _unit(w_hat[None])[0]


# %% ----- Probe training (for variants requiring retraining) -----


def train_adamw(X, y, *, num_classes, bias=False, seed=0):
    """AdamW probe training matching 03_fig3_lfp.py protocol."""
    gen = torch.Generator().manual_seed(seed)
    probe = torch.nn.Linear(X.shape[1], num_classes, bias=bias)
    with torch.no_grad():
        torch.nn.init.kaiming_uniform_(probe.weight, a=5**0.5, generator=gen)
        if bias:
            torch.nn.init.zeros_(probe.bias)
    opt = torch.optim.AdamW(probe.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y),
        batch_size=BATCH_SIZE_PROBE,
        shuffle=True,
        generator=gen,
    )
    for _ in range(EPOCHS):
        for bx, by in loader:
            opt.zero_grad()
            logits = probe(bx)
            if num_classes == 1:
                loss = F.binary_cross_entropy_with_logits(
                    logits.squeeze(-1), by.float()
                )
            else:
                loss = F.cross_entropy(logits, by)
            loss.backward()
            opt.step()
    return probe.weight.detach().numpy().astype(np.float32)


# %% Load existing caches
d_lfp = np.load(DATA / f"lfp_probes__seed{SEED}.npz")
W_all = d_lfp["W"]  # (n_layers, C, d)
mu_values = d_lfp["mu_values"].astype(np.int64)
n_layers, n_classes, d_model = W_all.shape

print(f"Loaded: probes shape={W_all.shape}, mu={mu_values.tolist()}")
# NB: the 5-seed variance cache (note_04) and the 12 GB data/vary_mu.npz are
# loaded only in the else: branch below, where retraining actually needs them.
# The common path short-circuits on the committed cube cache and touches
# neither.


# %% Build the variant matrix + run cube (or load from cache).
#
# Retraining the bias=True multiclass probe (~30s) and the 9 OvR binary
# probes (~4 min) is the only expensive step in this script. The cube
# itself takes <1s. We cache BOTH the retrained probe weights and the
# computed cube so subsequent runs are instant.

# Paper reference (read from Fig 3C; rough)
PAPER_MUS = np.array([350, 450, 550, 650])
PAPER_COS = np.array([0.78, 0.55, 0.62, 0.85])

# Interior targets (drop the two endpoints)
mu_targets = mu_values[1:-1].astype(np.int64)

cache_out = CACHE / "note_07_fig3c_investigation.npz"

# A cache from before retrained-probe caching may exist; we require BOTH the
# cube AND the probe weights to be present to short-circuit. Otherwise we
# retrain (so the next run can short-circuit fully).
cache_complete = False
if cache_out.exists():
    cached = np.load(cache_out)
    cache_complete = "W_bias_True_L15" in cached.files and "W_ovr_L15" in cached.files

if cache_complete:
    print(f"\nLoading cache: {cache_out}")
    cos_cube = cached["cos_cube"]
    method_names = [str(s) for s in cached["method_names"]]
    variant_names = [str(s) for s in cached["variant_names"]]
    # Honor mu_targets from cache (in case it was generated with a different set)
    mu_targets = cached["mu_targets"]
    W_bias_True_L15 = cached["W_bias_True_L15"]
    W_ovr_L15 = cached["W_ovr_L15"]
    n_methods, n_variants, n_targets = cos_cube.shape
    print(
        f"  Loaded {n_methods}×{n_variants}×{n_targets} cube "
        f"+ retrained probes; skipping retrain + cube compute"
    )
else:
    print(f"\nNo cache at {cache_out} — retraining probes + computing cube")

    # Load activations now (12 GB, ~60 s) — only needed for retraining.
    d_mu = np.load(DATA / "vary_mu.npz")
    mask = d_mu["pos"] >= MIN_POS
    H = d_mu["h"][mask]
    y_mu = d_mu["mu"][mask].astype(np.int64)
    data_seeds = d_mu["seed"][mask].astype(np.int64)
    train_mask = np.isin(data_seeds, list(TRAIN_SEEDS))
    y_idx = np.searchsorted(mu_values, y_mu)

    def center(W):
        """Centre rows across classes (match 03_fig3_lfp.py gram_matrix)."""
        return W - W.mean(axis=0, keepdims=True)

    variants = {}  # name → {"W": (C, d), "layer": int}

    # A. From existing multi-layer probes cache: multiclass, AdamW, centred
    variants["multiclass_centered_L14"] = {"W": center(W_all[14]), "layer": 14}
    variants["multiclass_centered_L15"] = {"W": center(W_all[15]), "layer": 15}

    # B. Same data, no centering
    variants["multiclass_raw_L14"] = {"W": W_all[14].copy(), "layer": 14}
    variants["multiclass_raw_L15"] = {"W": W_all[15].copy(), "layer": 15}

    # C. Multi-seed (L15 only) — use mean across seeds 0..4 to denoise the
    #    initial-condition variance. Needs the note_04 seed-variance cache;
    #    skip this variant gracefully if it isn't present.
    seed_var_path = CACHE / "note_04_seed_variance_L15__seeds0-4.npz"
    if seed_var_path.exists():
        W_per_seed_L15 = np.load(seed_var_path)["W_per_seed"]  # (5, C, d)
        variants["multiclass_centered_L15_seedavg"] = {
            "W": center(W_per_seed_L15.mean(axis=0)),
            "layer": 15,
        }
    else:
        print(f"  note_04 cache absent — skipping seed-avg variant")

    # D. Bias=True at L15 (need to retrain once)
    print("Retraining variants...")
    X_train_t = torch.from_numpy(H[train_mask, 15]).float()
    y_train_t = torch.from_numpy(y_idx[train_mask]).long()
    t0 = time.time()
    W_bias_True_L15 = train_adamw(
        X_train_t,
        y_train_t,
        num_classes=n_classes,
        bias=True,
        seed=0,
    )
    print(f"  bias=True multiclass L15: trained in {time.time() - t0:.1f}s")
    variants["multiclass_bias_True_L15"] = {
        "W": center(W_bias_True_L15),
        "layer": 15,
    }

    # E. OvR binary probes at L15 (one probe per class)
    W_ovr_L15 = np.empty((n_classes, d_model), dtype=np.float32)
    t0 = time.time()
    for ci in range(n_classes):
        y_bin = (y_idx == ci).astype(np.int64)
        y_t = torch.from_numpy(y_bin[train_mask]).long()
        Wci = train_adamw(X_train_t, y_t, num_classes=1, bias=False, seed=0)
        W_ovr_L15[ci] = Wci[0]  # (d,) the single output row
    print(f"  OvR (9 binary probes) at L15: trained in {time.time() - t0:.1f}s")
    variants["ovr_centered_L15"] = {"W": center(W_ovr_L15), "layer": 15}
    variants["ovr_raw_L15"] = {"W": W_ovr_L15.copy(), "layer": 15}

    print(f"\nTotal variants: {len(variants)}")

    # Methods (paper App D.3)
    methods = {
        "linear": lambda W_excl, mu_excl, m: interp_linear(W_excl, mu_excl, m),
        "geodesic": lambda W_excl, mu_excl, m: interp_geodesic(W_excl, mu_excl, m),
        "kernel_lam_0": lambda W_excl, mu_excl, m: interp_kernel(
            W_excl, mu_excl, m, lam=0.0
        ),
        "kernel_lam_1e-6": lambda W_excl, mu_excl, m: interp_kernel(
            W_excl, mu_excl, m, lam=1e-6
        ),
        "kernel_lam_1e-3": lambda W_excl, mu_excl, m: interp_kernel(
            W_excl, mu_excl, m, lam=1e-3
        ),
        "kernel_lam_1e-1": lambda W_excl, mu_excl, m: interp_kernel(
            W_excl, mu_excl, m, lam=1e-1
        ),
        "eigenbasis_full": lambda W_excl, mu_excl, m: interp_eigenbasis(
            W_excl, mu_excl, m, r=None
        ),
        "eigenbasis_top3": lambda W_excl, mu_excl, m: interp_eigenbasis(
            W_excl, mu_excl, m, r=3
        ),
        "eigenbasis_top5": lambda W_excl, mu_excl, m: interp_eigenbasis(
            W_excl, mu_excl, m, r=5
        ),
    }
    print(f"\nInterpolation targets: μ_t ∈ {mu_targets.tolist()}")

    # Run the cube
    n_methods = len(methods)
    n_variants = len(variants)
    n_targets = len(mu_targets)
    method_names = list(methods.keys())
    variant_names = list(variants.keys())

    cos_cube = np.full((n_methods, n_variants, n_targets), np.nan, dtype=np.float32)

    for mi, mname in enumerate(method_names):
        method = methods[mname]
        for vi, vname in enumerate(variant_names):
            W = variants[vname]["W"]
            for ti, mu_t in enumerate(mu_targets):
                t_idx = int(np.searchsorted(mu_values, mu_t))
                keep = np.array([k for k in range(n_classes) if k != t_idx])
                W_excl = W[keep]
                mu_excl = mu_values[keep].astype(np.float32)
                try:
                    w_hat = method(W_excl, mu_excl, float(mu_t))
                except Exception as e:
                    print(
                        f"  [warn] {mname} × {vname} × μ={mu_t}: {type(e).__name__}: {e}"
                    )
                    continue
                w_true = W[t_idx]
                w_true_n = w_true / max(np.linalg.norm(w_true), 1e-12)
                cos_cube[mi, vi, ti] = float(w_true_n @ w_hat)


# %% Compute match criteria
def match_status(cos_row):
    """Return 'match', 'qualitative-match', or 'miss' for a (n_targets,) row."""
    paper_idxs = [int(np.where(mu_targets == m)[0][0]) for m in PAPER_MUS]
    vals = cos_row[paper_idxs]
    if np.any(np.isnan(vals)):
        return "miss"
    diffs = np.abs(vals - PAPER_COS)
    if np.all(diffs < 0.15):
        return "match"
    # U-shape qualitative check (350 & 650 are edges; 450, 550 are middle)
    edge_mean = 0.5 * (vals[0] + vals[3])
    mid_mean = 0.5 * (vals[1] + vals[2])
    if edge_mean > mid_mean and cos_row.mean() > 0.50:
        return "qualitative-match"
    return "miss"


print("\n=== Match summary ===")
print(f"  Paper Fig 3C targets at μ ∈ {PAPER_MUS.tolist()}: {PAPER_COS.tolist()}\n")
print(f"  {'method':<22}{'variant':<36}{'status':<22}μ-cosines")
print("  " + "-" * 110)
match_status_arr = np.empty((n_methods, n_variants), dtype="U22")
for mi, mname in enumerate(method_names):
    for vi, vname in enumerate(variant_names):
        row = cos_cube[mi, vi]
        status = match_status(row)
        match_status_arr[mi, vi] = status
        cos_str = ", ".join((f"{v:+.3f}" if not np.isnan(v) else "  nan") for v in row)
        marker = (
            "★"
            if status == "match"
            else ("·" if status == "qualitative-match" else " ")
        )
        print(f"  {marker} {mname:<20}{vname:<36}{status:<22}{cos_str}")


# %% Save the cube (and the retrained probes per CLAUDE.md's "Raw data" rule).
# Skip rewriting if we successfully loaded a complete cache (cube + probes).
if not cache_complete:
    np.savez(
        cache_out,
        cos_cube=cos_cube,
        method_names=np.array(method_names),
        variant_names=np.array(variant_names),
        mu_targets=mu_targets,
        paper_mus=PAPER_MUS,
        paper_cos=PAPER_COS,
        match_status=match_status_arr,
        # Raw retrained probes — the underlying data for the cosines, kept
        # alongside the summary per CLAUDE.md.
        W_bias_True_L15=W_bias_True_L15,
        W_ovr_L15=W_ovr_L15,
        seed=np.int64(SEED),
    )
    print(f"\nSaved: {cache_out}")
else:
    print(f"\nCache already complete: {cache_out}  (not rewriting)")


# %% Plot — heatmap of mean cosine (over the 4 paper-target μ values)
#
# Rows are interpolation methods, columns are probe variants. A reference
# column on the right shows the paper's mean (0.70). Color = cos value;
# cell text repeats the value for precise read-out. The single takeaway is
# visual: no (method × variant) cell reaches the paper column's intensity.

# Mean cos across the 4 paper-target μ values per (method, variant).
paper_target_idxs = [int(np.where(mu_targets == m)[0][0]) for m in PAPER_MUS]
mean_cos = np.nanmean(cos_cube[:, :, paper_target_idxs], axis=2)  # (M, V)
paper_mean = float(PAPER_COS.mean())  # ≈ 0.70

# Compact, readable labels.
method_labels = [
    {
        "linear": "linear",
        "geodesic": "geodesic",
        "kernel_lam_0": "kernel  λ=0",
        "kernel_lam_1e-6": "kernel  λ=1e-6",
        "kernel_lam_1e-3": "kernel  λ=1e-3",
        "kernel_lam_1e-1": "kernel  λ=1e-1",
        "eigenbasis_full": "eigenbasis  full",
        "eigenbasis_top3": "eigenbasis  top-3",
        "eigenbasis_top5": "eigenbasis  top-5",
    }.get(m, m)
    for m in method_names
]
variant_labels = [
    {
        "multiclass_centered_L14": "MC  L14",
        "multiclass_centered_L15": "MC  L15",
        "multiclass_raw_L14": "MC raw  L14",
        "multiclass_raw_L15": "MC raw  L15",
        "multiclass_centered_L15_seedavg": "MC  L15 seed-avg",
        "multiclass_bias_True_L15": "MC bias=True  L15",
        "ovr_centered_L15": "OvR  L15",
        "ovr_raw_L15": "OvR raw  L15",
    }.get(v, v)
    for v in variant_names
]

# Append PAPER reference column on the right.
all_col_labels = variant_labels + ["paper Fig 3C"]
grid = np.concatenate([mean_cos, np.full((n_methods, 1), paper_mean)], axis=1)
n_total_cols = grid.shape[1]

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(grid, cmap="viridis", vmin=0.0, vmax=0.8, aspect="auto")

# Cell annotations.
for mi in range(n_methods):
    for vi in range(n_total_cols):
        val = grid[mi, vi]
        if np.isnan(val):
            text = "—"
        else:
            text = f"{val:.2f}"
        # Choose text color for contrast against viridis at this value.
        ax.text(
            vi,
            mi,
            text,
            ha="center",
            va="center",
            fontsize=8,
            color=("white" if val < 0.4 else "black"),
        )

ax.grid(False)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)

# Tick labels.
ax.set_xticks(np.arange(n_total_cols))
ax.set_xticklabels(all_col_labels, rotation=35, ha="right", fontsize=9)
ax.set_yticks(np.arange(n_methods))
ax.set_yticklabels(method_labels, fontsize=9)

# Separator line between variants and the paper reference column.
ax.axvline(n_variants - 0.5, color="white", lw=2.0)
ax.axvline(n_variants - 0.5, color="black", lw=0.8)

ax.set_xlabel("probe variant", fontsize=10)
ax.set_ylabel("interpolation method", fontsize=10)
ax.set_title(
    "Mean cosine at paper-target $\\mu \\in \\{350, 450, 550, 650\\}$",
    fontsize=11,
)

cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("mean $cos(w_{\\mathrm{true}}, w_{\\mathrm{interp}}$)", fontsize=9)
# Mark the paper value on the colorbar.
cbar.ax.axhline(paper_mean, color="darkred", lw=1.5)
cbar.ax.text(
    1.5,
    paper_mean,
    f"         paper $\\approx$ {paper_mean:.1f}",
    color="darkred",
    va="center",
    fontsize=8,
    transform=cbar.ax.get_yaxis_transform(),
)

plt.savefig(
    FIGURES / "note_07_fig3c_investigation.png",
    dpi=200,
    bbox_inches="tight",
)
maybe_show()


# %% Final conclusion
n_matches = (match_status_arr == "match").sum()
n_qual = (match_status_arr == "qualitative-match").sum()
print("\n" + "=" * 60)
print(
    f"FINAL: {n_matches} exact matches, {n_qual} qualitative matches, "
    f"{n_methods * n_variants - n_matches - n_qual} misses"
)
if n_matches > 0:
    print("\nExact-match combinations:")
    for mi in range(n_methods):
        for vi in range(n_variants):
            if match_status_arr[mi, vi] == "match":
                print(
                    f"  • {method_names[mi]} × {variant_names[vi]}: "
                    f"cos = {cos_cube[mi, vi].tolist()}"
                )
else:
    print("\nNo combination reproduces the paper's Fig 3C bars (±0.15).")
    print("Best qualitative matches (mean cos sorted):")
    flat = []
    for mi in range(n_methods):
        for vi in range(n_variants):
            flat.append((mi, vi, np.nanmean(cos_cube[mi, vi])))
    flat.sort(key=lambda t: -t[2])
    for mi, vi, m in flat[:5]:
        print(
            f"  • {method_names[mi]:<22} × {variant_names[vi]:<32} "
            f"mean cos = {m:+.3f}  status={match_status_arr[mi, vi]}"
        )
print("=" * 60)
