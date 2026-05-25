"""Stage 03 — reproduces paper Figure 3 (Linear Field Probes).

Faithful replication of Sarfati et al. 2026 Fig 3 using their reference
protocol from `linear_field_probes.py`:
  - PyTorch nn.Linear (no bias), AdamW(lr=1e-2, weight_decay=1e-2),
    100 epochs, batch_size=2048, default DataLoader RNG
  - No StandardScaler
  - Sequence-level train/test split (paper: seq 0–7 train, 8–9 test;
    we follow that exact split — our 10 seeds map 1:1 to their 10 sequences)
  - Centred-then-L2-normalised probe rows for the Panel-B Gram (matches
    `weight -= weight.mean(0); F.normalize(weight, dim=1)`)
  - Bracket-based kernel-Gram interpolation for Panel C (paper's
    `interpolate_kernel_gram`, lam=1e-3)

Note on probe geometry: AdamW's implicit bias under weight_decay reaches an
equilibrium that is layer-dependent. At early layers (L0, L1) the probe
rows arrange smoothly along the μ-axis (top-3 eigenvalue fraction ≈ 0.85).
At late layers (L14, L15) the top-3 fraction drops — consistent with the
paper's Fig 4A claim that intrinsic dimensionality increases with depth
(with the last-layer anomaly). See `NOTEBOOK.md` for an analysis of how
this layer-dependence is partly an optimizer artifact.

Panel B/C plot at `LAYER = 15` to match the paper's reference notebook.

Panel D follows the paper *text* (binary probe trained at {300, 350} (L0),
evaluated on shifted pairs). The paper notebook hard-codes Panel-D values
[0.90, 0.55, 0.50, ...]; we actually compute it. The fallback computation
in their notebook is a different experiment (per-class multiclass accuracy
grouped by |μ − 500|).

Inputs:  data/vary_mu.npz
Outputs: data/lfp_probes__seed{SEED}.npz   — W (L, C, d), gram (L, C, C),
                                              accuracy (L,)
         cache/lfp_summary__seed{SEED}_layer{LAYER}.npz  — per-panel raw arrays
         figures/fig3_lfp.png               — 4 panels A/B/C/D
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from lib import CACHE, DATA, FIGURES, LAYER, MIN_POS, SEED, maybe_show

EPOCHS = 100
LR = 1e-2
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 2048
TRAIN_SEEDS = set(range(0, 8))  # paper's seq 0–7
TEST_SEEDS = set(range(8, 10))  # paper's seq 8–9
TRANSFER_LAYER = 0  # paper says Fig 3D uses L0
INTERP_LAYER = LAYER  # paper notebook plots Fig 3B/C at L15

# %% Fast path — load the per-panel summary cache if it exists.
# The summary holds everything needed to render Fig 3 (test_accs,
# gram_at_layer, interp dict, transfer dict). When it exists we can skip
# the 12 GB vary_mu load AND the per-layer probe training entirely.
summary_path = CACHE / f"lfp_summary__seed{SEED}_layer{INTERP_LAYER}.npz"

if summary_path.exists():
    print(f"Loading cache: {summary_path}")
    s = np.load(summary_path)
    test_accs = s["accuracy_per_layer"]
    gram_at_layer = s["gram_at_layer"]
    interp = {
        "mu": s["interp_mu"].tolist(),
        "cos_linear": s["interp_cos_linear"].tolist(),
        "cos_kernel": s["interp_cos_kernel"].tolist(),
    }
    transfer = {
        "delta": s["transfer_delta"].tolist(),
        "auc": s["transfer_auc"].tolist(),
    }
    n_classes = int(s["n_classes"])
    n_layers = len(test_accs)
    INTERP_LAYER = int(s["layer_b"])
    TRANSFER_LAYER = int(s["layer_d"])
    # μ values are 300..700 step 50 by construction
    mu_values = np.array(
        sorted({300 + 50 * i for i in range(n_classes)}),
        dtype=np.int64,
    )
    from_summary = True
else:
    from_summary = False
    print(f"No summary cache at {summary_path} — loading vary_mu (12 GB)...")
    d_mu = np.load(DATA / "vary_mu.npz")
    H_mu, mu_labels, pos_mu, seed_mu = (
        d_mu["h"],
        d_mu["mu"],
        d_mu["pos"],
        d_mu["seed"],
    )
    mask = pos_mu >= MIN_POS
    H = H_mu[mask]  # (N, n_layers, d)
    y_mu = mu_labels[mask].astype(np.int64)  # μ as integer label
    seeds = seed_mu[mask].astype(np.int64)

    n_layers, d_model = H.shape[1], H.shape[2]
    mu_values = np.array(sorted(np.unique(y_mu)))  # [300, 350, ..., 700]
    n_classes = len(mu_values)
    class_idx = {int(m): i for i, m in enumerate(mu_values)}
    y_idx = np.array([class_idx[m] for m in y_mu])

    unique_seeds = np.unique(seeds)
    print(
        f"N={H.shape[0]}, layers={n_layers}, d={d_model}, "
        f"mu-classes={n_classes}: {mu_values.tolist()}, "
        f"seeds={unique_seeds.tolist()}"
    )


# %% Probe fitting helpers
def train_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    num_classes: int,
    epochs: int = EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> np.ndarray:
    """Paper's `train_probe`: nn.Linear(d, C, bias=False) + AdamW + 100 epochs."""
    torch.manual_seed(seed)
    X_t = torch.from_numpy(train_x).float()
    y_t = torch.from_numpy(train_y).long()
    probe = torch.nn.Linear(train_x.shape[1], num_classes, bias=False)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_t, y_t),
        batch_size=batch_size,
        shuffle=True,
    )
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            F.cross_entropy(probe(bx), by).backward()
            opt.step()
    return probe.weight.detach().numpy().astype(np.float32)


def eval_probe(W: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    logits = test_x @ W.T
    return float((logits.argmax(axis=-1) == test_y).mean())


def split_accuracy(
    H_layer: np.ndarray,
    y_idx: np.ndarray,
    seeds_arr: np.ndarray,
    *,
    base_seed: int = SEED,
) -> float:
    """Paper's exact split: seq 0–7 train, 8–9 test; one probe, one accuracy."""
    train_mask = np.isin(seeds_arr, list(TRAIN_SEEDS))
    test_mask = np.isin(seeds_arr, list(TEST_SEEDS))
    W = train_probe(
        H_layer[train_mask],
        y_idx[train_mask],
        num_classes=int(y_idx.max() + 1),
        seed=base_seed,
    )
    return eval_probe(W, H_layer[test_mask], y_idx[test_mask])


def gram_matrix(W: np.ndarray) -> np.ndarray:
    """Cosine-similarity Gram matrix of probe class rows.

    Center the rows across classes (LogReg weights are shift-invariant) so
    the Gram matrix reflects discriminative directions, not the shared bias.
    """
    Wc = W - W.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Wc, axis=1, keepdims=True) + 1e-12
    Wn = Wc / norms
    return Wn @ Wn.T


# %% Fit per-layer probes + accuracies (cached). Skipped entirely when the
# panel-summary cache was already loaded above.
if not from_summary:
    cache_path = DATA / f"lfp_probes__seed{SEED}.npz"
    if cache_path.exists():
        print(f"Loading cache: {cache_path}")
        d = np.load(cache_path)
        W_all = d["W"]
        test_accs = d["test_accuracy"]
        K_all = d["gram"]
    else:
        W_all = np.empty((n_layers, n_classes, d_model), dtype=np.float32)
        test_accs = np.empty(n_layers, dtype=np.float32)
        K_all = np.empty((n_layers, n_classes, n_classes), dtype=np.float32)

        train_mask = np.isin(seeds, list(TRAIN_SEEDS))
        test_mask = np.isin(seeds, list(TEST_SEEDS))

        for L in range(n_layers):
            # Paper protocol: probe is trained on TRAIN seeds (not full data).
            # Same probe is used for Panel A accuracy AND Panels B/C geometry.
            W = train_probe(
                H[train_mask, L],
                y_idx[train_mask],
                num_classes=n_classes,
                seed=SEED,
            )
            W_all[L] = W
            K_all[L] = gram_matrix(W)
            test_accs[L] = eval_probe(W, H[test_mask, L], y_idx[test_mask])
            eig = np.linalg.eigvalsh(K_all[L])[::-1]
            print(
                f"  layer {L:2d}: test_acc={test_accs[L]:.4f}  "
                f"top3_eig_frac={eig[:3].sum() / eig.sum():.3f}"
            )

        np.savez(
            cache_path,
            W=W_all,
            test_accuracy=test_accs,
            gram=K_all,
            mu_values=mu_values,
            seed=np.int64(SEED),
        )
        print(f"Saved: {cache_path}")
    # Panel B uses just the LAYER slice — expose it as `gram_at_layer` so the
    # plot block below works in both branches.
    gram_at_layer = K_all[INTERP_LAYER]


# %% Panel C — interpolation via the paper's bracket-based kernel-Gram method.
#
# For each interior μ_t (excluded from the training probes), construct a
# "synthetic" similarity row k_star by LINEARLY blending the cos-sim rows of
# the two bracketing probes (μ_t-50 and μ_t+50) — crucially, k_star never
# touches the true w_{μ_t}. Then solve a regularised kernel regression for
# blend weights and reconstruct w_hat as a weighted sum of the leave-one-out
# probes. This mirrors `interpolate_kernel_gram` in the reference code.
def _unit(W: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(W, axis=-1, keepdims=True)
    return W / np.maximum(n, eps)


def interpolate_kernel_gram(
    W_excl: np.ndarray,
    mu_excl: np.ndarray,
    mu_star: float,
    *,
    lam: float = 1e-3,
) -> np.ndarray:
    """Reconstruct a unit-norm w_hat at μ_star from the leave-one-out probes."""
    order = np.argsort(mu_excl)
    mu_sorted = mu_excl[order]
    W_sorted = W_excl[order]
    Wn = _unit(W_sorted)
    j = int(np.searchsorted(mu_sorted, mu_star))
    if j <= 0 or j >= len(mu_sorted):
        raise ValueError(f"μ*={mu_star} not bracketed by {mu_sorted.tolist()}")
    i = j - 1
    t = float((mu_star - mu_sorted[i]) / (mu_sorted[j] - mu_sorted[i]))
    G = Wn @ Wn.T
    k_star = (1.0 - t) * G[i] + t * G[j]
    A = G + lam * np.eye(G.shape[0], dtype=G.dtype)
    alpha = np.linalg.solve(A, k_star)
    w_hat = alpha @ Wn
    return w_hat / max(np.linalg.norm(w_hat), 1e-12)


def interpolate_probe_cos(W: np.ndarray, mus: np.ndarray) -> dict:
    """For each interior μ_t, return cos(w_true, w_linear) and cos(w_true, w_kernel)."""
    out: dict = {"mu": [], "cos_linear": [], "cos_kernel": []}
    for t in range(1, len(W) - 1):
        mu_t = float(mus[t])
        # Hold out the target row entirely
        keep = np.array([i for i in range(len(W)) if i != t])
        W_excl = W[keep]
        mu_excl = mus[keep]

        # Linear midpoint interpolation between the two raw bracket probes
        w_lin = 0.5 * (W[t - 1] + W[t + 1])
        w_true_n = _unit(W[t][None])[0]
        w_lin_n = _unit(w_lin[None])[0]
        cos_lin = float(w_true_n @ w_lin_n)

        # Bracket-based kernel-Gram interpolation (paper protocol)
        w_ker_n = interpolate_kernel_gram(W_excl, mu_excl, mu_t)
        cos_ker = float(w_true_n @ w_ker_n)

        out["mu"].append(int(mu_t))
        out["cos_linear"].append(cos_lin)
        out["cos_kernel"].append(cos_ker)
    return out


if not from_summary:
    interp = interpolate_probe_cos(W_all[INTERP_LAYER], mu_values.astype(np.float32))
    print(
        f"\nInterpolation at layer {INTERP_LAYER}: "
        f"μ_targets={interp['mu']}\n"
        f"  cos(linear): {[f'{c:.3f}' for c in interp['cos_linear']]}\n"
        f"  cos(kernel): {[f'{c:.3f}' for c in interp['cos_kernel']]}"
    )


# %% Panel D — binary-probe transfer.  Train AdamW binary probe at L0 on
# {300, 350} using TRAIN_SEEDS; evaluate AUC on TEST_SEEDS of each shifted
# pair {300+Δμ, 350+Δμ}.  Same training protocol as Panels A/B/C.
def transfer_auc_curve(
    H_layer: np.ndarray,
    y_mu: np.ndarray,
    seeds_arr: np.ndarray,
    *,
    train_pair=(300, 350),
    deltas=(0, 50, 100, 150, 200, 250, 300, 350),
    seed: int = SEED,
) -> dict:
    a, b = train_pair
    available = set(int(m) for m in mu_values)
    train_mask = np.isin(seeds_arr, list(TRAIN_SEEDS))
    test_mask = np.isin(seeds_arr, list(TEST_SEEDS))

    # Train one binary probe on the {a, b} pair using TRAIN seeds.
    tr = train_mask & ((y_mu == a) | (y_mu == b))
    X_tr = H_layer[tr]
    y_tr = (y_mu[tr] == b).astype(np.int64)
    W = train_probe(X_tr, y_tr, num_classes=2, seed=seed)

    aucs = []
    for dmu in deltas:
        c, d_ = a + dmu, b + dmu
        if c not in available or d_ not in available:
            aucs.append(np.nan)
            continue
        # Evaluate on TEST seeds of the shifted pair
        te = test_mask & ((y_mu == c) | (y_mu == d_))
        if not te.any():
            aucs.append(np.nan)
            continue
        X_te = H_layer[te]
        y_te = (y_mu[te] == d_).astype(np.int64)
        if y_te.min() == y_te.max():
            aucs.append(np.nan)
            continue
        scores = (X_te @ W.T)[:, 1] - (X_te @ W.T)[:, 0]
        aucs.append(float(roc_auc_score(y_te, scores)))
    return {"delta": list(deltas), "auc": aucs}


if not from_summary:
    transfer = transfer_auc_curve(
        H[:, TRANSFER_LAYER],
        y_mu,
        seeds,
        train_pair=(300, 350),
        deltas=(0, 50, 100, 150, 200, 250, 300, 350),
    )
    print(
        f"\nTransfer at layer {TRANSFER_LAYER}: deltaμ={transfer['delta']}\n"
        f"  AUC: {[f'{a:.3f}' if not np.isnan(a) else 'nan' for a in transfer['auc']]}"
    )


# %% Plot Fig 3 — 4 panels
fig, axes = plt.subplots(2, 2, figsize=(8, 6))

# (A) per-layer separability (paper protocol: train seq 0-7, test 8-9)
ax = axes[0, 0]
ax.plot(np.arange(n_layers), test_accs, "o-", color="C0")
ax.set_xlabel("layer")
ax.set_ylabel("multiclass test accuracy")
ax.set_title(f"(A) Separability ({n_classes} classes)")
ax.set_ylim(0, 1.05)
ax.axhline(
    1.0 / n_classes, color="black", ls="--", lw=0.5, label=f"chance = 1/{n_classes}"
)
ax.legend(fontsize=8)

# (B) Continuity
ax = axes[0, 1]
im = ax.imshow(
    gram_at_layer,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    origin="upper",
)
ax.grid(False)
ax.set_xticks(range(n_classes))
ax.set_yticks(range(n_classes))
ax.set_xticklabels([str(int(m)) for m in mu_values], rotation=45, fontsize=8)
ax.set_yticklabels([str(int(m)) for m in mu_values], fontsize=8)
ax.set_xlabel("$\\mu_j$")
ax.set_ylabel("$\\mu_i$")
ax.set_title(
    f"(B) Continuity: Gram matrix $K[i, j] = cos(w_i, w_j)$,  layer {INTERP_LAYER}"
)
plt.colorbar(im, ax=ax, label="cosine sim")

# (C) interpolation cosine similarity (kernel interpolation, matching the
# paper's Fig 3C; for α=0.5 the kernel reconstruction is degenerate to the
# linear midpoint, so only the kernel bars are shown).
ax = axes[1, 0]
x = np.arange(len(interp["mu"]))
ax.bar(x, interp["cos_kernel"], 0.6, color="C3")
ax.set_xticks(x)
ax.set_xticklabels([str(m) for m in interp["mu"]])
ax.set_xlabel("interpolated $\\mu_t$")
ax.set_ylabel("$cos(w_t, w_{\\mathrm{interp}})$, layer" + str(INTERP_LAYER))
ax.set_title("(C) Interpolation")
ax.set_ylim(-0.1, 1.05)
ax.axhline(0, color="black", lw=0.5)

# (D) transfer AUC (single AdamW binary probe at L0; paper protocol)
ax = axes[1, 1]
deltas = np.array(transfer["delta"])
auc = np.array(transfer["auc"])
ax.plot(deltas, auc, "o-", color="C2")
ax.axhline(0.5, color="black", ls="--", lw=0.5, label="chance = 0.5")
ax.set_xlabel("$\\Delta \\mu$ (shift from train pair {300, 350})")
ax.set_ylabel("transfer AUC")
ax.set_title(f"(D) Transfer (trained at L{TRANSFER_LAYER})")
ax.set_ylim(0.3, 1.05)
ax.legend(fontsize=8)

plt.savefig(FIGURES / "fig3_lfp.png", dpi=300, bbox_inches="tight")
maybe_show()

# %% Save panel-level summaries as raw data alongside the figure cache.
# Skipped automatically when from_summary is True (summary already on disk).
if not summary_path.exists():
    np.savez(
        summary_path,
        # A
        accuracy_per_layer=test_accs,
        # B (full gram is already in lfp_probes); save layer-LAYER slice
        gram_at_layer=gram_at_layer,
        # C
        interp_mu=np.array(interp["mu"]),
        interp_cos_linear=np.array(interp["cos_linear"]),
        interp_cos_kernel=np.array(interp["cos_kernel"]),
        # D
        transfer_delta=np.array(transfer["delta"]),
        transfer_auc=np.array(transfer["auc"]),
        # meta
        seed=np.int64(SEED),
        layer_b=np.int64(INTERP_LAYER),
        layer_d=np.int64(TRANSFER_LAYER),
        n_classes=np.int64(n_classes),
    )
    print(f"Saved: {summary_path}")

# %% Verification
print("\n=== Fig 3 verification ===")
print(
    f"  test_acc per layer: "
    f"L0={test_accs[0]:.3f}  L{LAYER}={test_accs[LAYER]:.3f}  "
    f"L{n_layers - 1}={test_accs[-1]:.3f}  (paper: 0.87 -> 0.99)"
)
print(
    f"  best interpolation cos at L{INTERP_LAYER}: "
    f"linear={max(interp['cos_linear']):.3f}, kernel={max(interp['cos_kernel']):.3f}"
)
auc = transfer["auc"]
print(
    f"  transfer AUC: deltaμ=0: {auc[0]:.3f}  deltaμ=200: {auc[4]:.3f}  deltaμ=350: {auc[-1]:.3f}"
)
