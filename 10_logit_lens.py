"""Stage 10 — extension beyond paper: logit-lens cross-check of layer dynamics.

Stage 09 used a *learned* Ridge probe (trained on static sweeps) to read
(μ̂, σ̂) from each layer's hidden state during the dynamics switch. Here we
instead use the model's own readout — apply the final RMSNorm and the
unembedding rows for the 1000 integer tokens to each layer's hidden state
("early-exit" / "logit lens"). This tests whether the same depth pattern
holds for the model's *intrinsic* per-layer belief, not just what a
learned probe finds.

Sanity check: at the last layer (L=15), the logit-lens softmax must equal
the cached P_dyn distribution (within numerical noise) since that is exactly
what the model computes for the next-token prediction.

Inputs:  data/dynamics.npz
Outputs: cache/logit_lens_params.npz   — W_int (1000, d), norm_w (d,), eps
         cache/logit_lens_dynamics.npz — (μ̂, σ̂) layer × seed × t
         figures/fig_logit_lens.png    — 4-panel mirror of fig_layer_dynamics
"""

# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm

from lib import (
    CACHE,
    DATA,
    FIGURES,
    LAYER,
    MODEL_NAME,
    N_PER_REGIME,
    SWITCH,
    emp_stats,
    integer_token_ids_after_comma,
    maybe_show,
)

# %% Cache logit-lens parameters (final RMSNorm + unembedding rows for 0..999)
params_path = CACHE / "logit_lens_params.npz"
if params_path.exists():
    print(f"Loading cache: {params_path}")
    d = np.load(params_path)
    W_int, norm_w, eps, INT_TOKEN_IDS = (
        d["W_int"],
        d["norm_w"],
        float(d["eps"]),
        d["int_token_ids"],
    )
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {MODEL_NAME} (HF) to extract unembedding + norm...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    INT_TOKEN_IDS = integer_token_ids_after_comma(tok)
    hf = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    W_full = hf.lm_head.weight.detach().cpu().numpy()  # (V, d)
    W_int = W_full[INT_TOKEN_IDS].astype(np.float32)  # (1000, d)
    norm_w = hf.model.norm.weight.detach().cpu().numpy().astype(np.float32)
    eps = float(hf.model.norm.variance_epsilon)
    np.savez(
        params_path,
        W_int=W_int,
        norm_w=norm_w,
        eps=np.float32(eps),
        int_token_ids=INT_TOKEN_IDS,
    )
    del hf, W_full
    print(
        f"Saved: {params_path}  (W_int {W_int.shape}, norm_w {norm_w.shape}, eps={eps:g})"
    )


# %% Apply logit lens to all-layer dynamics activations
def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Llama-style RMSNorm along the last axis."""
    rms = np.sqrt((x**2).mean(axis=-1, keepdims=True) + eps)
    return weight * (x / rms)


def logit_lens_probs(h: np.ndarray) -> np.ndarray:
    """h: (..., d) hidden state.  Returns (..., 1000) integer-token probs.

    Equivalent to softmax(z)[INT_TOKEN_IDS] / sum(softmax(z)[INT_TOKEN_IDS])
    when z = lm_head(norm(h)) over the full vocabulary — the absent rows
    cancel out, so we only need the 1000 integer-token unembedding rows.
    """
    z = rms_norm(h, norm_w, eps) @ W_int.T  # (..., 1000)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return p


cache_path = CACHE / "logit_lens_dynamics.npz"
if cache_path.exists():
    print(f"Loading cache: {cache_path}")
    d = np.load(cache_path)
    mu_lens, sig_lens = d["mu_lens"], d["sig_lens"]
else:
    print("Computing logit-lens (μ̂, σ̂) per layer × seed × t...")
    d_dyn = np.load(DATA / "dynamics.npz")
    H_dyn, P_dyn = d_dyn["h"], d_dyn["p"]  # H: (S, T, L, d)
    P_lens = logit_lens_probs(H_dyn.astype(np.float32))  # (S, T, L, 1000)
    mu_lens, sig_lens = emp_stats(P_lens)  # (S, T, L) each
    # transpose to (L, S, T) to match fig_layer_dynamics layout
    mu_lens = mu_lens.transpose(2, 0, 1).astype(np.float32)
    sig_lens = sig_lens.transpose(2, 0, 1).astype(np.float32)
    np.savez(cache_path, mu_lens=mu_lens, sig_lens=sig_lens)
    print(f"Saved: {cache_path}  (shape {mu_lens.shape})")

n_layers, n_seeds, n_t = mu_lens.shape
mu_avg = mu_lens.mean(axis=1)  # (L, T)
sig_avg = sig_lens.mean(axis=1)


# %% Sanity: L=15 logit lens must match the cached P_dyn-derived (μ̂, σ̂).
# Read the dynamics softmax from the shipped summary (fig2_dynamics.npz);
# fall back to the full dynamics.npz only if the summary isn't present.
_fig2_summary = DATA / "summary" / "fig2_dynamics.npz"
P_dyn = (
    np.load(_fig2_summary)["P_dyn"]
    if _fig2_summary.exists()
    else np.load(DATA / "dynamics.npz")["p"]
)
P_means_ref, P_stds_ref = emp_stats(P_dyn)  # (S, T)
P_mean_avg = P_means_ref.mean(0)
P_std_avg = P_stds_ref.mean(0)

mu_diff = np.abs(mu_avg[-1] - P_mean_avg).max()
sig_diff = np.abs(sig_avg[-1] - P_std_avg).max()
print(
    f"\nSanity (L=15 lens vs cached P_dyn): "
    f"max |Δμ̂|={mu_diff:.3f}, max |Δσ̂|={sig_diff:.3f}  "
    f"(should be ≪ 1 — both apply final norm + unembed)"
)


# %% Plot — same 4 panels as fig_layer_dynamics, but lens-based
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
ts = np.arange(n_t)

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
ax.set_title(f"A — μ̂ per layer  (logit lens, switch at t={N_PER_REGIME})")
plt.colorbar(im, ax=ax, label="μ̂")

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
ax.set_title("B — σ̂ per layer  (logit lens)")
plt.colorbar(im, ax=ax, label="σ̂")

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
ax.set_title("C — μ̂ trajectory: lens at select layers vs final softmax")
ax.legend(fontsize=7, ncol=4)

ax = axes[1, 1]
midpoint = (SWITCH[0] + SWITCH[2]) / 2
post = N_PER_REGIME
equilibrium_t = np.full(n_layers, np.nan)
for L in range(n_layers):
    after = mu_avg[L, post:] > midpoint
    if after.any():
        equilibrium_t[L] = int(np.argmax(after))
softmax_eq = int(np.argmax(P_mean_avg[post:] > midpoint))

ax.plot(np.arange(n_layers), equilibrium_t, "o-", color="C2", label="logit lens")
ax.axhline(
    softmax_eq, color="black", ls="--", lw=1, label=f"softmax-final ({softmax_eq})"
)
ax.axvline(LAYER, color="red", ls="--", alpha=0.5, label=f"layer {LAYER} (paper)")
ax.set_xlabel("layer")
ax.set_ylabel(f"positions until μ̂ > {midpoint:.0f}")
ax.set_title("D — equilibration time per layer (logit lens)")
ax.legend(fontsize=8)

plt.savefig(FIGURES / "ext_logit_lens.png", dpi=300, bbox_inches="tight")
maybe_show()


# %% Verification
print("\n=== Logit-lens layer dynamics summary ===")
print(f"  softmax-final equilibration: {softmax_eq} positions")
for L in range(n_layers):
    pre = mu_avg[L, 900:1000].mean()
    late = mu_avg[L, -100:].mean()
    sigpre = sig_avg[L, 900:1000].mean()
    siglate = sig_avg[L, -100:].mean()
    eq = equilibrium_t[L]
    eqs = f"{eq:4.0f}" if np.isfinite(eq) else "   -"
    print(
        f"  L{L:2d}:  μ̂ pre={pre:7.1f} late={late:7.1f}    "
        f"σ̂ pre={sigpre:6.1f} late={siglate:6.1f}    eq={eqs}"
    )
