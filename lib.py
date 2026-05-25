"""Shared constants, model loading, sweep helpers, and plotting utilities for
the shape-of-beliefs replication.

Numbered scripts (01_*, 02_*, ...) import from here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

INTERACTIVE = "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

# ---------------------------------------------------------------------------
# Paths (relative to this file so scripts work regardless of cwd)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"  # canonical, slow-to-regenerate data (sweeps, probes)
CACHE = ROOT / "cache"  # derived / intermediate analyses + figure summaries
FIGURES = ROOT / "figures"
DATA.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------

MODEL_NAME = "meta-llama/Llama-3.2-1B"
N_LAYERS = 16  # Llama-3.2-1B has 16 decoder layers; we capture all of them
LAYER = 15  # default plotting layer (paper notebook plots L15 in Fig 3B/C, Fig 4B)
N_NUMBERS = 1000  # numbers per static-sweep prompt (paper: 1000)
N_SEEDS = 10  # sequences per (μ, σ) config (paper: 10)
MIN_POS = 500  # keep com2num positions t ≥ MIN_POS (paper: 500 of 1000)
BATCH_SIZE = 5  # prompts per forward pass during sweeps
SEED = 0

MUS = np.arange(300, 701, 50)
SIGMAS = np.array([10, 20, 30, 50, 80, 100, 120, 150, 200])  # paper's 9 σ values

N_PER_REGIME = 1000
N_SEEDS_DYN = 10  # sequences for dynamics ensemble (paper: 10)
SWITCH = (300, 100, 700, 100)  # (μ₁, σ₁, μ₂, σ₂)


# ---------------------------------------------------------------------------
# Tokenizer + model loading
# ---------------------------------------------------------------------------


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def integer_token_ids_after_comma(tokenizer) -> np.ndarray:
    """Token IDs for integers 0..999 *as they appear after a comma in context*.

    Tokenizing "0,N" and taking the last token gives the in-context ID for N.
    """
    ids = np.empty(1000, dtype=np.int64)
    for n in range(1000):
        encoded = tokenizer.encode(f"0,{n}", add_special_tokens=False)
        ids[n] = encoded[-1]
    return ids


def load_tokenizer():
    """Return (tokenizer, INT_TOKEN_IDS, COMMA_TOKEN_ID)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    int_ids = integer_token_ids_after_comma(tok)
    n_unique = len(set(int_ids.tolist()))
    assert n_unique == 1000, f"Only {n_unique}/1000 integers map to unique tokens"
    comma_id = tok.encode(",", add_special_tokens=False)[0]
    return tok, int_ids, comma_id


def load_model(dev: str | None = None):
    """Return (model, tokenizer, INT_TOKEN_IDS, COMMA_TOKEN_ID)."""
    from nnsight import LanguageModel

    dev = dev or device()
    tok, int_ids, comma_id = load_tokenizer()
    print(f"Loading {MODEL_NAME} on {dev}...")
    model = LanguageModel(MODEL_NAME, device_map=dev, dtype=torch.float32)
    print(
        f"Loaded: {len(model.model.layers)} layers, "
        f"hidden_size={model.config.hidden_size}"
    )
    return model, tok, int_ids, comma_id


# ---------------------------------------------------------------------------
# Prompt + forward pass
# ---------------------------------------------------------------------------


def make_prompt(mu: float, sigma: float, n: int = N_NUMBERS, seed: int = 0) -> str:
    """Comma-separated integer samples from N(mu, sigma), clipped to [0, 999]."""
    rng = np.random.default_rng(seed)
    xs = np.clip(rng.normal(mu, sigma, n).round(), 0, 999).astype(int)
    return ",".join(str(x) for x in xs)


def make_run_batch(model, tok, int_token_ids, comma_token_id):
    """Return a closure that runs one batched forward pass and returns a list of
    (hidden, p_999) at com2num positions, one entry per prompt.

    Batching across prompts is required for GPU throughput — single-prompt
    inference is latency-bound and leaves the GPU under-utilised.  All
    prompts in a call must be the same length so we avoid padding overhead.
    """
    n_layers = len(model.model.layers)
    int_tids = np.asarray(int_token_ids)

    @torch.no_grad()
    def run_batch(prompts: list[str]):
        with model.trace(prompts):
            # `.output` for a Llama decoder layer is (B, T, d).  Earlier code
            # used `.output[0]` which strips the batch dim; that silently
            # worked for B=1 but drops all-but-first-prompt for B>1.
            hidden_all = torch.stack(
                [model.model.layers[L].output for L in range(n_layers)], dim=-2
            ).save()  # (B, T, n_layers, d)
            logits = model.lm_head.output.save()  # (B, T, V)

        h_all = hidden_all.detach().float().cpu().numpy()
        z_all = logits.detach().float().cpu().numpy()

        out = []
        for i, prompt in enumerate(prompts):
            input_ids = tok.encode(prompt, add_special_tokens=True)
            com_pos = [j for j, tid in enumerate(input_ids) if tid == comma_token_id]
            h = h_all[i, com_pos]  # (k, L, d)
            z = z_all[i, com_pos]  # (k, V)
            z = z - z.max(axis=-1, keepdims=True)
            p_full = np.exp(z)
            p_full /= p_full.sum(axis=-1, keepdims=True)
            p_999 = p_full[:, int_tids]
            p_999 /= p_999.sum(axis=-1, keepdims=True)
            out.append((h, p_999))
        return out

    return run_batch


def make_run_one(model, tok, int_token_ids, comma_token_id):
    """Single-prompt convenience wrapper around `make_run_batch`."""
    run_batch = make_run_batch(model, tok, int_token_ids, comma_token_id)

    def run_one(prompt: str):
        return run_batch([prompt])[0]

    return run_one


def make_run_batch_steered(model, tok, int_token_ids, comma_token_id, dev=None):
    """Return a closure that runs one batched forward pass with a steering
    intervention at `layer` and returns a list of `p_999` arrays.

    Steering adds `alpha * steer_vec` to the residual stream at layer
    `layer`'s output, broadcast across the batch and all sequence positions
    (matches the paper's `forward_from_layer` semantics: the entire L+1..N
    sub-network runs on the steered residual stream).
    """
    int_tids = np.asarray(int_token_ids)
    dev = dev or device()

    @torch.no_grad()
    def run_batch_steered(
        prompts: list[str],
        steer_vec,
        layer: int,
        alpha: float,
    ):
        sv = torch.as_tensor(steer_vec, dtype=torch.float32, device=dev)
        with model.trace(prompts):
            h_L = model.model.layers[layer].output
            model.model.layers[layer].output = h_L + float(alpha) * sv.view(1, 1, -1)
            logits = model.lm_head.output.save()  # (B, T, V)

        z_all = logits.detach().float().cpu().numpy()

        out = []
        for i, prompt in enumerate(prompts):
            input_ids = tok.encode(prompt, add_special_tokens=True)
            com_pos = [j for j, tid in enumerate(input_ids) if tid == comma_token_id]
            z = z_all[i, com_pos]
            z = z - z.max(axis=-1, keepdims=True)
            p_full = np.exp(z)
            p_full /= p_full.sum(axis=-1, keepdims=True)
            p_999 = p_full[:, int_tids]
            p_999 /= p_999.sum(axis=-1, keepdims=True)
            out.append(p_999)
        return out

    return run_batch_steered


def compute_centroids(
    H,
    labels,
    pos,
    layer: int = LAYER,
    min_pos: int = MIN_POS,
):
    """Per-label centroids at a specific layer, restricted to pos >= min_pos.

    Args:
        H: (N, n_layers, d) per-position hidden states
        labels: (N,) per-position class labels (e.g. μ values)
        pos: (N,) com2num position indices
        layer: which layer to take
        min_pos: minimum com2num position index to include

    Returns:
        centroids: dict {label: (d,) ndarray}
        matrix: (n_classes, d) ndarray sorted by ascending label
        unique_labels: (n_classes,) ndarray of sorted labels
    """
    mask = pos >= min_pos
    H_layer = H[mask, layer]
    lbls = labels[mask]
    unique_labels = np.array(sorted(np.unique(lbls)))
    matrix = np.empty((len(unique_labels), H.shape[-1]), dtype=np.float32)
    centroids: dict = {}
    for i, lbl in enumerate(unique_labels):
        m = lbls == lbl
        c = H_layer[m].mean(axis=0)
        centroids[lbl.item() if hasattr(lbl, "item") else lbl] = c
        matrix[i] = c
    return centroids, matrix, unique_labels


def spline_target_along_centroids(centroid_matrix: np.ndarray, alpha: float):
    """Piecewise-linear interpolation along a centroid chain.

    alpha = 0  → centroid_matrix[0]
    alpha = 1  → centroid_matrix[-1]
    alpha in between: convex combination of adjacent centroids.
    alpha > 1: linear extrapolation past the last segment (clamped to the
    final segment for safety).
    """
    n = len(centroid_matrix)
    u = float(alpha) * (n - 1)
    i = int(np.clip(np.floor(u), 0, n - 2))
    f = u - i
    return (1.0 - f) * centroid_matrix[i] + f * centroid_matrix[i + 1]


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------


def sweep(
    run_batch,
    configs,
    label_name: str,
    cache_path,
    n_seeds: int = N_SEEDS,
    batch_size: int = BATCH_SIZE,
):
    """Run forward passes for each (μ, σ, label) in configs × range(n_seeds),
    cache concatenated (h, p, label, seed, pos) arrays, and return them.

    `run_batch` accepts a list of same-length prompts and returns a list of
    (h, p_999) tuples.  When the cache exists, `run_batch` may be `None`.
    `cache_path` can be a Path or string; sweeps write to it and skip the
    forward pass if it already exists.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"Loading cache: {cache_path}")
        d = np.load(cache_path)
        return d["h"], d["p"], d[label_name], d["seed"], d["pos"]

    if run_batch is None:
        raise RuntimeError(f"{cache_path} missing and run_batch not provided")

    items = [
        (mu, sigma, lbl, seed) for mu, sigma, lbl in configs for seed in range(n_seeds)
    ]
    h_list, p_list, lbl_list, seed_list, pos_list = [], [], [], [], []
    for i in tqdm(range(0, len(items), batch_size), desc=cache_path.name):
        batch_items = items[i : i + batch_size]
        prompts = [make_prompt(m, s, seed=sd) for m, s, _, sd in batch_items]
        results = run_batch(prompts)
        for (mu, sigma, lbl, seed), (h_, p_) in zip(batch_items, results):
            k = h_.shape[0]
            h_list.append(h_)
            p_list.append(p_)
            lbl_list.extend([lbl] * k)
            seed_list.extend([seed] * k)
            pos_list.extend(range(k))

    h = np.concatenate(h_list).astype(np.float32)
    p = np.concatenate(p_list).astype(np.float32)
    lbl = np.array(lbl_list)
    seed_arr = np.array(seed_list)
    pos = np.array(pos_list)
    np.savez(cache_path, h=h, p=p, **{label_name: lbl}, seed=seed_arr, pos=pos)
    return h, p, lbl, seed_arr, pos


# ---------------------------------------------------------------------------
# Empirical stats + plotting helpers
# ---------------------------------------------------------------------------


def emp_stats(p):
    """(mean, std) of distribution(s) p over integers 0..999.

    Works for any leading shape: p of shape (..., 1000) → mean, std of shape (...).
    """
    grid = np.arange(1000)
    mean = (p * grid).sum(axis=-1)
    var = (p * (grid - mean[..., None]) ** 2).sum(axis=-1)
    return mean, np.sqrt(var)


def maybe_show():
    """plt.show() in interactive contexts; no-op when running headless."""
    if INTERACTIVE:
        plt.show()


def scatter3d(ax, X, c, cmap, *, title, axis_prefix="PC", elev=20, azim=-60):
    ax.scatter(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        c=c,
        cmap=cmap,
        alpha=0.5,
        s=6,
        edgecolor="none",
    )
    ax.set_title(title)
    ax.set_xlabel(f"{axis_prefix}1")
    ax.set_ylabel(f"{axis_prefix}2")
    ax.set_zlabel(f"{axis_prefix}3")
    ax.view_init(elev=elev, azim=azim)


def panel_pair(
    X_mu,
    X_sig,
    mu_norm,
    sig_norm,
    *,
    title_mu,
    title_sig,
    axis_prefix,
    savepath,
    elev=20,
    azim=-60,
):
    fig = plt.figure(figsize=(8, 3))
    scatter3d(
        fig.add_subplot(121, projection="3d"),
        X_mu,
        mu_norm,
        "cool",
        title=title_mu,
        axis_prefix=axis_prefix,
        elev=elev,
        azim=azim,
    )
    scatter3d(
        fig.add_subplot(122, projection="3d"),
        X_sig,
        sig_norm,
        "plasma",
        title=title_sig,
        axis_prefix=axis_prefix,
        elev=elev,
        azim=azim,
    )
    plt.tight_layout()
    # Pull the two 3D panels closer horizontally — tight_layout leaves a wide
    # gap because 3D bounding boxes include lots of empty cube whitespace.
    fig.subplots_adjust(wspace=-0.35)
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    maybe_show()


def color_norms(mu_labels, sig_labels):
    """Normalized colour scalars in [0, 1] for μ (linear) and σ (log) sweeps."""
    mu_norm = (mu_labels - 300) / 400
    sig_norm = (np.log(sig_labels) - np.log(20)) / (np.log(200) - np.log(20))
    return mu_norm, sig_norm
