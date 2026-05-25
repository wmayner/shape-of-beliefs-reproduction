"""Stage 00 — all data sweeps in one script.

This script generates every dataset that downstream figure
scripts depend on, writing them to `data/`:

  • data/vary_mu.npz       — μ-sweep at σ=100, μ ∈ {300, 350, …, 700}
  • data/vary_sigma.npz    — σ-sweep at μ=500, σ ∈ {10, …, 200}
  • data/dynamics.npz      — distribution-switch dynamics (N(300,100)→N(700,100))
  • data/grid_mu_sigma.npz — 5×5 ground-truth grid for the Fig 7 mixture test

Each sub-sweep is skipped if its output file already exists. The model is
loaded only once and only when any output is missing.

Run on a CUDA GPU; total runtime is ~25 min on an RTX A5000.
"""

# %% Imports
import numpy as np
from tqdm import tqdm

from lib import (
    BATCH_SIZE,
    DATA,
    MUS,
    N_PER_REGIME,
    N_SEEDS_DYN,
    SIGMAS,
    SWITCH,
    load_model,
    make_prompt,
    make_run_batch,
    sweep,
)

# %% Output paths
P_VARY_MU = DATA / "vary_mu.npz"
P_VARY_SIGMA = DATA / "vary_sigma.npz"
P_DYNAMICS = DATA / "dynamics.npz"
P_GRID = DATA / "grid_mu_sigma.npz"

# Grid (Fig 7 ground truth) — non-axis cells in (μ, σ); the pure-axis
# rows/columns are already covered by the 1D sweeps.
GRID_MUS = np.array([350, 425, 500, 575, 650])
GRID_SIGMAS = np.array([30, 60, 100, 140, 180])
N_SEEDS_GRID = 5

# %% Load model only once and only if anything is missing
need_model = not all(p.exists() for p in (P_VARY_MU, P_VARY_SIGMA, P_DYNAMICS, P_GRID))
if need_model:
    model, tok, int_ids, comma_id = load_model()
    run_batch = make_run_batch(model, tok, int_ids, comma_id)

    # Smoke test on a 2-prompt batch before launching long sweeps
    h_test, p_test = run_batch([
        make_prompt(500, 100, seed=0),
        make_prompt(500, 100, seed=1),
    ])[0]
    print(f"hidden shape: {h_test.shape}  (k positions × n_layers × d_model)")
    print(f"probs shape:  {p_test.shape}  (k × 1000 integer tokens)")
    emp_mean = (p_test[-1] * np.arange(1000)).sum()
    print(f"final-position empirical mean: {emp_mean:.1f}  (target 500)")
else:
    run_batch = None
    print("All sweep outputs already exist in data/; skipping model load.")


# %% μ-sweep (paper: μ ∈ {300, …, 700} at σ=100)
# When the cache exists we skip the `sweep()` call entirely — it would
# otherwise load 12 GB of activations into RAM that we don't actually need
# here. The figure scripts load the data themselves, one at a time.
if P_VARY_MU.exists():
    print(f"Cache exists: {P_VARY_MU}  (delete to regenerate)")
else:
    mu_configs = [(int(m), 100, int(m)) for m in MUS]
    sweep(run_batch, mu_configs, "mu", P_VARY_MU)
    print(f"Saved {P_VARY_MU} ({len(MUS)} configs × {N_SEEDS_DYN} seeds)")


# %% σ-sweep (paper: σ ∈ {10, …, 200} at μ=500)
if P_VARY_SIGMA.exists():
    print(f"Cache exists: {P_VARY_SIGMA}  (delete to regenerate)")
else:
    sig_configs = [(500, int(s), int(s)) for s in SIGMAS]
    sweep(run_batch, sig_configs, "sigma", P_VARY_SIGMA)
    print(f"Saved {P_VARY_SIGMA} ({len(SIGMAS)} configs × {N_SEEDS_DYN} seeds)")


# %% Dynamics (Fig 2: switch N(μ₁,σ₁) → N(μ₂,σ₂) midway)
def make_switch_prompt(seed: int = 0):
    rng = np.random.default_rng(seed)
    xs1 = np.clip(
        rng.normal(SWITCH[0], SWITCH[1], N_PER_REGIME).round(), 0, 999
    ).astype(int)
    xs2 = np.clip(
        rng.normal(SWITCH[2], SWITCH[3], N_PER_REGIME).round(), 0, 999
    ).astype(int)
    xs = np.concatenate([xs1, xs2])
    return ",".join(str(x) for x in xs), xs


if P_DYNAMICS.exists():
    print(f"Cache exists: {P_DYNAMICS}  (delete to regenerate)")
else:
    assert run_batch is not None  # need_model was True since P_DYNAMICS missing
    print(
        f"Running {N_SEEDS_DYN} dynamics sequences ({2 * N_PER_REGIME} numbers each)..."
    )
    DYN_BATCH = 2  # 2× longer than static prompts → smaller batch
    H_list, P_list, X_list = [], [], []
    seeds = list(range(N_SEEDS_DYN))
    for i in tqdm(range(0, len(seeds), DYN_BATCH), desc="dynamics"):
        seed_batch = seeds[i : i + DYN_BATCH]
        pairs = [make_switch_prompt(seed=s) for s in seed_batch]
        prompts = [p for p, _ in pairs]
        xs_batch = [x for _, x in pairs]
        results = run_batch(prompts)
        for (h_, p_), xs in zip(results, xs_batch):
            H_list.append(h_)
            P_list.append(p_)
            X_list.append(xs)

    H_dyn = np.stack(H_list).astype(np.float32)
    P_dyn = np.stack(P_list).astype(np.float32)
    X_dyn = np.stack(X_list).astype(np.int32)
    np.savez(P_DYNAMICS, h=H_dyn, p=P_dyn, x=X_dyn)
    print(f"Saved {P_DYNAMICS}: H {H_dyn.shape}, P {P_dyn.shape}, X {X_dyn.shape}")


# %% 5×5 (μ, σ) grid (Fig 7 ground truth)
if P_GRID.exists():
    print(f"Cache exists: {P_GRID}  (delete to regenerate)")
else:
    assert run_batch is not None  # need_model was True since P_GRID missing
    items = [
        (int(mu), int(sigma), int(seed))
        for mu in GRID_MUS
        for sigma in GRID_SIGMAS
        for seed in range(N_SEEDS_GRID)
    ]
    print(
        f"Grid has {len(items)} prompts "
        f"({len(GRID_MUS)}×{len(GRID_SIGMAS)} cells × {N_SEEDS_GRID} seeds)"
    )
    h_list, p_list = [], []
    mu_list, sig_list, seed_list, pos_list = [], [], [], []
    for i in tqdm(range(0, len(items), BATCH_SIZE), desc="grid_mu_sigma"):
        batch_items = items[i : i + BATCH_SIZE]
        prompts = [make_prompt(m, s, seed=sd) for m, s, sd in batch_items]
        results = run_batch(prompts)
        for (mu, sigma, sd), (h_, p_) in zip(batch_items, results):
            k = h_.shape[0]
            h_list.append(h_)
            p_list.append(p_)
            mu_list.extend([mu] * k)
            sig_list.extend([sigma] * k)
            seed_list.extend([sd] * k)
            pos_list.extend(range(k))

    H = np.concatenate(h_list).astype(np.float32)
    P = np.concatenate(p_list).astype(np.float32)
    MU = np.array(mu_list, dtype=np.int64)
    SIG = np.array(sig_list, dtype=np.int64)
    SEED_ARR = np.array(seed_list, dtype=np.int64)
    POS = np.array(pos_list, dtype=np.int64)
    np.savez(
        P_GRID,
        h=H,
        p=P,
        mu=MU,
        sigma=SIG,
        seed=SEED_ARR,
        pos=POS,
        grid_mus=GRID_MUS,
        grid_sigmas=GRID_SIGMAS,
        n_seeds=np.int64(N_SEEDS_GRID),
    )
    print(f"Saved {P_GRID}: H {H.shape}, P {P.shape}")

print("\n=== All sweeps complete ===")
for p in (P_VARY_MU, P_VARY_SIGMA, P_DYNAMICS, P_GRID):
    print(f"  {p.relative_to(DATA.parent)}  ({p.stat().st_size / 1e9:.1f} GB)")
