# Entry 06 — Paper Fig 3C via their pipeline

End-to-end reproduction attempt of Sarfati et al. 2026 Fig 3C using the
authors' own committed code at `~/projects/shape-of-beliefs-fork` (not
this repo's reimplementation).

Result: their public pipeline produces kernel-interpolation cosines
~0.3–0.6 below the values plotted in Fig 3C, even though test accuracy,
Gram-matrix top-3 fraction, and qualitative U-shape all match. See
`NOTEBOOK.md` "Paper Fig 3C kernel-interp values are not reproducible".

## Files

- `run_fig3c.py` — the kernel-Gram interpolation logic, copied verbatim
  from cells in `shape-of-beliefs-fork/figures/figure_linear_field_probe.ipynb`.
  Reads `linear_probe_layer15.pt`, runs leave-one-out interpolation at
  μ_t ∈ {350, 450, 550, 650}, prints cos vs paper.
- `linear_probe_layer15.pt` — the trained probe weights from their
  `linear_field_probes.py --layer 15` run on the remote 4090. Includes
  weights, train/test accuracy, per-dataset accuracy, cosine matrix,
  eigenvalues, etc. (their full saved dict.)
- `acts.log` — stdout from their `sequences_to_activations.py` run
  for all 9 μ datasets (logs model load + per-batch progress).

## Reproducing from scratch

The activations themselves (~24 GB, 17 sites × 9 datasets) are not
committed. They live archived at:
`/Volumes/Seagate 2TB/shape-of-beliefs-fork-replication-2026-05-14/`

To reproduce:

1. `git clone` the fork repo, sync its `data/sequences/*.jsonl`.
2. Provision a 4090 with `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`.
3. `pip install transformers seaborn scikit-learn scipy numpy>=2`.
4. `huggingface-cli login` (Llama-3.2-1B is gated).
5. **Edit** `sequences_to_activations.py`: `BATCH_SIZE = 2` (memory only;
   activations are bit-identical to `BATCH_SIZE = 10`). This is the only
   modification to their code.
6. For each μ ∈ {300, 350, ..., 700}:
   `python sequences_to_activations.py --dataset-name gaussian_m{μ}_s100_l1000_n10`
7. `python linear_field_probes.py --layer 15`
8. `python run_fig3c.py`

Expected output:

```
μ_t   cos       paper
350   0.364     0.78
450   0.007     0.55
550   -0.053    0.62
650   0.230     0.85
```
