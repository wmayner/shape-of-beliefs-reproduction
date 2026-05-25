# notebook/ — supporting investigations

These scripts produce the evidence behind the blog post's appendix claims. Each is self-contained, reads from the shipped caches in `cache/`, and renders its own outputs.

## What's here

- **`01_adamw_vs_lbfgs.py`** — Supports the late-layer-anomaly appendix.
  Retrains the multiclass μ-probes with L-BFGS instead of AdamW + weight decay and re-measures the top-3 eigenvalue fraction of the probe-Gram matrix across layers. Shows the late-layer dip disappears under L-BFGS, evidence that the "anomaly" is partly an optimizer artifact. Runs in CPU seconds from cached probe data.

- **`07_fig3c_investigation.py`** — Supports the Fig 3C appendix. Produces **Fig A1** in the blog post.
  Systematically sweeps probe variants (multiclass vs OvR, centered vs raw, bias on/off, layer 14 vs 15, single-seed vs 5-seed averaged) × all four interpolation schemes from paper App D.3 (linear, geodesic, kernel-Gram at multiple λ values, and an eigenbasis reconstruction). No configuration matches the paper's Fig 3C cosine magnitudes.

- **`06_paper_fig3c_via_their_pipeline/`** — Supports the Fig 3C appendix.
  Verbatim re-run of the authors' kernel-Gram interpolation logic on their own released probe weights (`linear_probe_layer15.pt`), confirming that the kernel-interp cosines don't reproduce even from their pipeline. See the directory's own `README.md` for run details.
