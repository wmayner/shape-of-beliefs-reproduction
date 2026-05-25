# Belief manifolds, and how to steer along them

This is the code for my BlueDot Technical AI Safety Project, in which I reproduce a cool paper:

> [Sarfati et al. 2026, *The Shape of Beliefs: Geometry, Dynamics, and Interventions along Representation Manifolds of Language Models' Posteriors* (arXiv:2602.02315)](https://arxiv.org/abs/2602.02315)

Check out the writeup at **[willmayner.com/blog/shape-of-beliefs](https://willmayner.com/blog/shape-of-beliefs)**.


## Reproducing the figures

To regenerate figures using cached intermediate results, without a GPU:

```bash
uv sync

# Clone with LFS (the big summary files are stored via Git LFS)
git lfs install            # one-time per machine
git lfs pull                # fetches the ~1 GB data/summary/*.npz files

# Render all figures from the cached intermediates
make figures
```

To regenerate everything with the full pipeline (requires a GPU):

```bash
make all
```

## Layout

```
.
├── 00_sweeps.py                    All data sweeps (μ-sweep, σ-sweep, dynamics, 5×5 grid)
├── 0a_summarize.py                 Reduce big sweep files to small summary caches
├── 01_fig1.py – 07_fig7_mixture.py Paper Figs 1–7 (canonical top-level scripts)
├── 06_fig6_field_steering.py       Canonical Fig 6 — see blog post for the t·κ recipe
├── 08_layers.py                    Extension: per-layer decodability
├── 09_layer_dynamics.py            Extension: layer dynamics
├── 10_logit_lens.py                Extension: logit lens
├── lib.py                          Shared utilities (model loading, prompts, steering hook)
├── notebook/                       Supporting investigations cited in the blog post appendix
│                                   (L-BFGS comparison, Fig 3C variant sweep, running authors' pipeline)
├── figures/                        Figures
├── data/                           Probe cache + (regenerated locally) activation data
├── data/summary/                   Small summary files (LFS for the two big ones)
├── cache/                          Per-figure cached intermediates
└── references/                     Source paper PDF
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Thanks to [BlueDot Impact](https://bluedot.org/) for providing such an effective way to quickly get oriented and involved in the field of AI safety.

I also want to thank the wonderful BlueDot facilitators I've worked with, **Sandy Tanwisuth**, **Jess Bergs**, and **Katarina Slama**, for their support and advice.

And, of course, thanks to Sarfati et al. and the rest of the team at Goodfire for doing this cool work!
