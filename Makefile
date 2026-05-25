PY := uv run python

.PHONY: all sweeps summary paper extensions figures clean clean-all

# ---- default: render figures from committed caches (CPU-only) -------------
# Each figure script loads a cached intermediate (cache/*.npz,
# data/summary/*.npz) and skips the expensive activation/steering passes.
# No GPU or model download needed. Run `make all` to regenerate the caches
# themselves from scratch (that path DOES need a GPU + Llama-3.2-1B).

figures: paper extensions

# ---- full regeneration (requires GPU + meta-llama/Llama-3.2-1B) -----------
# Sweeps → summaries → figures. Run `make clean` first to force figures to
# re-render after the caches change.

all: summary
	$(MAKE) figures

sweeps: data/sweeps.stamp

data/sweeps.stamp: 00_sweeps.py lib.py
	$(PY) 00_sweeps.py
	@touch $@

# Reduce the big (~44 GB) sweep files to small summary caches. CPU-only, but
# needs ~17 GB RAM for one file at a time. Sentinel target = fig1_subsample.
summary: data/summary/fig1_subsample.npz

data/summary/fig1_subsample.npz: 0a_summarize.py lib.py data/sweeps.stamp
	$(PY) 0a_summarize.py

# ---- figure groups --------------------------------------------------------

paper: figures/fig1b_belief_manifolds.png \
       figures/fig1c_softmax_inpca.png \
       figures/fig1d_softmax_marginals.png \
       figures/fig2_dynamics.png \
       figures/fig3_lfp.png \
       figures/fig4_field_geometry.png \
       figures/fig5_steering.png \
       figures/fig6_field_steering.png \
       figures/fig7_mixture.png

extensions: figures/ext_layers.png \
            figures/ext_layer_dynamics.png \
            figures/ext_logit_lens.png \
            figures/note_07_fig3c_investigation.png

# ---- paper figure rules ---------------------------------------------------
# Each rule depends only on its script + lib.py, NOT on the sweep data — so
# `make figures` renders from the committed caches. If a cache is missing,
# the script itself falls back to its GPU / large-data path.

figures/fig1b_belief_manifolds.png figures/fig1c_softmax_inpca.png figures/fig1d_softmax_marginals.png: \
        01_fig1.py lib.py
	$(PY) 01_fig1.py

figures/fig2_dynamics.png: 02_fig2.py lib.py
	$(PY) 02_fig2.py

figures/fig3_lfp.png: 03_fig3_lfp.py lib.py
	$(PY) 03_fig3_lfp.py

figures/fig4_field_geometry.png: 04_fig4_field_geometry.py lib.py figures/fig3_lfp.png
	$(PY) 04_fig4_field_geometry.py

figures/fig5_steering.png: 05_fig5_steering.py lib.py
	$(PY) 05_fig5_steering.py

figures/fig6_field_steering.png: 06_fig6_field_steering.py lib.py figures/fig3_lfp.png
	$(PY) 06_fig6_field_steering.py

figures/fig7_mixture.png: 07_fig7_mixture.py lib.py
	$(PY) 07_fig7_mixture.py

# ---- extension figure rules -----------------------------------------------

figures/ext_layers.png: 08_layers.py lib.py
	$(PY) 08_layers.py

figures/ext_layer_dynamics.png: 09_layer_dynamics.py lib.py
	$(PY) 09_layer_dynamics.py

figures/ext_logit_lens.png: 10_logit_lens.py lib.py
	$(PY) 10_logit_lens.py

figures/note_07_fig3c_investigation.png: notebook/07_fig3c_investigation.py lib.py figures/fig3_lfp.png
	$(PY) notebook/07_fig3c_investigation.py

# ---- maintenance ----------------------------------------------------------
# `clean` removes only the rendered figures — they re-render from the
# committed caches on CPU. `clean-all` also wipes cache/ and data/, after
# which a full `make all` (GPU) is needed to rebuild everything.

clean:
	rm -rf figures

clean-all:
	rm -rf figures cache data
