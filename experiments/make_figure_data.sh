#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# make_figure_data.sh — regenerate ALL data behind the revised paper figures.
# Run from the repo root:   bash experiments/make_figure_data.sh
# Writes CSVs to figdata/ (created if missing). Each stage skips itself if
# its CSV already exists, so re-running after an interruption is cheap.
# Total wall time ~2-4 h on a workstation (N=100 arms dominate).
# ---------------------------------------------------------------------------
set -euo pipefail
mkdir -p figdata
PY=python

run() {  # run <outname> <cmd...>
  local out="figdata/$1.csv"; shift
  if [[ -s "$out" ]]; then echo "[skip] $out exists"; return; fi
  echo "=== $out ==="
  "$@"
  # run_ordering_study writes <out>.csv/.npz/_ref.npz next to --out
}

# ---- Fig 1(a): 5x5 finite-budget S=K sweep (exact reference) --------------
if [[ ! -s figdata/sweep_5x5.csv ]]; then
  echo "=== figdata/sweep_5x5.csv ==="
  ( cd experiments && $PY run_5x5.py )
  cp experiments/alg1_sk_sweep_5x5.csv figdata/sweep_5x5.csv
else echo "[skip] figdata/sweep_5x5.csv exists"; fi

# ---- Fig 1(b): 5x5 energy histograms (exact pmf + samplers) ----------------
if [[ ! -s figdata/energy_5x5.csv ]]; then
  echo "=== figdata/energy_5x5.csv ==="
  ( cd experiments && $PY plot_energy_distributions.py )
  cp experiments/fig_energy_distributions_5x5.csv figdata/energy_5x5.csv
else echo "[skip] figdata/energy_5x5.csv exists"; fi

# ---- Fig 2: ordering dose-response -----------------------------------------
# 5x5: signed beta axis (falsification arm included), exact reference
run ordering_5x5  $PY experiments/run_ordering_study.py --grid 5 \
    --K 20000 --S 20000 --seeds 3 \
    --betas -16 -4 0 1 2 4 16 32 64 --out figdata/ordering_5x5

# 10x10: the scaling statement (MCMC reference, cached after first stage)
run ordering_10x10 $PY experiments/run_ordering_study.py --grid 10 \
    --K 20000 --S 20000 --seeds 3 \
    --betas 0 4 16 32 64 --out figdata/ordering_10x10

# ---- Fig 3 (OPTIONAL, deferred): ESS/K vs N decay rates --------------------
# Not part of the current submission: the N=25 -> N=100 endpoint ratios
# (2.4x -> 18x) carry the scaling statement. Uncomment ONLY if a reviewer
# explicitly asks for intermediate-N evidence.
# for g in 6 7 8; do
#   run ordering_${g}x${g} $PY experiments/run_ordering_study.py --grid $g \
#       --K 20000 --S 20000 --seeds 3 \
#       --betas 0 16 --out figdata/ordering_${g}x${g}
# done

echo
echo "Done. Send back: figdata/*.csv  (plus figdata/*_ref.npz if you want me"
echo "to re-derive reference moments)."
