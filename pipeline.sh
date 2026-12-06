#!/usr/bin/env bash
# Rebuild everything from public sources.  Usage: ./pipeline.sh <stage>   (stages below, or "all")
# Run from the repository root. Data go to data/raw and data/interim; results to results/; figures to report/.
# Download stages are polite and resumable (already-saved files are skipped); a full run takes several hours.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
LBL=data/labels/csrc_manipulation_phases.csv

decisions() {   # penalty decisions of the CSRC and its 36 regional bureaus (~1-2 h)
  $PY src/discover_channels.py
  $PY src/download_decisions.py
  $PY src/download_theme.py
  $PY src/download_attachments.py      # needs LibreOffice (soffice) and pdftotext for attachments
}

labels() {      # rule-based case table and name resolution; the LLM pass is optional (labels are shipped)
  $PY src/build_labels.py
  $PY src/prepare_llm_inputs.py
  if [[ "${RERUN_LLM:-0}" == "1" ]]; then
    $PY src/llm_extract.py             # needs ANTHROPIC_API_KEY
    $PY src/build_labels_llm.py        # rewrites data/labels/csrc_manipulation_phases.csv
    $PY src/label_audit_v5.py
  fi
}

market() {      # daily bars 2007-2026, shareholder counts, Dragon-Tiger list, control data (~2-4 h)
  $PY src/pull_market.py
  $PY src/pull_daily_sina.py
  $PY src/probe_sz.py
  $PY src/probe_sh.py
  $PY src/backfill_2007.py
  $PY src/backfill_aux.py
  $PY src/pull_control.py
  $PY src/build_control_features.py
}

features() {    # month-end features (only data available at each month-end) and the panel
  $PY src/features.py
  $PY src/features_tactics.py
  $PY src/tactics_daily.py
  $PY src/limit_events.py
  CTRL=1 MANIP_LABELS=$LBL PANEL_OUT=data/interim/panel_llm_ctrl.parquet $PY src/build_dataset.py
}

detect() {      # footprints of each phase, as-of models for all feature sets, the reported ensemble
  $PY src/validate_tactics.py
  for s in base base_tact tact manual manual_noctrl all; do
    REBUILD=$([[ $s == base ]] && echo 1 || echo 0) FEATSET=$s $PY src/backtest_v4.py
  done
  ENSEMBLE=base_tact,tact,base $PY src/final_score.py
}

robustness() {  # decision-cluster intervals, variants, event stocks, label types, decomposition, tradability
  $PY src/robustness_v5.py
  $PY src/cluster_doc_v5.py
  $PY src/label_types_v5.py
  $PY src/doc_ci_extra_v5.py
  $PY src/ci_final.py
  $PY src/early_warning.py           # how many later-penalised schemes were flagged while running
  $PY src/strategy_v4.py
  $PY src/strategy_nw_v5.py
}

figures() {     # figure data, figures and the project page; then: cd report && latexmk -xelatex main.tex
  $PY src/make_figdata.py
  $PY src/make_figures.py
  $PY docs/build_page.py
}

case "${1:-}" in
  decisions|labels|market|features|detect|robustness|figures) "$1" ;;
  all) decisions; labels; market; features; detect; robustness; figures ;;
  *) echo "usage: $0 {decisions|labels|market|features|detect|robustness|figures|all}"; exit 1 ;;
esac
