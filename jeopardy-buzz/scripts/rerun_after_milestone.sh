#!/usr/bin/env bash
# Partial rerun for the final report. Reuses the trained Qwen, its graded answers and R-Tuning from the Dec 11 run
# and redoes only what changed: hidden states at all three reading spots, the layer sweep, the buzz heads,
# the self-rated confidence baseline, and the tables.
#
#   bash scripts/rerun_after_milestone.sh 2>&1 | tee pipeline_log_v2.txt
#
# New results go to results_v2/, so results/ from Dec 11 stays as it is. Safe to run again after a crash.
# If runs/ is gone, the same command does the full run instead (about 1.5 hours on an L4 last time).
set -euo pipefail
cd "$(dirname "$0")/.."
export WORK=${WORK:-runs}
OLD=${OLD_RESULTS:-results}
export RESULTS=${RESULTS:-results_v2}
if [[ "$RESULTS" == "$OLD" ]]; then echo "RESULTS must differ from $OLD, or the Dec 11 results get overwritten"; exit 1; fi

echo "What can be reused:"
for f in answer_model/train_args.json answer_model/graded/dev.jsonl answer_model/graded/test.jsonl \
         answer_model/graded/train_b.jsonl rtuning/graded/test.jsonl; do
  if [[ -f $WORK/$f ]]; then echo "  found    $WORK/$f"; else echo "  MISSING  $WORK/$f (will be redone)"; fi
done
# Graded answers belong to one trained model. Never mix old answers with a freshly trained one.
if [[ ! -f $WORK/answer_model/train_args.json && -d $WORK/answer_model/graded ]]; then
  echo "The trained Qwen is missing but its old answers are here. Retraining gives a slightly different model, so"
  echo "move $WORK somewhere else first (mv $WORK ${WORK}_old) and run this again for a clean full run."
  exit 1
fi

mkdir -p "$RESULTS/preds"
# The instruct model's ratings only depend on the answers, so they can be reused if the answers are.
if [[ -f $WORK/answer_model/graded/test.jsonl && -f $OLD/preds/verbalized.jsonl && ! -f $RESULTS/preds/verbalized.jsonl ]]; then
  cp "$OLD/preds/verbalized.jsonl" "$RESULTS/preds/verbalized.jsonl"
fi

bash scripts/run_pipeline.sh

# Everything needed for the report, plus the trained adapter so it is not lost when the VM is deleted.
python - "$RESULTS" "$WORK" <<'PY'
import sys, zipfile
from pathlib import Path
res, work = map(Path, sys.argv[1:])
files = [p for p in res.rglob("*") if p.is_file()] + [work / "data/stats.json"]
files += list(work.glob("answer_model/graded/*.jsonl")) + list(work.glob("rtuning/graded/*.jsonl"))
files += [p for p in (work / "answer_model").glob("*") if p.is_file()] + [work / "answer_model/feats_spots/best_layer.json"]
with zipfile.ZipFile("final_outputs_v2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        if p.exists():
            z.write(p)
print("wrote final_outputs_v2.zip: download it (and pipeline_log_v2.txt) BEFORE stopping the VM")
PY
