#!/bin/bash
# On every worker of the v4-32 of T3o (mbert-corpus): start or resume T3o, detached from ssh (experiments/t3o/protocol.md).
#   bash start_t3o.sh <leg>
# leg  main    t3-fw2optout-317m: one leg of 1,306,000 steps, WSD with a 1-sqrt cooldown over the last 266,000 (from
#              1,040,000) to 1e-6, the schedule of T3's branch and of v2; STOP_AT only for a float32 piece
#      smoke   the main leg's command as t3-fw2optout-317m-smoke-LEG_TAG to STOP_AT (default 300), a checkpoint every
#              CHECKPOINT_EVERY (default 100), eval at 200, system metrics every SYSTEM_METRICS_EVERY (default 100); a
#              second start resumes it
# The command is T3's (experiments/t3/start_t3.sh: shape 18 x 1152, 18 heads, GeGLU 2944, global attention every 3rd
# layer; tokenizer (a) in ~/mbert-t3-tokenizer; --attention-float32 --z-loss 1e-4 --nonfinite-diagnostics; batch 8 per
# chip, peak 4.8e-4 after 1,250 warmup steps, --url-blocklist hebban.nl) with v2's data (experiments/final-v2/start_v2.sh:
# --data-files-list ~/fw2optout_files.txt, the share of kept/train of stage_optout.py by v2's plan; --dataset-num-rows
# of ~/fw2optout_files.rows; --eval-file ~/fw2optout_heldout.parquet, v2's held-out, md5 34a7f646...) and its names.
# PRINT_RUN_SCRIPT=1 prints the trainer's script and starts nothing. A checkpoint in the run's bucket directory makes it
# a resume; one of another data setup is refused by the data state.
# Environment: COMMIT (required, ~/mbert-t3 must be at it), PY, STOP_AT, LEG_TAG (smoke), CHECKPOINT_EVERY (smoke),
# SYSTEM_METRICS_EVERY (smoke), COMPUTE_DTYPE (float32 for a piece after a burst; the fix and the z-loss stay), M.
set -euo pipefail
LEG=${1:?usage: start_t3o.sh main or smoke}
COMMIT=${COMMIT:?set COMMIT to the commit of branch t3}
PY=${PY:-\$HOME/mbert-jax/.venv/bin/python}
COMPUTE_DTYPE=${COMPUTE_DTYPE:-}
case $COMPUTE_DTYPE in ""|float32|bfloat16) ;; *) echo "COMPUTE_DTYPE must be float32 or bfloat16, not $COMPUTE_DTYPE"; exit 1 ;; esac
M=${M:-gs://t5-dutch-english-usc2/mbert}
T=$M/t3o
BASE=t3-fw2optout-317m
SHAPE="--hidden-size 1152 --num-layers 18 --num-heads 18 --intermediate-size 2944 --global-attn-every-n-layers 3"
FIX="--attention-float32 --z-loss 1e-4 --nonfinite-diagnostics"
# v2's held-out (gs://t5-dutch-english-usc2/mbert/final-v2/data/heldout/heldout.json); HELDOUT_MD5 is set only by the dry run
HELDOUT_MD5=${HELDOUT_MD5:-34a7f6469110115250c66f983f050eaa}
# sha256 of tokenizer.json of tokenizer (a) (scripts/build_tokenizer_v3.py, experiments/v3/protocol.md appendix)
TOKENIZER_SHA256=860167d4618eac7a7ce74c1646bda60f348c40efcb528c1cb000f4f3c200ed02
MAX=1306000; DECAY=266000; CHECKPOINT_EVERY_LEG=10000; EVAL_EVERY=25000; SYSTEM_EVERY=1000
case $LEG in
  main) RUN=$BASE; STOP=${STOP_AT:-} ;;
  smoke) RUN=$BASE-smoke-${LEG_TAG:?set LEG_TAG for a smoke run}; STOP=${STOP_AT:-300}
    CHECKPOINT_EVERY_LEG=${CHECKPOINT_EVERY:-100}; EVAL_EVERY=200; SYSTEM_EVERY=${SYSTEM_METRICS_EVERY:-100} ;;
  *) echo "leg must be main or smoke, not $LEG"; exit 1 ;;
esac
OUT=$T/$RUN
ROWS=$(cat ~/fw2optout_files.rows 2>/dev/null || echo NO_ROWS)

run_script() {
  cat <<EOF
cd ~/mbert-t3
TRACKIO_DIR=\$HOME/trackio TOKENIZERS_PARALLELISM=false PYTHONPATH=src $PY -u scripts/train_minimal.py --dataset fineweb2-nl-optout --dataset-config kept-train --tokenizer \$HOME/mbert-t3-tokenizer --use-packing --max-length 1024 $SHAPE --lr-schedule wsd --decay-steps $DECAY --decay-shape 1-sqrt --min-lr 1e-6 --weight-decay 0.01 --layer-norm-lr-factor 1.0 --log-every 10 --dataset-num-rows $ROWS --per-device-batch-size 8 --learning-rate 4.8e-4 --warmup-steps 1250 --max-steps $MAX${STOP:+ --stop-at-step $STOP}${COMPUTE_DTYPE:+ --compute-dtype $COMPUTE_DTYPE} --skip-nonfinite-updates $FIX --url-blocklist hebban.nl --checkpoint-every $CHECKPOINT_EVERY_LEG --checkpoint-dir $OUT/ckpt --wandb-project $RUN --wandb-run-name $RUN --tracking-sync-dir $OUT/tracking --system-metrics-every $SYSTEM_EVERY --eval-file \$HOME/fw2optout_heldout.parquet --eval-every $EVAL_EVERY --eval-batches 50 --data-files-list \$HOME/fw2optout_files.txt >> ~/logs/$RUN.log 2>&1
echo EXIT \$? > ~/logs/$RUN.exit
EOF
}

if [ -n "${PRINT_RUN_SCRIPT:-}" ]; then
  run_script
  exit 0
fi
# Each alternative in brackets, and none whose text holds another's (LEARNINGS, 14 Nov: a pgrep pattern can find itself)
pgrep -f '[t]rain_minimal.py|[f]inetune.py|[f]inetune_extra.py|[e]val_windows.py|[e]val_blimp_nl.py|[m]emtest.py|[v]erify_ckpt.py|[c]onvert_gcs_checkpoint.py|[t]ranslate.py|[s]ft_lora.py' > /dev/null && { echo "$(hostname): the TPU is in use"; exit 1; }
holders=$(sudo lsof -t /dev/accel* /dev/vfio/* 2>/dev/null | sort -u | tr '\n' ' ' || true)
[ -z "${holders// /}" ] || { echo "$(hostname): the TPU is held by: $holders"; exit 1; }
pgrep -f '[s]tage_optout.py|[b]locklist_scan.py' > /dev/null && { echo "$(hostname): a data step still runs"; exit 1; }
[ "$(git -C ~/mbert-t3 rev-parse HEAD)" = "$COMMIT" ] || { echo "$(hostname): ~/mbert-t3 is not at $COMMIT"; exit 1; }
[ -x "$(eval echo "$PY")" ] || { echo "$(hostname): no $PY"; exit 1; }
[ "$(sha256sum ~/mbert-t3-tokenizer/tokenizer.json 2>/dev/null | cut -d' ' -f1)" = $TOKENIZER_SHA256 ] || { echo "$(hostname): ~/mbert-t3-tokenizer is not tokenizer (a)"; exit 1; }
[ -s ~/fw2optout_files.txt ] || { echo "$(hostname): no ~/fw2optout_files.txt"; exit 1; }
while read -r f; do [ -s "$f" ] || { echo "$(hostname): ~/fw2optout_files.txt names $f, which is missing or empty"; exit 1; }; done < ~/fw2optout_files.txt
[[ $ROWS =~ ^[0-9]+$ ]] || { echo "$(hostname): no row count in ~/fw2optout_files.rows"; exit 1; }
[ "$(md5sum ~/fw2optout_heldout.parquet 2>/dev/null | cut -d' ' -f1)" = $HELDOUT_MD5 ] || { echo "$(hostname): ~/fw2optout_heldout.parquet is not v2's held-out"; exit 1; }
pkill -f "[s]ync_$RUN.sh" || true
mkdir -p ~/logs ~/trackio
rm -f ~/logs/$RUN.exit
if gsutil -q stat "$OUT/tracking/$RUN.db"; then
  rm -f ~/trackio/$RUN.db ~/trackio/$RUN.db-wal ~/trackio/$RUN.db-shm
  gsutil -q cp "$OUT/tracking/$RUN.db" ~/trackio/$RUN.db
fi
run_script > ~/run_$RUN.sh
cat > ~/sync_$RUN.sh <<EOF
w=\$(hostname | sed 's/.*-w-/w/')
while [ ! -f ~/logs/$RUN.exit ]; do gsutil -q cp ~/logs/$RUN.log $OUT/logs/\$w.log; sleep 300; done
gsutil -q cp ~/logs/$RUN.log $OUT/logs/\$w.log; gsutil -q cp ~/logs/$RUN.exit $OUT/logs/\$w.exit
EOF
setsid nohup bash ~/run_$RUN.sh > /dev/null 2>&1 < /dev/null &
setsid nohup bash ~/sync_$RUN.sh > /dev/null 2>&1 < /dev/null &
echo "started $RUN on $(hostname): ~/logs/$RUN.log, $OUT${STOP:+ (to $STOP)}${COMPUTE_DTYPE:+ in $COMPUTE_DTYPE}"
