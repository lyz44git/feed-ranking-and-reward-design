#!/bin/sh
# Run every step for one sample:  sh run_all.sh pilot   or   sh run_all.sh final
# (steps/s0_build_cache.py must have been run once; the final sample needs the hashed plan in place)
set -e
S=${1:-final}; PY=${PYTHON:-python3}
cd "$(dirname "$0")"; mkdir -p logs
for step in a1_randomization a1b_unseen_pool a2_value a3_adjust a4_decision a5_scale a6_user_mix b1_return; do
  echo "== $step ($S)"; $PY steps/$step.py --sample $S > logs/${S}_$step.log 2>&1
done
$PY steps/b1_return.py --sample $S --quality long_view      > logs/${S}_b1_return_long_view.log 2>&1
$PY steps/b1_return.py --sample $S --leave-one-out          > logs/${S}_b1_return_leave_one_out.log 2>&1
$PY steps/b1_return.py --sample $S --no-unseen-adjustment   > logs/${S}_b1_return_no_unseen_adjustment.log 2>&1
# needs cache/kuairand_1k/ (see README); users 0-999 only
$PY steps/b2_full_log_audit.py --sample $S                  > logs/${S}_b2_full_log_audit.log 2>&1
$PY steps/s9_figures.py --sample $S                         > logs/${S}_s9_figures.log 2>&1
echo done
