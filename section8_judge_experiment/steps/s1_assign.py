"""Final experiment, step 1: sample the video pairs from non-pilot videos and draw the assignment.

Usage: python steps/s1_assign.py
Refuses to run unless design/analysis_plan.md matches the hash in logs/plan_hash.txt, and refuses to overwrite.
Writes out/final/assignments.parquet (pairs, truth, assignment) and out/final/assignment_summary.json.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import plan_constants as K  # noqa: E402

OUT = lib.ROOT / "out" / "final"


def check_plan():
    h = hashlib.sha256((lib.ROOT / "design" / "analysis_plan.md").read_bytes()).hexdigest()
    rec = (lib.ROOT / "logs" / "plan_hash.txt").read_text()
    if h not in rec:
        raise SystemExit("analysis plan does not match logs/plan_hash.txt")
    return h


def main():
    h = check_plan(); OUT.mkdir(parents=True, exist_ok=True); f = OUT / "assignments.parquet"
    if f.exists():
        raise SystemExit("assignments already drawn; not overwriting")
    v = lib.load_videos(); vf = v[~v.pilot]
    p = lib.assign(lib.sample_pairs(vf, K.N_CLEAR, K.N_TIE, K.SEED_PAIRS, K.CAP), K.SEED_ASSIGN)
    assert not (p.v1 % 5 == 0).any() and not (p.v2 % 5 == 0).any()
    p.to_parquet(f)
    import numpy as np
    cnt = np.bincount(np.r_[p.v1, p.v2]); cnt = cnt[cnt > 0]
    s = {"plan_sha256": h, "pairs": p.stratum.value_counts().to_dict(), "videos": int(len(cnt)),
         "eligible_final_videos": int(vf.eligible.sum()), "pairs_per_video": {str(k): int((cnt == k).sum()) for k in (1, 2, 3, 4)},
         "seed_pairs": K.SEED_PAIRS, "seed_assign": K.SEED_ASSIGN,
         "mean_abs_rate_gap": p.assign(g=(p.rate1 - p.rate2).abs()).groupby("stratum").g.mean().to_dict(),
         "v1_truth_share": p.groupby("stratum").v1_truth.mean().to_dict(),
         "balance": {fct: p.groupby("stratum")[fct].value_counts().unstack().to_dict("index") for fct in lib.FACTORS},
         "truth_first_share": p.groupby("stratum").truth_first.mean().to_dict(),
         "cue_on_truth_share": p[p.cued == 1].groupby("stratum").cue_on_truth.mean().to_dict()}
    (OUT / "assignment_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
