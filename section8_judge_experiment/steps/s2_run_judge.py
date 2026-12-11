"""Final experiment, step 2: run the judge once on every assigned prompt and on its mirrored-order twin.

Usage: python steps/s2_run_judge.py
Reads out/final/assignments.parquet; writes out/final/outputs.parquet (one row per prompt: the prompt, the two
label log-probabilities, the top token). Refuses to overwrite: the final experiment is run once.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import plan_constants as K  # noqa: E402
from s1_assign import check_plan  # noqa: E402

OUT = lib.ROOT / "out" / "final"


def main():
    h = check_plan(); f = OUT / "outputs.parquet"
    if f.exists():
        raise SystemExit("outputs exist; the final experiment is run once")
    log = lambda s: print(s, flush=True)
    p = pd.read_parquet(OUT / "assignments.parquet"); v = lib.load_videos()
    prompts = lib.prompts_for(p, v, K.WORDING, False) + lib.prompts_for(p, v, K.WORDING, True)
    log(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} plan {h} prompts {len(prompts)}")
    d = lib.run_judge(prompts, log=log, every=50)
    d["mirror"] = [False] * len(p) + [True] * len(p); d["pair_id"] = list(p.pair_id) * 2
    d.to_parquet(f)
    (OUT / "run_info.json").write_text(json.dumps({"plan_sha256": h, "model": lib.MODEL, "prompts": len(d),
        "seconds": d.attrs["seconds"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "wording": K.WORDING}, indent=1))
    log(f"done in {d.attrs['seconds']:.0f}s")


if __name__ == "__main__":
    main()
