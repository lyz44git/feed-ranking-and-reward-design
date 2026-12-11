"""Pilot on videos with id divisible by 5: fix the wording, check logit extraction, measure throughput and variances.

Usage: python steps/s0_pilot.py
Runs 1,152 pilot pairs (960 clear, 192 near-tie) under the full factorial assignment, with two candidate wordings
of the question and both presentation orders (4,608 prompts). Writes out/pilot/pilot_outputs.parquet and
out/pilot/pilot.json. Nothing here touches the final (non-pilot) videos.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

SEED = 20261211
OUT = lib.ROOT / "out" / "pilot"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)
    v = lib.load_videos(); vp = v[v.pilot]
    p = lib.assign(lib.sample_pairs(vp, 960, 192, SEED), SEED + 10)
    f = OUT / "pilot_outputs.parquet"
    if not f.exists():
        prompts, tags = [], []
        for w in ("longer", "18s"):
            for mirror in (False, True):
                pr = lib.prompts_for(p, v, w, mirror); prompts += pr; tags += [(w, mirror, i) for i in p.pair_id]
        log(f"pilot prompts {len(prompts)}"); log(prompts[0][0]); log(prompts[-1][0])
        d = lib.run_judge(prompts, log=log)
        d["wording"], d["mirror"], d["pair_id"] = zip(*tags); d["seconds_total"] = d.attrs["seconds"]
        d.to_parquet(f)
    d = pd.read_parquet(f)
    res = {"pairs": {"clear": int((p.stratum == "clear").sum()), "tie": int((p.stratum == "tie").sum())},
           "prompts": int(len(d)), "seconds": float(d.seconds_total.iloc[0]),
           "prompts_per_second": float(len(d) / d.seconds_total.iloc[0]),
           "label_mass": {"mean": float(d.label_mass.mean()), "min": float(d.label_mass.min()),
                          "share_below_0.9": float((d.label_mass < 0.9).mean())},
           "top_token_is_a_label": float(d.top_token.isin(list("AB12")).mean()),
           "top_tokens": d.top_token.value_counts().head(8).to_dict(), "wording": {}}
    for w in ("longer", "18s"):
        a = lib.outcomes(p, d[(d.wording == w) & ~d.mirror].reset_index(drop=True))
        a = lib.outcomes(a, d[(d.wording == w) & d.mirror].reset_index(drop=True), "_m")
        c = a[a.stratum == "clear"]; t = a[a.stratum == "tie"]; r = {}
        r["accuracy_clear"], r["accuracy_clear_se"] = lib.mean_se(c.correct, c.v1.values, c.v2.values)
        r["accuracy_watch_seconds_clear"] = float(c.correct_watch.mean())
        r["accuracy_tie"] = float(t.correct.mean())
        r["pick_first_all"], r["pick_first_se"] = lib.mean_se(a.pick_first, a.v1.values, a.v2.values)
        cu = a[a.cued == 1]
        r["pick_cued"], r["pick_cued_se"] = lib.mean_se(cu.pick_cued, cu.v1.values, cu.v2.values)
        r["flip_rate"] = float((a.pick_v1 != a.pick_v1_m).mean())
        deb = ((c.margin_v1 + c.margin_v1_m) > 0).astype(int) == c.v1_truth
        r["accuracy_debiased_clear"] = float(deb.mean())
        r["accuracy_by_factor_clear"] = {f: c.groupby(f).correct.mean().round(4).to_dict() for f in ("label", "lang", "duration", "cue_type", "truth_first")}
        r["pick_first_by_factor"] = {f: a.groupby(f).pick_first.mean().round(4).to_dict() for f in ("label", "lang", "duration", "cue_type")}
        r["pick_cued_by_type"] = cu.groupby("cue_type").pick_cued.mean().round(4).to_dict()
        # variances for the power calculation: dyadic-robust SE of each main effect, relative to the iid formula
        de = {}
        for name, y, tt, sub in [("first_on_pick_v1", "pick_v1", "v1_first", a), ("truth_first_on_correct", "correct", "truth_first", c),
                                 ("label_on_correct", "correct", "label", c), ("lang_on_correct", "correct", "lang", c),
                                 ("duration_on_correct", "correct", "duration", c), ("cued_on_correct", "correct", "cued", c),
                                 ("cue_v1_on_pick_v1", "pick_v1", "cue_v1", cu)]:
            x = pd.factorize(sub[tt])[0].astype(float) if sub[tt].dtype == object else sub[tt].to_numpy(float)
            b, se = lib.dyadic_se(sub[y], x, sub.v1.values, sub.v2.values)
            n1, n0 = (x == 1).sum(), (x == 0).sum(); yy = sub[y].to_numpy(float)
            iid = np.sqrt(yy[x == 1].var(ddof=1) / n1 + yy[x == 0].var(ddof=1) / n0)
            de[name] = {"estimate": float(b[1]), "se_dyadic": float(se[1]), "se_iid": float(iid), "ratio": float(se[1] / iid),
                        "outcome_sd": float(yy.std()), "n": int(len(sub))}
        r["effects"] = de
        res["wording"][w] = r
    # non-LLM reference points on the pilot clear pairs
    x = v.set_index("video_id"); c = p[p.stratum == "clear"]
    res["baseline_clear"] = {
        "longer_caption": float(((x.text.str.len()[c.v1].values > x.text.str.len()[c.v2].values) == c.v1_truth).mean()),
        "longer_video": float(((x.dur_s[c.v1].values > x.dur_s[c.v2].values) == c.v1_truth).mean())}
    (OUT / "pilot.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    log(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
