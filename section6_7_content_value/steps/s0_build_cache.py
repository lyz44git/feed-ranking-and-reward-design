"""Step 0. Read the raw KuaiRand-Pure CSV files (read-only) and write a parquet cache inside this folder.

Run:  python steps/s0_build_cache.py
Only descriptive counts of the whole release are printed/saved (rows, users, dates); no outcome analysis.
"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

LOGS = {"random": "log_random_4_22_to_5_08_pure.csv", "std_pre": "log_standard_4_08_to_4_21_pure.csv",
        "std_post": "log_standard_4_22_to_5_08_pure.csv"}


def main():
    L.CACHE.mkdir(exist_ok=True)
    c = duckdb.connect()
    union = " union all ".join(
        f"select user_id, video_id, date, time_ms, is_click, is_like, is_follow, is_comment, is_forward, is_hate, "
        f"long_view, play_time_ms, duration_ms, is_rand, tab, '{k}' as src from read_csv_auto('{L.RAW / f}')"
        for k, f in LOGS.items())
    c.sql(f"""copy (select *, date_diff('day', date '2022-04-08', strptime(cast(date as varchar), '%Y%m%d')::date) as day
                    from ({union}) order by user_id, time_ms, video_id)
              to '{L.CACHE / 'events.parquet'}' (format parquet)""")
    c.sql(f"""copy (select video_id, author_id, video_type, upload_type, video_duration / 1000.0 as dur_s, music_type,
                           cast(tag as varchar) as tag,
                           coalesce(try_cast(split_part(cast(tag as varchar), ',', 1) as int), -1) as tag1,
                           (cast(tag as varchar) like '%,%') as multi_tag
                    from read_csv_auto('{L.RAW / 'video_features_basic_pure.csv'}') order by video_id)
              to '{L.CACHE / 'videos.parquet'}' (format parquet)""")
    c.sql(f"""copy (select * from read_csv_auto('{L.RAW / 'user_features_pure.csv'}') order by user_id)
              to '{L.CACHE / 'users.parquet'}' (format parquet)""")
    d = c.sql(f"""select src, count(*) n, count(distinct user_id) users, count(distinct video_id) videos,
                         min(date) d0, max(date) d1, sum((tab = 1)::int) main_tab
                  from '{L.CACHE / 'events.parquet'}' group by 1 order by 1""").df()
    v = c.sql(f"select count(*) n, sum(multi_tag::int) multi, sum((tag1 = -1)::int) no_tag, count(distinct tag1) tags from '{L.CACHE / 'videos.parquet'}'").df()
    print(d.to_string()); print(v.to_string())
    L.save_json({"logs": d.to_dict("records"), "videos": v.to_dict("records")[0]}, "descriptives.json", "release")


if __name__ == "__main__":
    main()
