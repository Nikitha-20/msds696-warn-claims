"""Rerun the whole analysis from the raw files, in order.

Run from the course folder (the one holding code/ and data/):
    python3 code/run_all.py

Inputs (raw, downloaded 30 Oct 2026):  data/CO_WARN_2021.csv ... data/CO_WARN_2026.csv, data/COICLAIMS.csv
Each step reads only files written by the steps before it, so a fresh copy of the raw
files reproduces every number and chart in the final deck.
"""
import os, subprocess, sys, time

STEPS = [
    ("code/profile_warn.py",     "Week 2: normalise the six WARN sheets -> data/warn_notices_normalised.csv, data/weekly_warn_claims.csv"),
    ("code/dedupe_warn.py",      "Week 3: collapse filing lines to notices -> data/warn_notices_deduped.csv, data/weekly_warn_claims_v2.csv"),
    ("code/three_things_wk3.py", "Week 3: scale, lead time, big-notice weeks -> week3/wk3_findings.json + chart"),
    ("code/method_wk4.py",       "Week 4: 95-week holdout, every forecast -> week4/wk4_results.json, wk4_holdout_predictions.csv + chart"),
    ("code/recommend_wk5.py",    "Week 5: the one number, range, caveat checks -> week5/wk5_results.json + chart"),
    ("code/appendix_wk7.py",     "Week 7: appendix A1 seasonal-pattern check -> week7/Wk7_appendix_seasonal_check.png"),
    ("code/granger_wk8.py",      "Week 8: Granger test at lags 1-8, prewhitened cross-correlation, claims chart -> week8/"),
]

if not (os.path.isdir("code") and os.path.isdir("data")):
    sys.exit("Run this from the course folder, the one that holds code/ and data/.")
for d in ("week3", "week4", "week5", "week7", "week8"):
    os.makedirs(d, exist_ok=True)

for script, what in STEPS:
    print(f"\n=== {what}\n    python3 {script}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, script], stdout=subprocess.DEVNULL)
    if r.returncode:
        sys.exit(f"FAILED: {script} (exit {r.returncode}). Later steps depend on it, so stopping here.")
    print(f"    done in {time.time() - t:.0f}s")

print("\nAll steps finished. Headline check (should read 234.5 and 279.5):")
import json
o = json.load(open("week5/wk5_results.json"))["one_number"]
print(f"    simple forecast average miss: {o['baseline_mae']:.1f} claims a week")
print(f"    forecast with notices:        {o['warn_mae']:.1f} claims a week")
print(f"    difference: {o['diff']:+.1f}  (95% range {o['diff_ci'][0]:+.1f} to {o['diff_ci'][1]:+.1f})")
