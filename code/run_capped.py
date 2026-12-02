"""Collect a run in chunks and stop at a spending cap.

Each chunk poses up to --chunk tasks that have no record yet, in the run's shuffled order, so every chunk covers all
categories and models. After each chunk the account's usage is read from OpenRouter, and the run stops once the
spending since its start reaches --cap dollars, or when nothing is left. Calls that failed for transient reasons are
retried at the end. Progress goes to --log. The API key is read from OPENROUTER_API_KEY, never from a file.

The usage that OpenRouter reports can lag by a chunk or two, so set the cap a little below the hard limit.

Usage: python3 run_capped.py --config config_partial.json --data data --run-id partial-1 --cap 19 [--concurrency 48]
"""
import argparse
import importlib.util
import shutil
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def usage():
    """Total usage of the account in dollars, or None if OpenRouter does not answer."""
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return float(json.load(r)["data"]["total_usage"])
        except Exception:
            time.sleep(10)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cap", type=float, required=True, help="dollars to spend at most, from the start of this run")
    ap.add_argument("--chunk", type=int, default=3000)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--log", default="run_progress.log")
    ap.add_argument("--mirror", help="a directory to copy this run's folder to after every chunk, such as a synced drive")
    a = ap.parse_args()

    def mirror():
        if a.mirror:
            src, dst = os.path.join(a.data, a.run_id), os.path.join(a.mirror, a.run_id)
            os.makedirs(dst, exist_ok=True)
            for name in os.listdir(src):
                shutil.copy2(os.path.join(src, name), os.path.join(dst, name))

    def log(msg):
        line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC  {msg}"
        with open(a.log, "a") as f:
            f.write(line + "\n")

    cfg = mc.load_config(a.config)
    if a.concurrency:
        cfg["concurrency"] = a.concurrency                 # agent and test case names do not depend on it
    u0 = usage()
    if u0 is None:
        log("cannot read the account's usage; not starting")
        return
    total = len(mc.build_tasks(cfg))
    log(f"start {a.run_id}: {total:,} tasks in the design, cap ${a.cap:.2f}, account usage ${u0:.2f}")
    t_start = time.time()
    try:
        while True:
            u = usage()
            spent = (u - u0) if u is not None else None
            if spent is not None and spent >= a.cap:
                log(f"cap reached: ${spent:.2f} spent; stopping")
                break
            done = mc.read_done(a.data)
            left = sum(1 for t in mc.build_tasks(cfg) if mc.task_key(t) not in done)
            if not left:
                break
            t0 = time.time()
            counts = mc.run(cfg, a.data, max_calls=a.chunk, run_id=a.run_id, quiet=True)
            n = sum(counts.values())
            u = usage()
            mirror()
            log(f"chunk: {n} tasks in {time.time() - t0:.0f} s; {dict(sorted(counts.items()))}; left {left - n:,}; "
                f"spent ${(u - u0) if u is not None else float('nan'):.2f}")
        for i in range(3):                                 # transient failures, retried at the end
            counts = mc.run(cfg, a.data, retry_failed=True, run_id=a.run_id, quiet=True)
            if not counts:
                break
            log(f"retry {i + 1}: {dict(sorted(counts.items()))}")
    except mc.Fatal as e:
        log(f"stopped: {e}")
        return
    mirror()
    u = usage()
    log(f"finished after {(time.time() - t_start) / 60:.0f} min; spent ${(u - u0) if u is not None else float('nan'):.2f}")


if __name__ == "__main__":
    main()
