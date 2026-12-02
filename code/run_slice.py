"""Collect a run in slices that each fit a time limit, with one spending cap over all slices.

Each call poses tasks that have no record yet, in the run's shuffled order, for --seconds, then exits. A task still
waiting or in flight at that point leaves no record, and a later call poses it. Use it where a process cannot outlive
a time limit; where it can, run_capped.py collects in one go.

The account's usage at the run's first call is kept in <data>/<run-id>/cap_state.json, and a call refuses to start
once the spending since then reaches --cap dollars. The usage OpenRouter reports can lag a little, so set the cap
somewhat below the key's limit. After each call the run's folder is appended to --mirror, if given (a synced or
backed-up folder). The API key is read from OPENROUTER_API_KEY, never from a file.

Exit codes: 0 tasks are left, 2 nothing is left, 3 the cap is reached, 1 an error. The last line printed sums up.

Usage: python3 run_slice.py --config config_full.json --data data --run-id full-1 --cap 31 [--seconds 160]
           [--concurrency 64] [--batch 8000] [--retry-failed] [--mirror DIR] [--log run_progress.log]
"""
import time
T0 = time.time()
import argparse
import importlib.util
import json
import os
import shutil
import sys
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def usage(source, timeout=10, tries=2):
    """Dollars used so far: by this key ("key") or by the account ("credits"); None if OpenRouter does not answer."""
    path, field = ("/key", "usage") if source == "key" else ("/credits", "total_usage")
    req = urllib.request.Request("https://openrouter.ai/api/v1" + path,
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return float(json.load(r)["data"][field])
        except Exception:
            if i + 1 < tries:
                time.sleep(2)
    return None


def append_copy(src, dst):
    """Copy what src has beyond dst's length onto dst: responses and test cases are only ever appended to."""
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    if os.path.getsize(src) < have:
        raise RuntimeError(f"{dst} is longer than {src}; not mirroring")
    with open(src, "rb") as fi, open(dst, "ab") as fo:
        fi.seek(have)
        shutil.copyfileobj(fi, fo, 1 << 20)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--cap", type=float, required=True, help="dollars to spend at most, from the run's first call")
    ap.add_argument("--seconds", type=float, default=160, help="the call returns this long after it starts")
    ap.add_argument("--drain", type=float, default=12, help="no task starts in the last this many seconds")
    ap.add_argument("--batch", type=int, default=8000, help="tasks taken up per call at most")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--retry-failed", action="store_true", help="pose again the tasks that failed for transient reasons")
    ap.add_argument("--mirror", help="a folder to append this run's folder to after the call")
    ap.add_argument("--log", default="run_progress.log")
    a = ap.parse_args()
    stop = T0 + a.seconds

    def log(msg):
        with open(a.log, "a") as f:
            f.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC  {msg}\n")

    run_dir = os.path.join(a.data, a.run_id)
    os.makedirs(run_dir, exist_ok=True)
    state_path = os.path.join(run_dir, "cap_state.json")
    if os.path.exists(state_path):
        state = json.load(open(state_path))
    else:
        u0, source = usage("key"), "key"
        if u0 is None:
            u0, source = usage("credits"), "credits"
        if u0 is None:
            print("cannot read the usage from OpenRouter; not starting"); return 1
        state = dict(started=datetime.now(timezone.utc).isoformat(timespec="seconds"), source=source, usage_start=u0, cap=a.cap)
        json.dump(state, open(state_path, "w"), indent=1)
        log(f"start {a.run_id}: cap ${a.cap:.2f}, usage by {source} ${u0:.4f}")
    u = usage(state["source"])
    if u is None:
        print("cannot read the usage from OpenRouter; not starting"); return 1
    spent = u - state["usage_start"]
    if spent >= a.cap:
        log(f"cap reached: ${spent:.2f} spent of ${a.cap:.2f}; not starting")
        print(f"CAP spent ${spent:.2f} of ${a.cap:.2f}"); return 3

    cfg = mc.load_config(a.config)
    if a.concurrency:
        cfg["concurrency"] = a.concurrency                 # agent and test case names do not depend on it
    resp = os.path.join(run_dir, "responses.jsonl")
    if os.path.exists(resp) and os.path.getsize(resp):     # a line cut short by an earlier kill ends here
        with open(resp, "rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                with open(resp, "ab") as g:
                    g.write(b"\n")
    info = {}
    t1 = time.time()
    try:
        counts = mc.run(cfg, a.data, max_calls=a.batch, retry_failed=a.retry_failed, run_id=a.run_id, quiet=True,
                        deadline=stop - a.drain, hard_deadline=stop, info=info)
    except mc.Fatal as e:
        log(f"stopped: {e}"); print(f"FATAL {e}"); return 1
    t2 = time.time()
    if a.mirror:
        dst = os.path.join(a.mirror, a.run_id)
        os.makedirs(dst, exist_ok=True)
        for name in ("responses.jsonl", "test_cases.jsonl"):
            if os.path.exists(os.path.join(run_dir, name)):
                append_copy(os.path.join(run_dir, name), os.path.join(dst, name))
        for name in ("manifest.json", "cap_state.json"):
            if os.path.exists(os.path.join(run_dir, name)):
                shutil.copyfile(os.path.join(run_dir, name), os.path.join(dst, name))
    u2 = usage(state["source"], timeout=6, tries=1) if time.time() < stop + 6 else None
    spent2 = (u2 - state["usage_start"]) if u2 is not None else spent
    left = info.get("left", 0) - info.get("posed", 0)
    rate = info.get("posed", 0) / max(t2 - t1, 1e-9)
    msg = (f"{'retry' if a.retry_failed else 'slice'}: posed {info.get('posed', 0)} in {t2 - t1:.0f} s ({rate:.1f}/s), "
           f"{dict(sorted(counts.items()))}, not posed {info.get('unposed', 0)}; left {left:,}; "
           f"spent ${spent2:.2f} of ${a.cap:.2f}; call {time.time() - T0:.0f} s")
    log(msg); print(msg)
    return 2 if left == 0 else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)          # calls still in flight at the time limit would otherwise hold the process open
