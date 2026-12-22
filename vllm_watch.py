#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 paul michael mccown
"""vllm-watcher: a zero-dependency live terminal monitor for a vLLM server.

Polls vLLM's Prometheus `/metrics` endpoint and shows tokens/sec (with a
persisted all-time peak), request states, KV-cache and prefix-cache usage,
speculative-decoding acceptance, and host RAM/swap in one refreshing pane.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration — edit these defaults, or override per run with CLI flags.
# --------------------------------------------------------------------------- #
HOST = "127.0.0.1"          # where your vLLM server listens
PORT = 8000                 # vLLM's default is 8000 (`vllm serve ... --port N`)
METRICS_PATH = "/metrics"   # vLLM's Prometheus endpoint path
PEAKS_FILE = Path.home() / ".cache" / "vllm-watch-peaks.json"  # persisted max tok/s
INTERVAL_S = 2.0            # refresh interval in seconds
MEM_FLOOR_GIB = 4.0         # host RAM "available" warning floor (GiB)
KV_POOL_TOKENS = 0          # 0 = auto-detect from vLLM; set to override
# --------------------------------------------------------------------------- #

METRIC_LINE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)$"
)


# ----------------------------- peak persistence ----------------------------- #
def load_peaks(path: Path = PEAKS_FILE) -> dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_peaks(peaks: dict[str, float], path: Path = PEAKS_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(peaks, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # a read-only home must never break the monitor


# --------------------------------- metrics ---------------------------------- #
@dataclass
class Snapshot:
    ts: float
    model: str
    running: float
    waiting: float
    kv_pct: float
    kv_pool_tokens: int
    prompt_total: float
    gen_total: float
    prefix_hits: float
    prefix_queries: float
    has_spec: bool
    spec_drafts: float
    spec_draft_tokens: float
    spec_accepted: float
    preemptions: float
    req_stop: float
    req_length: float
    req_err: float
    mem: tuple[float, float, float, float] | None  # avail, total, swap_used, swap_total (GiB)


def read_meminfo() -> tuple[float, float, float, float] | None:
    """Return (avail, total, swap_used, swap_total) in GiB, or None if unavailable (non-Linux)."""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
    except (OSError, ValueError):
        return None
    gib = 1.0 / (1024.0 * 1024.0)
    swap_total = info.get("SwapTotal", 0) * gib
    swap_free = info.get("SwapFree", 0) * gib
    return (
        info.get("MemAvailable", 0) * gib,
        info.get("MemTotal", 0) * gib,
        max(0.0, swap_total - swap_free),
        swap_total,
    )


def parse_metrics(body: str, now: float, mem=None) -> Snapshot:
    """Turn a Prometheus text exposition into a Snapshot."""
    vals: dict[str, float] = {}
    finished: dict[str, float] = {}
    model = "unknown"
    kv_pool = 0

    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_LINE_RE.match(line)
        if not m:
            continue
        name, labels, raw = m.groups()
        val = float(raw)
        if labels and model == "unknown":
            mm = re.search(r'model_name="([^"]+)"', labels)
            if mm:
                model = mm.group(1).rsplit("/", 1)[-1]
        if name == "vllm:cache_config_info" and labels:
            km = re.search(r'kv_cache_size_tokens="(\d+)"', labels)
            if km:
                kv_pool = int(km.group(1))
        elif name == "vllm:request_success_total" and labels:
            rm = re.search(r'finished_reason="([^"]+)"', labels)
            if rm:
                finished[rm.group(1)] = finished.get(rm.group(1), 0.0) + val
        elif name.startswith("vllm:") and "_bucket" not in name and "_per_pos_" not in name:
            vals[name] = vals.get(name, 0.0) + val

    # vLLM >= 0.6-ish exposes kv_cache_usage_perc; older builds used gpu_cache_usage_perc.
    kv_frac = vals.get("vllm:kv_cache_usage_perc", vals.get("vllm:gpu_cache_usage_perc", 0.0))
    return Snapshot(
        ts=now,
        model=model,
        running=vals.get("vllm:num_requests_running", 0.0),
        waiting=vals.get("vllm:num_requests_waiting", 0.0),
        kv_pct=kv_frac * 100.0,
        kv_pool_tokens=kv_pool,
        prompt_total=vals.get("vllm:prompt_tokens_total", 0.0),
        gen_total=vals.get("vllm:generation_tokens_total", 0.0),
        prefix_hits=vals.get("vllm:prefix_cache_hits_total", 0.0),
        prefix_queries=vals.get("vllm:prefix_cache_queries_total", 0.0),
        has_spec="vllm:spec_decode_num_drafts_total" in vals,
        spec_drafts=vals.get("vllm:spec_decode_num_drafts_total", 0.0),
        spec_draft_tokens=vals.get("vllm:spec_decode_num_draft_tokens_total", 0.0),
        spec_accepted=vals.get("vllm:spec_decode_num_accepted_tokens_total", 0.0),
        preemptions=vals.get("vllm:num_preemptions_total", 0.0),
        req_stop=finished.get("stop", 0.0),
        req_length=finished.get("length", 0.0),
        req_err=finished.get("error", 0.0) + finished.get("abort", 0.0),
        mem=mem,
    )


def fetch_snapshot(url: str, timeout: float = 2.0) -> Snapshot:
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    return parse_metrics(body, time.monotonic(), read_meminfo())


# --------------------------------- rendering -------------------------------- #
def bar(pct: float, width: int = 24) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def fmt_int(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{int(n)}"


def rate(cur_total: float, old_total: float, dt: float) -> float:
    """Per-second rate; clamped at 0 so a server restart (counter reset) never goes negative."""
    return max(0.0, (cur_total - old_total) / dt) if dt > 0 else 0.0


def render(
    cur: Snapshot,
    prev: Snapshot | None,
    win_old: Snapshot | None,
    baseline_len: float,
    baseline_err: float,
    max_gen: float,
    url: str,
    mem_floor_gib: float,
    kv_pool_tokens: int,
    use_color: bool,
) -> str:
    c_reset = "\033[0m" if use_color else ""
    c_bold = "\033[1m" if use_color else ""
    c_cyan = "\033[36m" if use_color else ""
    c_green = "\033[32m" if use_color else ""
    c_yellow = "\033[33m" if use_color else ""
    c_red = "\033[31m" if use_color else ""

    dt = (cur.ts - prev.ts) if prev else 0.0
    inst_prompt = rate(cur.prompt_total, prev.prompt_total, dt) if prev else 0.0
    inst_gen = rate(cur.gen_total, prev.gen_total, dt) if prev else 0.0
    wdt = (cur.ts - win_old.ts) if win_old else 0.0
    avg_prompt = rate(cur.prompt_total, win_old.prompt_total, wdt) if win_old else 0.0
    avg_gen = rate(cur.gen_total, win_old.gen_total, wdt) if win_old else 0.0

    cum_prefix_pct = (cur.prefix_hits / cur.prefix_queries * 100.0) if cur.prefix_queries > 0 else 0.0
    dq = (cur.prefix_queries - prev.prefix_queries) if prev else 0.0
    dh = (cur.prefix_hits - prev.prefix_hits) if prev else 0.0
    inst_prefix = f"{max(0.0, dh) / dq * 100.0:5.1f}%" if dq > 0 else "  idle"

    delta_len = int(cur.req_length - baseline_len)
    delta_err = int(cur.req_err - baseline_err)
    len_str = (
        f"{c_yellow}{int(cur.req_length)} len (+{delta_len}){c_reset}"
        if delta_len > 0
        else f"{int(cur.req_length)} len"
    )
    err_str = (
        f"{c_red}{int(cur.req_err)} err (+{delta_err}){c_reset}"
        if delta_err > 0
        else f"{int(cur.req_err)} err"
    )

    kv_tok_str = ""
    if kv_pool_tokens > 0:
        kv_tok_str = f"  (~{fmt_int(cur.kv_pct / 100.0 * kv_pool_tokens)} / {fmt_int(kv_pool_tokens)} tok)"

    status_color = c_green if cur.running > 0 else c_cyan
    status_label = "ACTIVE" if cur.running > 0 else "IDLE"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"{c_bold}vLLM Live Monitor{c_reset}  {now_str}  |  {c_bold}{cur.model}{c_reset}  [{status_color}{status_label}{c_reset}]",
        f"Endpoint: {url}",
        "-" * 78,
        f"Throughput   Gen: {c_bold}{inst_gen:5.1f} tok/s{c_reset} (10s: {avg_gen:5.1f} | max: {c_cyan}{max_gen:5.1f}{c_reset})   "
        f"Prompt: {inst_prompt:6.1f} tok/s (10s: {avg_prompt:5.1f})",
        f"Requests     Running: {int(cur.running)}   Waiting: {int(cur.waiting)}   "
        f"Done: {int(cur.req_stop)} stop / {len_str} / {err_str}   Preempt: {int(cur.preemptions)}",
        f"KV Cache     {bar(cur.kv_pct)} {cur.kv_pct:5.1f}%{kv_tok_str}",
        f"Prefix Hit   Now: {inst_prefix}   Cumulative: {cum_prefix_pct:5.1f}%  "
        f"({fmt_int(cur.prefix_hits)} / {fmt_int(cur.prefix_queries)} tok)",
    ]

    if cur.has_spec:
        cum_len = 1.0 + cur.spec_accepted / cur.spec_drafts if cur.spec_drafts > 0 else 0.0
        cum_rate = cur.spec_accepted / cur.spec_draft_tokens * 100.0 if cur.spec_draft_tokens > 0 else 0.0
        dd = (cur.spec_drafts - prev.spec_drafts) if prev else 0.0
        da = (cur.spec_accepted - prev.spec_accepted) if prev else 0.0
        ddt = (cur.spec_draft_tokens - prev.spec_draft_tokens) if prev else 0.0
        inst_spec = (
            f"len={1.0 + da / dd:.2f}  accept={da / ddt * 100.0:4.1f}%" if dd > 0 and ddt > 0 else "idle"
        )
        lines.append(
            f"Spec Decode  Now: {inst_spec:<22}   Cumulative: len={cum_len:.2f}, accept={cum_rate:4.1f}%"
        )

    lines += [
        f"Totals       Prompt: {fmt_int(cur.prompt_total)} tok   Generated: {fmt_int(cur.gen_total)} tok",
        "-" * 78,
    ]

    if cur.mem is None:
        lines.append("Host RAM     n/a (reads /proc/meminfo; Linux only)")
    else:
        avail, total, swap_used, swap_total = cur.mem
        if avail < mem_floor_gib:
            mem_color, mem_tag = c_red, "BELOW FLOOR!"
        elif avail < mem_floor_gib + 2.0:
            mem_color, mem_tag = c_yellow, "TIGHT"
        else:
            mem_color, mem_tag = c_green, "OK"
        lines.append(
            f"Host RAM     Avail: {mem_color}{avail:5.2f} / {total:5.2f} GiB "
            f"[{mem_tag}, floor {mem_floor_gib:.1f} GiB]{c_reset}   Swap: {swap_used:.2f} / {swap_total:.2f} GiB"
        )

    if delta_err > 0:
        lines.append(f"{c_red}Alert: +{delta_err} failed/aborted requests since start — check your vLLM server logs.{c_reset}")
    elif delta_len > 0:
        lines.append(
            f"{c_yellow}Notice: +{delta_len} responses cut off by max_tokens (finish_reason=length). "
            f"The server is healthy; raise the client's max_tokens or shorten the output.{c_reset}"
        )
    lines.append("Ctrl+C to exit.")
    return "\n".join(lines)


# ----------------------------------- main ----------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST, help=f"vLLM host (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"vLLM port (default: {PORT})")
    parser.add_argument("--url", default=None, help="Full metrics URL; overrides --host/--port")
    parser.add_argument("--interval", type=float, default=INTERVAL_S, help=f"Refresh seconds (default: {INTERVAL_S})")
    parser.add_argument("--mem-floor", type=float, default=MEM_FLOOR_GIB,
                        help=f"Host RAM-available warning floor in GiB (default: {MEM_FLOOR_GIB})")
    parser.add_argument("--kv-pool-tokens", type=int, default=KV_POOL_TOKENS,
                        help="KV cache capacity in tokens (default: 0 = auto-detect from vLLM)")
    parser.add_argument("--samples", type=int, default=0, help="Exit after N samples (0 = run forever)")
    parser.add_argument("--reset-max", action="store_true", help="Clear the saved peak tok/s before starting")
    parser.add_argument("--no-clear", action="store_true", help="Scrolling output instead of a refreshing pane")
    args = parser.parse_args(argv)

    url = args.url or f"http://{args.host}:{args.port}{METRICS_PATH}"
    use_color = sys.stdout.isatty() and not args.no_clear

    window: deque[Snapshot] = deque()
    prev: Snapshot | None = None
    baseline_len = baseline_err = None
    peaks: dict[str, float] = {} if args.reset_max else load_peaks()
    if args.reset_max:
        save_peaks(peaks)
    count = 0

    try:
        while True:
            try:
                cur = fetch_snapshot(url)
                if baseline_len is None:
                    baseline_len, baseline_err = cur.req_length, cur.req_err
                window.append(cur)
                while len(window) > 2 and (cur.ts - window[0].ts) > 10.5:
                    window.popleft()
                win_old = window[0] if len(window) > 1 else prev

                if prev is not None and cur.ts - prev.ts >= 0.5:
                    inst_gen = rate(cur.gen_total, prev.gen_total, cur.ts - prev.ts)
                    if inst_gen > peaks.get(cur.model, 0.0):
                        peaks[cur.model] = round(inst_gen, 2)
                        save_peaks(peaks)

                kv_pool = args.kv_pool_tokens or cur.kv_pool_tokens
                out = render(
                    cur, prev, win_old, baseline_len, baseline_err,
                    peaks.get(cur.model, 0.0), url, args.mem_floor, kv_pool, use_color,
                )
                prev = cur
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                out = f"vLLM Live Monitor — {datetime.now().strftime('%H:%M:%S')}\nERROR reaching {url}: {exc}"

            if not args.no_clear and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            sys.stdout.write(out + "\n")
            if args.no_clear:
                sys.stdout.write("\n")
            sys.stdout.flush()

            count += 1
            if args.samples > 0 and count >= args.samples:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
