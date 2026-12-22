# vllm-watcher

A single-file, zero-dependency terminal dashboard for a running [vLLM](https://github.com/vllm-project/vllm) server. It polls vLLM's Prometheus `/metrics` endpoint and gives you the numbers you actually look at while tuning or debugging, in one refreshing pane:

```text
vLLM Live Monitor  2026-12-22 09:28:27  |  My-Model  [ACTIVE]
Endpoint: http://127.0.0.1:8000/metrics
------------------------------------------------------------------------------
Throughput   Gen:  24.5 tok/s (10s:  24.5 | max:  80.1)   Prompt:    0.0 tok/s (10s:   0.0)
Requests     Running: 1   Waiting: 0   Done: 2685 stop / 85 len / 0 err   Preempt: 0
KV Cache     [###---------------------]  14.5%  (~31.9k / 220.3k tok)
Prefix Hit   Now:   idle   Cumulative:  92.6%  (143.15M / 154.65M tok)
Spec Decode  Now: len=2.85  accept=26.4%   Cumulative: len=4.34, accept=47.8%
Totals       Prompt: 154.65M tok   Generated: 3.58M tok
------------------------------------------------------------------------------
Host RAM     Avail:  9.57 / 57.38 GiB [OK, floor 4.0 GiB]   Swap: 5.75 / 8.00 GiB
Ctrl+C to exit.
```

(Sample output; your numbers and model name will differ.)

## Why not just Grafana?

If you already run Prometheus + Grafana, use that. This is for the case where you SSH into a box (or sit at a local workstation), want answers in a terminal in ten seconds, and don't want to stand anything up.

## Requirements

- Python 3.9+ (standard library only — nothing to `pip install`). Developed and tested on 3.14; older versions should work but are untested.
- A vLLM server with its OpenAI-compatible API running (it exposes `/metrics` by default)

Developed and tested against vLLM 0.35. Metric names have changed between vLLM versions; fields a given version doesn't expose will show as zero (and the Spec Decode line is hidden when speculative decoding metrics are absent). Issues and PRs for other versions are welcome.

## Quick start

```bash
git clone https://github.com/pixelbeep-boop/vllm-watcher.git
cd vllm-watcher
python3 vllm_watch.py --port 8000
```

## Configuration

Defaults live in a block at the top of [`vllm_watch.py`](vllm_watch.py); edit them once, or override any of them per run with a flag.

| Setting (top of file) | Flag | Default | Notes |
|---|---|---|---|
| `HOST` | `--host` | `127.0.0.1` | Where vLLM listens |
| `PORT` | `--port` | `8000` | vLLM's default port; match your `--port` |
| `METRICS_PATH` | — | `/metrics` | Prometheus endpoint path |
| — | `--url` | — | Full metrics URL; overrides host/port |
| `PEAKS_FILE` | — | `~/.cache/vllm-watch-peaks.json` | Where the max tok/s is persisted |
| `INTERVAL_S` | `--interval` | `2.0` | Refresh seconds |
| `MEM_FLOOR_GIB` | `--mem-floor` | `4.0` | Host "RAM available" warning floor (turns yellow within 2 GiB above it, red below it) |
| `KV_POOL_TOKENS` | `--kv-pool-tokens` | `0` (auto) | KV capacity in tokens for the `~used / total` readout. Auto-detected from vLLM's `cache_config_info` metric; set only to override |

Other flags: `--samples N` (exit after N refreshes), `--no-clear` (scrolling output, handy for logging), `--reset-max` (clear the saved peak).

## What the lines mean

- **Throughput** — generation and prompt tokens/sec computed from the counters' deltas. `10s` is a rolling 10-second average. `max` is the highest instantaneous generation rate ever seen for that model, saved to `PEAKS_FILE` so it survives restarts. Rates are clamped at zero, so restarting vLLM (which resets its counters) doesn't show negative throughput.
- **Requests** — currently running/waiting, plus lifetime finish reasons. `len` means the response was cut off by `max_tokens` (`finish_reason=length`). When `len` or `err` climbs after you start the monitor, a one-line notice appears (`+N`).
- **KV Cache** — percent of the KV cache in use, and an approximate token count against total capacity.
- **Prefix Hit** — prefix-cache hit rate for the last interval and cumulative. Only meaningful with `--enable-prefix-caching`.
- **Spec Decode** — speculative decoding: mean accepted length and token acceptance rate (interval and cumulative). Hidden if your server isn't using it.
- **Host RAM** — `MemAvailable` and swap from `/proc/meminfo`. This matters on unified-memory machines where the model and the OS share RAM. On non-Linux systems this line shows `n/a`; everything else works.

## Limitations

- Linux-only for the RAM line; no GPU memory readout (use `nvidia-smi` for that).
- Single server, single process. It reads aggregate counters, so throughput is the total across all concurrent requests.
- Peak tok/s is an interval measurement, not a benchmark; it can be influenced by the refresh interval.

## Development

```bash
python3 -m pip install pytest   # only needed for the tests
python3 -m pytest -q
```

## License

[Apache License 2.0](LICENSE).
