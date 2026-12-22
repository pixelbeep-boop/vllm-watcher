import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vllm_watch as vw  # noqa: E402

BODY = """\
# HELP vllm:num_requests_running Number of requests running
vllm:num_requests_running{engine="0",model_name="org/My-Model"} 2.0
vllm:num_requests_waiting{engine="0",model_name="org/My-Model"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="org/My-Model"} 0.25
vllm:prompt_tokens_total{engine="0",model_name="org/My-Model"} 1000.0
vllm:generation_tokens_total{engine="0",model_name="org/My-Model"} 500.0
vllm:prefix_cache_hits_total{engine="0",model_name="org/My-Model"} 90.0
vllm:prefix_cache_queries_total{engine="0",model_name="org/My-Model"} 100.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="org/My-Model"} 7.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="org/My-Model"} 3.0
vllm:cache_config_info{block_size="16",kv_cache_size_tokens="220324",engine="0"} 1.0
"""


def test_parse_metrics_extracts_core_fields():
    s = vw.parse_metrics(BODY, now=1.0)
    assert s.model == "My-Model"
    assert (s.running, s.waiting) == (2.0, 1.0)
    assert s.kv_pct == 25.0
    assert s.kv_pool_tokens == 220324
    assert (s.req_stop, s.req_length, s.req_err) == (7.0, 3.0, 0.0)
    assert s.has_spec is False  # no spec-decode metrics in this body


def test_rate_never_goes_negative_after_server_restart():
    assert vw.rate(10.0, 5000.0, 2.0) == 0.0
    assert vw.rate(110.0, 10.0, 2.0) == 50.0
    assert vw.rate(5.0, 1.0, 0.0) == 0.0


def test_render_hides_spec_line_and_shows_max_and_na_ram():
    s = vw.parse_metrics(BODY, now=1.0, mem=None)
    out = vw.render(s, None, None, 3.0, 0.0, 42.5, "http://x/metrics", 4.0, s.kv_pool_tokens, False)
    assert "max:  42.5" in out
    assert "Spec Decode" not in out
    assert "n/a" in out
