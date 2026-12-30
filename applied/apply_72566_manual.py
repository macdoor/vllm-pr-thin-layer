import ast

V = "/usr/local/lib/python3.14/dist-packages/vllm"
p = f"{V}/v1/worker/gpu/warmup.py"
s = open(p).read()

# 72566 hunk (等价改写): spread 分支里 max_num_reqs 受 max_num_active_seqs 限幅
old = """    if spread_prefills:
        num_requested = _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, 1)
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = num_requested < model_runner.max_num_reqs
    num_decode_reqs = int(with_decode)
"""
new = """    if spread_prefills:
        # The scheduler admits at most max_num_active_seqs requests into a step.
        max_num_reqs = model_runner.max_num_reqs
        max_num_active_seqs = model_runner.scheduler_config.max_num_active_seqs
        if max_num_active_seqs is not None:
            max_num_reqs = min(max_num_reqs, max_num_active_seqs)
        num_requested = _cap_num_warmup_reqs(model_runner, max_num_reqs, 1)
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = num_requested < max_num_reqs
    num_decode_reqs = int(with_decode)
"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
# 后续 max_prefill_reqs 行也用限幅后的值
old2 = "    max_prefill_reqs = model_runner.max_num_reqs - num_decode_reqs\n"
new2 = "    max_prefill_reqs = max_num_reqs - num_decode_reqs\n"
if s.count(old2) == 1:
    s = s.replace(old2, new2)
ast.parse(s)
open(p, "w").write(s)
print("72566 warmup.py: max_num_active_seqs cap applied, count=",
      s.count("max_num_active_seqs"))
print("ALL THIN-LAYER PATCHES APPLIED")
