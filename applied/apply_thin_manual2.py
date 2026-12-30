import ast

V = "/usr/local/lib/python3.14/dist-packages/vllm"
ok = []

# 72566 已通过 git apply 部署 (warmup.py)
ok.append("72566 warmup.py: max_num_active_seqs=" +
          str(open(f"{V}/v1/worker/gpu/warmup.py").read().count("max_num_active_seqs")))

# 78579: 上游 5ec 树已经把 tl.load 移到 naive_block_assignment 之内 —— hunk1 等价已存在
p = f"{V}/model_executor/layers/fused_moe/fused_moe.py"
s = open(p).read()
already = ("    if not naive_block_assignment:\n"
           "        num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)\n"
           "        if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:\n"
           "            return\n") in s
if not already:
    raise SystemExit("78579 hunk1 NOT present - unexpected")
# hunk2/3: 参数 Optional 化
if "num_tokens_post_padded: torch.Tensor | None," not in s:
    s = s.replace("num_tokens_post_padded: torch.Tensor,\n",
                  "num_tokens_post_padded: torch.Tensor | None,\n")
    ast.parse(s); open(p, "w").write(s)
    ok.append("78579 fused_moe.py: param Optional 化补上")
else:
    ok.append("78579 fused_moe.py: 上游已含 Optional 签名, 无需改")

# 68196: flashinfer.py
p = f"{V}/v1/attention/backends/flashinfer.py"
s = open(p).read()
old = """        self.supports_draft_decode_metadata_update = (
            self.flashinfer_trtllm_api_decode_kernel
            == FlashInferDecodeKernel.TRTLLM_GEN
            and not self.use_dcp
        )"""
new = """        # so one trtllm-gen/XQA decode build serves every step (not DCP-local seq_lens).
        self.supports_draft_decode_metadata_update = (
            self.flashinfer_trtllm_api_decode_kernel
            in (FlashInferDecodeKernel.TRTLLM_GEN, FlashInferDecodeKernel.XQA)
            and not self.use_dcp
        )"""
assert s.count(old) == 1, f"68196 anchor: {s.count(old)}"
s = s.replace(old, new)
ast.parse(s)
open(p, "w").write(s)
ok.append("68196 flashinfer.py: XQA added to supports_draft_decode_metadata_update")

print("\n".join(ok))
print("ALL THIN-LAYER PATCHES APPLIED")
