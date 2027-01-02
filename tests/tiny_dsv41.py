"""A random-weight DeepSeek-V4.1 checkpoint small enough for a test: every structure of the release (pool owners and
readers, index sources, candidate blocks, Engram, carried mHC weights, DSpark drafter), a few MB."""
import json
import os

import torch
from safetensors.torch import save_file

TINY = dict(hidden_size=256, num_attention_heads=8, num_key_value_heads=1, head_dim=128, qk_rope_head_dim=32, q_lora_rank=128,
            o_groups=4, o_lora_rank=128, sliding_window=128, index_n_heads=4, index_head_dim=128, index_topk=16,
            num_hidden_layers=8, compress_ratios=[0, 8, 8, 8, 8, 8, 8, 8, 0, 0], kv_source_layer_ids=[1, 3],
            index_source_layer_ids=[1, 3, 5], candidate_source_layer_id=3, candidate_topk_blocks=4, candidate_block_size=8,
            hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, moe_intermediate_size=128, n_routed_experts=16,
            num_experts_per_tok=2, n_shared_experts=1, routed_scaling_factor=1.5, swiglu_limit=10.0, rms_norm_eps=1e-6,
            rope_theta=10000.0, compress_rope_theta=160000.0, vocab_size=512, scoring_func="sqrtsoftplus",
            topk_method="noaux_tc", tie_word_embeddings=False, max_position_embeddings=65536, hidden_act="silu",
            engram_layer_ids=[1], engram_max_ngram_size=3, engram_n_heads=2, engram_head_dim=32, engram_pad_token_id=2,
            engram_vocab_size=500, dspark_block_size=4, dspark_noise_token_id=3, dspark_markov_rank=32,
            dspark_target_layer_ids=[5, 6, 7], dspark_n_routed_experts=8, dspark_num_experts_per_tok=2,
            bos_token_id=0, eos_token_id=1)


def tokenizer(path, vocab):
    from tokenizers import Tokenizer, models
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)}, unk_token="t0")).save(path)


def make(out, seed=7, gain=1.0, **over):
    from exllamav3.modules.ngram_embedding import _find_nth_prime_after
    os.makedirs(out, exist_ok=True)
    c = dict(TINY, **over)
    gen = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=gen)
    H, hd, nh, hc, I = (c[k] for k in ("hidden_size", "head_dim", "num_attention_heads", "hc_mult", "moe_intermediate_size"))
    t = {}

    def w(n, *s, scale=0.02, dtype=torch.bfloat16):
        t[n] = (rn(*s) * scale * gain).to(dtype)

    def norm(n, *s):
        t[n] = (1 + 0.1 * rn(*s)).to(torch.bfloat16)

    w("embed.weight", c["vocab_size"], H)
    w("head.weight", c["vocab_size"], H, scale=0.05)
    norm("norm.weight", H)

    def block(L, src, full, owner, experts):
        A = f"{L}.attn"
        w(f"{A}.wq_a.weight", c["q_lora_rank"], H)
        norm(f"{A}.q_norm.weight", c["q_lora_rank"])
        w(f"{A}.wq_b.weight", nh * hd, c["q_lora_rank"], scale=0.1)
        w(f"{A}.wkv.weight", hd, H)
        norm(f"{A}.kv_norm.weight", hd)
        w(f"{A}.wo_a.weight", c["o_groups"] * c["o_lora_rank"], nh * hd // c["o_groups"], scale=0.1)
        w(f"{A}.wo_b.weight", H, c["o_groups"] * c["o_lora_rank"], scale=0.1)
        t[f"{A}.attn_sink"] = (0.5 * rn(nh)).float()
        if owner:
            w(f"{A}.compressor.wkv.weight", hd, H)
            w(f"{A}.compressor.wgate.weight", hd, H)
            norm(f"{A}.compressor.norm.weight", hd)
            w(f"{A}.indexer.wk.weight", c["index_head_dim"], hd)
            norm(f"{A}.indexer.k_norm.weight", c["index_head_dim"])
        if full:
            w(f"{A}.indexer.wq_b.weight", c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"])
            w(f"{A}.indexer.weights_proj.weight", c["index_n_heads"], H)
        norm(f"{L}.attn_norm.weight", H)
        norm(f"{L}.ffn_norm.weight", H)
        for tag in ("attn", "ffn"):
            w(f"{L}.hc_{tag}_fn", (2 + hc) * hc, hc * H, dtype=torch.float)
            t[f"{L}.hc_{tag}_base"] = (0.1 * rn((2 + hc) * hc)).float()
            t[f"{L}.hc_{tag}_scale"] = (1 + 0.1 * rn(3)).float()
        w(f"{L}.ffn.gate.weight", experts, H, scale=0.05)
        t[f"{L}.ffn.gate.bias"] = (0.05 * rn(experts)).float()
        for p in [f"{L}.ffn.experts.{e}" for e in range(experts)] + [f"{L}.ffn.shared_experts"]:
            w(f"{p}.w1.weight", I, H, scale=0.05)
            w(f"{p}.w3.weight", I, H, scale=0.05)
            w(f"{p}.w2.weight", H, I, scale=0.05)

    N = c["num_hidden_layers"]
    for i in range(N):
        pooled = bool(c["compress_ratios"][i])
        block(f"layers.{i}", None, pooled and i in c["index_source_layer_ids"], i in c["kv_source_layer_ids"],
              c["n_routed_experts"])
    M = len(c["compress_ratios"]) - N
    for i in range(M):
        block(f"mtp.{i}", None, False, False, c["dspark_n_routed_experts"])
    w("mtp.0.main_proj.weight", H, H * len(c["dspark_target_layer_ids"]))
    norm("mtp.0.main_norm.weight", H)
    last, R = f"mtp.{M - 1}", c["dspark_markov_rank"]
    norm(f"{last}.norm.weight", H)
    w(f"{last}.markov_head.embed.weight", c["vocab_size"], R)
    w(f"{last}.markov_head.head.weight", c["vocab_size"], R)
    w(f"{last}.confidence_head.proj.weight", 1, H + R)

    heads = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
    prime, rows = c["engram_vocab_size"] - 1, []
    for _ in c["engram_layer_ids"]:
        n = 0
        for _ in range(heads):
            prime = _find_nth_prime_after(prime, 1)
            n += prime
        rows.append(n)
    for i, n in zip(c["engram_layer_ids"], rows):
        L, E = f"layers.{i}.engram", heads * c["engram_head_dim"]
        w(f"{L}.embed.weight", n, c["engram_head_dim"])
        w(f"{L}.wkv.weight", hc * H + H, E, scale=0.05)
        norm(f"{L}.k_weight", hc, H)
        norm(f"{L}.q_weight", hc, H)
    c.update(engram_num_embeddings=rows, engram_compressed_vocab_size=c["vocab_size"])
    tokenizer(os.path.join(out, "tokenizer.json"), c["vocab_size"])
    save_file(t, os.path.join(out, "model.safetensors"))
    json.dump({"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "torch_dtype": "bfloat16",
               "bos_token_id": 0, "eos_token_id": 1, "text_config": c}, open(os.path.join(out, "config.json"), "w"), indent=1)
    return out
