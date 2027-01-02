"""Entry selection inside candidate blocks without GPU -> CPU syncs (DeepSeek-V4.1).

Past candidate_topk_blocks * candidate_block_size pool entries (16,384 tokens of context) the later index sources select
only inside the blocks the candidate source kept. exllamav3 gathers the entries of those blocks first, and their number
is known only on the GPU: two syncs in each of 4 layers, every decode step, after which the GPU waits for Python.
For the few rows of a decode step, scoring the whole pool and masking the dropped blocks gives the same selection with no
sync, and is faster up to MAX_SCORES scores. Longer inputs (prefill) keep exllamav3's path.
"""
import inspect

MAX_SCORES = 6 * 45_000     # rows * pool entries; measured on an RTX 3090
STATS = {"whole_pool": 0, "gathered": 0}
# what the replacement relies on in DSV4Attention._indexer_topk
_EXPECTED = ("mode = self.candidate_mode if ec > self.candidate_topk_blocks * bs else None",
             "ent = ((~drop).any(dim = 0).nonzero() * bs + torch.arange(bs, device = x.device)).flatten()",
             "scores.masked_fill_(drop[:, ent // bs], ninf)",
             "ext.dsa_topk(scores, sel, min(k, ent.numel()), None, 0)")


def whole_pool(mode, rows: int, entries: int, blocks: int, block_size: int) -> bool:
    return mode == "use" and entries > blocks * block_size and rows * entries <= MAX_SCORES


def install() -> str:
    """Wrap DSV4Attention._indexer_topk (class-wide, once)."""
    from exllamav3.modules import dsv4 as D
    cls = D.DSV4Attention
    if getattr(cls._indexer_topk, "_bigmoe_orig", None) is not None:
        return "index selection: whole pool in decode"
    orig = cls._indexer_topk
    src = inspect.getsource(orig)
    if not all(s in src for s in _EXPECTED):
        return "index selection: exllamav3's (its _indexer_topk is not the expected source)"
    import torch

    def _indexer_topk(self, x, params, q_res, idx_pool, ec, pos0, q_idx_pre=None, block_table=None, epp=0, shared=None):
        seq, bs = x.shape[1], self.candidate_block_size
        if not whole_pool(self.candidate_mode, seq, ec, self.candidate_topk_blocks, bs):
            STATS["gathered"] += self.candidate_mode == "use" and ec > self.candidate_topk_blocks * bs
            return orig(self, x, params, q_res, idx_pool, ec, pos0, q_idx_pre, block_table=block_table, epp=epp,
                        shared=shared)
        STATS["whole_pool"] += 1
        q = q_idx_pre if q_idx_pre is not None else self.idx_wq_b.forward(q_res, params)
        q = q.view(1, seq, self.index_n_heads, self.index_head_dim).contiguous()
        D._ext_rope(q[..., -self.rope_head_dim:], self.inv_freq_compress, position=pos0)
        wts = self.idx_weights.forward(x, params)
        shared["cand"] = D.to_device(shared["cand"], x.device)
        k = min(self.index_topk, ec)
        indices = torch.empty((seq, -(-k // 32) * 32), dtype=torch.int32, device=x.device)
        scores = D.dsa_indexer_scores(q[0], wts[0], idx_pool, pos0, self.compress_rate, ec, block_table=block_table,
                                      epp=epp)
        scores[:, :ec].masked_fill_(shared["cand"].repeat_interleave(bs, dim=1)[:, :ec], -float("inf"))
        D.ext.dsa_topk(scores, indices, k, None, 0)
        return indices, k

    _indexer_topk._bigmoe_orig = orig
    cls._indexer_topk = _indexer_topk
    return "index selection: whole pool in decode"


def uninstall():
    """Tests: put exllamav3's method back."""
    from exllamav3.modules import dsv4 as D
    orig = getattr(D.DSV4Attention._indexer_topk, "_bigmoe_orig", None)
    if orig is not None:
        D.DSV4Attention._indexer_topk = orig
