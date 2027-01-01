"""engine/index_select.py: when the whole pool is scored (no GPU), and that it selects what exllamav3 does (GPU)."""
import types

import pytest

from bigmoe.engine import index_select as S


def test_only_decode_rows_inside_candidate_blocks():
    assert S.whole_pool("use", 1, 16385, 2048, 8) and S.whole_pool("use", 6, 45000, 2048, 8)
    assert not S.whole_pool("use", 1, 16384, 2048, 8)          # exllamav3 selects in the whole pool here anyway
    assert not S.whole_pool("source", 1, 20000, 2048, 8) and not S.whole_pool(None, 1, 20000, 2048, 8)
    assert not S.whole_pool("use", 6, 45001, 2048, 8) and not S.whole_pool("use", 256, 20000, 2048, 8)


@pytest.mark.parametrize("rows,entries,paged", [(1, 1031, False), (1, 1032, True), (3, 1039, True), (6, 4001, True),
                                                (6, 900, False)])
def test_same_selection(rows, entries, paged):
    torch = pytest.importorskip("torch")
    pytest.importorskip("exllamav3")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from exllamav3.modules.dsv4 import DSV4Attention as A
    dev, H, D, bs, blocks = "cuda:0", 4, 128, 8, 64
    g = torch.Generator(dev).manual_seed(rows * entries)
    pool = torch.randn(entries + 512, D, device=dev, generator=g).half()
    q = torch.randn(1, rows, H * D, device=dev, generator=g).half()
    w = torch.randn(1, rows, H, device=dev, generator=g).half()
    drop = torch.ones(rows, entries // bs + 1, dtype=torch.bool, device=dev)
    for r in range(rows):                       # the last row keeps fewer entries than index_topk
        n = blocks if r < rows - 1 or rows == 1 else 3
        drop[r, torch.randperm(drop.shape[1], device=dev, generator=g)[:n]] = False
    bt, epp = None, 0
    if paged:
        epp = 256
        bt = torch.randperm(pool.shape[0] // epp, device=dev, generator=g)[:-(-entries // epp)].int().view(1, -1)
    me = types.SimpleNamespace(
        index_n_heads=H, index_head_dim=D, index_topk=64, candidate_block_size=bs, candidate_topk_blocks=blocks,
        candidate_mode="use", rope_head_dim=64, compress_rate=1, SCORE_SLAB=256,
        inv_freq_compress=1 / (160000 ** (torch.arange(0, 64, 2, device=dev).float() / 64)),
        idx_weights=types.SimpleNamespace(forward=lambda x, p: w))

    def select():
        return A._indexer_topk(me, torch.zeros(1, rows, 8, device=dev), {}, None, pool, entries, entries - rows,
                               q_idx_pre=q.clone(), block_table=bt, epp=epp, shared={"cand": drop})
    S.uninstall()
    with torch.inference_mode():
        want = select()
        before = S.STATS["whole_pool"]
        try:
            assert S.install() == "index selection: whole pool in decode"
            got = select()
        finally:
            S.uninstall()
    assert S.STATS["whole_pool"] == before + 1
    assert got[1] == want[1] and torch.equal(got[0], want[0])
