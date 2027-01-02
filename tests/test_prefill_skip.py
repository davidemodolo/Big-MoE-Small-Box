"""engine/prefill_skip.py: the bookkeeping (no GPU), and a tiny random DeepSeek-V4.1 through exllamav3's generator with
and without the skip (needs exllamav3 and a GPU, skips without them)."""
import types

import pytest

from bigmoe.engine import prefill_skip as P

CUT = P.Cut(module=23, readers=19, window=128, moe_layers=20)


@pytest.fixture
def cut(monkeypatch):
    c = P.Cut(module=23, readers=19, window=128, moe_layers=20)
    monkeypatch.setattr(P, "CUT", c)
    return c


def test_the_live_tail_covers_the_compounded_window():
    assert CUT.settled == 19 * 128 and CUT.live == 19 * 128 + 256


def test_chunk_cap_ends_a_chunk_where_the_live_tail_begins(cut):
    C = 8192
    assert P.chunk_cap(0, 8000, C) == C                     # one forward: never split
    assert P.chunk_cap(0, 30000, C) == C                    # a full chunk is dead already
    n = P.chunk_cap(0, 10000, C)
    assert n % 256 == 0 and n + cut.live <= 10000 < n + cut.live + 256
    assert P.chunk_cap(8192, 8192 + 9000, C) + cut.live <= 9000
    assert P.chunk_cap(0, 10000, 2048) == 2048              # the tail would not fit one chunk
    for last in range(8193, 8192 + cut.live):               # the rest always fits one forward: never one more
        assert last - P.chunk_cap(0, last, C) <= C


def test_chunk_cap_is_off_without_a_cut(monkeypatch):
    monkeypatch.setattr(P, "CUT", None)
    assert P.chunk_cap(0, 10000, 8192) == 8192 and P.stop_layer() is None


def test_settled(cut):
    job = types.SimpleNamespace()
    assert P.settled(job, 10)
    job._bigmoe_stale = 8192
    assert not P.settled(job, 8192 + cut.settled - 1) and P.settled(job, 8192 + cut.settled)


# ---- with exllamav3 and a GPU ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("exllamav3")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    import tiny_dsv41
    from exllamav3 import Cache, Config, Model, Tokenizer
    from exllamav3.generator import job as J
    from bigmoe.engine import last_page, turn_resume
    d = tiny_dsv41.make(str(tmp_path_factory.mktemp("tiny")))
    cfg = Config.from_directory(d)
    model, draft = Model.from_config(cfg), Model.from_config(cfg, component="mtp")
    cache, dcache = (Cache(m, max_num_tokens=32768, max_history=8) for m in (model, draft))
    model.load("cuda:0")
    draft.load("cuda:0")
    stock = J.Job.prefill
    last_page.apply(512, 6, True)
    line = P.install(model)
    turn_resume.install(4)
    assert "runs 3 MoE layers instead of 7" in line, line
    yield types.SimpleNamespace(model=model, draft=draft, cache=cache, dcache=dcache, tok=Tokenizer.from_config(cfg),
                                cut=P.CUT, torch=torch)
    P.CUT = None
    turn_resume.clear()
    turn_resume.uninstall()
    J.Job.prefill = stock


class Run:
    def __init__(self, t, monkeypatch, skip, draft):
        from exllamav3.generator import Generator, Job
        from bigmoe.engine import turn_resume
        turn_resume.clear()
        monkeypatch.setattr(P, "CUT", t.cut if skip else None)
        self.t, self.steps = t, []
        kw = dict(draft_model=t.draft, draft_cache=t.dcache) if draft else {}
        self.gen = Generator(model=t.model, cache=t.cache, tokenizer=t.tok, max_chunk_size=1024,
                             recurrent_cache_size=1 << 30, recurrent_checkpoint_interval=256, **kw)
        orig = type(t.model).forward.__get__(t.model)
        alloc = Job.allocate_pages

        def allocate_pages(job):
            alloc(job)
            self.start = job.sequences[0].kv_position       # where the prefill begins
        monkeypatch.setattr(Job, "allocate_pages", allocate_pages)

        def forward(*a, **k):
            out = orig(*a, **k)
            self.steps.append(out[0, :1].float().cpu())
            return out
        monkeypatch.setattr(t.model, "forward", forward)

    def __call__(self, ids, new=16):
        from exllamav3.generator import Job
        from exllamav3.generator.sampler import ArgmaxSampler
        self.steps.clear()
        before = dict(P.STATS)
        job = Job(input_ids=ids.view(1, -1), max_new_tokens=new, sampler=ArgmaxSampler(), stop_conditions=[])
        self.gen.enqueue(job)
        out = []
        while self.gen.num_remaining_jobs():
            for r in self.gen.iterate():
                if r.get("token_ids") is not None:
                    out += r["token_ids"].view(-1).tolist()
        return types.SimpleNamespace(tokens=out, first=self.steps[0], start=self.start,
                                     stats={k: P.STATS[k] - before[k] for k in before})


def _ids(t, n, seed):
    return t.torch.randint(4, 512, (n,), generator=t.torch.Generator().manual_seed(seed))


def _close(a, b):
    """Same logits up to the rounding of other MoE batches (rechunking a prompt moves them by ~0.02; a tail of 128
    tokens instead of cut.live by ~1)."""
    return float((a.first - b.first).abs().max()) < 0.01


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("n", [900, 1700, 3001, 5000])
def test_same_logits_and_answer(tiny, monkeypatch, n, draft):
    ids = _ids(tiny, n, n)
    ref = Run(tiny, monkeypatch, False, draft)(ids)
    got = Run(tiny, monkeypatch, True, draft)(ids)
    assert ref.stats["dead_chunks"] == 0
    assert got.stats["dead_chunks"] == max(0, (n - 1 - tiny.cut.live) // 1024)
    assert _close(ref, got) and ref.tokens == got.tokens and len(got.tokens) == 16


def test_the_check_notices_a_tail_of_one_window(tiny, monkeypatch):
    ids = _ids(tiny, 1024 + 129, 5)
    ref = Run(tiny, monkeypatch, False, False)(ids)
    run = Run(tiny, monkeypatch, True, False)
    monkeypatch.setattr(P, "CUT", P.Cut(tiny.cut.module, 0, 128, tiny.cut.moe_layers, 128))
    bad = run(ids)
    assert bad.stats["dead_chunks"] == 1 and not _close(ref, bad)


def test_checkpoints_at_dead_chunks_resume_only_long_prompts(tiny, monkeypatch):
    base = _ids(tiny, 5000, 1)
    def branch(at, n, seed):
        return tiny.torch.cat([base[:at], _ids(tiny, n - at, seed)])
    run = Run(tiny, monkeypatch, True, True)
    assert run(base).stats["partial_ckpts"] > 0
    long, short = branch(3300, 4700, 2), branch(3300, 3400, 3)      # both share the page-aligned prefix up to 3072
    got_long, got_short = run(long), run(short)
    assert got_long.start == 3072 and got_long.stats["partial_resumed"] == 1
    assert got_short.start < 3072 and got_short.stats["partial_hidden"] > 0
    for ids, got in ((long, got_long), (short, got_short)):
        ref = Run(tiny, monkeypatch, False, True)(ids)
        assert _close(ref, got) and ref.tokens == got.tokens


def test_a_follow_up_resumes_at_the_turn_end(tiny, monkeypatch):
    base, got = _ids(tiny, 5000, 4), {}
    for skip in (False, True):      # (a resumed turn differs from a cold prefill by rounding, with or without the skip)
        run = Run(tiny, monkeypatch, skip, True)
        first = run(base)
        more = tiny.torch.cat([base, tiny.torch.tensor(first.tokens), _ids(tiny, 300, 6)])
        got[skip] = run(more)
        assert got[skip].start == 5000 + 16 - 1        # every token but the last sampled one
    assert _close(got[False], got[True]) and got[False].tokens == got[True].tokens
