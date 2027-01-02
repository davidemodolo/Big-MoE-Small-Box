"""Prefill skip (DeepSeek-V4.1, mode nvme): the early chunks of a long prompt stop at the last layer that owns a pool.

Past the last K/V source (layer 20 of 40) a layer owns no compressed pool: it reads layer 20's and keeps only a sliding
window of its own rows (128). What a prompt leaves behind in those layers is that window, so a prompt position far
enough from the end never reaches the answer through them, and a chunk made of such positions runs the layers up to the
source's attention only. The pools, which every later token reads, are complete.

How far is far enough: the window compounds. The last layer's window reads rows that the layer below computed from its
own window, and so on, so the last position depends on the last `readers * window` positions of the prompt (19 * 128 =
2,432 tokens), not on the last 128. The DSpark drafter is covered by the same bound: its taps are the outputs of the
layers up to the last but one, and its blocks keep one window of them. LIVE adds a page, because a state can be moved
back by up to a page after the prompt (last_page.py, turn_resume.py).

  dead chunk    a prefill forward that ends at least `live` tokens before the prompt's end
  stale         a job's position up to which the reader layers' windows were not computed (the end of its last dead
                chunk, 0 if none)
  partial       a recurrent checkpoint taken less than `readers * window` tokens after a stale position: its reader
                windows are wrong, so it is offered only to a prompt that goes on for `live` tokens past that position

The chunks that do run every layer see the same inputs as without the skip. Their stale positions carry other values,
which changes the batches the MoE kernels run and so the rounding, like any other chunking of the prompt.

install() wraps the model's prefill (this instance), and exllamav3's Job.prefill / allocate_pages /
maybe_stash_recurrent / find_recurrent_stash and RecurrentCache.has / get_stashed / put / rekey (class-wide, once).
"""
import dataclasses
import functools

STATS = {"dead_chunks": 0, "dead_tokens": 0, "partial_ckpts": 0, "partial_hidden": 0, "partial_resumed": 0}


@dataclasses.dataclass
class Cut:
    module: int      # index in model.modules of the last pool owner's block, the last one a dead chunk runs
    readers: int     # blocks after it
    window: int
    moe_layers: int  # routed layers a dead chunk runs (the last block of a prefill stops after its attention)
    page: int = 256
    running: bool = False   # a dead chunk's forward is under way

    @property
    def settled(self) -> int:
        """Tokens after a stale position from which the state (every window) is right."""
        return self.readers * self.window

    @property
    def live(self) -> int:
        """Tokens at the end of a prompt that run every layer."""
        return self.settled + self.page


CUT = None           # the installed Cut
_ACTIVE = []         # (job, end of the sequence to prefill), innermost last


def find_cut(model):
    """(Cut, "") for a model whose last blocks only read pools owned by earlier ones, or (None, why)."""
    from exllamav3.constants import PAGE_SIZE
    if getattr(model, "loaded_tp", False):
        return None, "tensor parallel"
    mods = list(model.modules)
    last = getattr(model, "last_kv_module_idx", None)
    if last is None:
        return None, "no K/V layers"
    blocks = [(i, m) for i, m in enumerate(mods[:last + 1]) if type(getattr(m, "attn", None)).__name__ == "DSV4Attention"]
    owners = [k for k, (_, m) in enumerate(blocks) if m.attn.kv_source == m.attn.layer_idx]
    if not owners or owners[-1] == len(blocks) - 1:
        return None, "no layers after the last pool owner"
    k = owners[-1]
    at, owner = blocks[k]
    readers = [m for _, m in blocks[k + 1:]]
    if len(mods[at + 1:last + 1]) != len(readers):
        return None, "other modules between the reader layers"
    for m in readers:
        a = m.attn
        if a.cache_layers or a.compressor is not None or a.indexer is not None:
            return None, f"{a.key} keeps more than a window"
    moe = sum(getattr(m.mlp, "routing_fn", None) is not None for _, m in blocks[:k])
    return Cut(at, len(readers), max(int(m.attn.sliding_window) for m in readers), moe, PAGE_SIZE), ""


def chunk_cap(pos: int, last: int, max_chunk: int) -> int:
    """The longest chunk to run at `pos` of a prompt whose prefill ends at `last`. Where two forwards remain and a full
    first one would reach into the live tail, it ends where the tail begins: two forwards either way, one of them dead."""
    if CUT is None or CUT.live + CUT.page > max_chunk or not pos + max_chunk < last < pos + max_chunk + CUT.live:
        return max_chunk
    cut = (last - CUT.live) // CUT.page * CUT.page
    return cut - pos if cut > pos else max_chunk


def stop_layer():
    """The number of MoE layers the running forward ends after, or None for all of them (tiers.py: no staging past it)."""
    return CUT.moe_layers if CUT is not None and CUT.running else None


def settled(job, pos: int) -> bool:
    """Whether the job's state at `pos` is right in every layer."""
    stale = getattr(job, "_bigmoe_stale", 0)
    return CUT is None or not stale or pos - stale >= CUT.settled


def _enter(fn, job, end):
    _ACTIVE.append((job, end))
    try:
        return fn()
    finally:
        _ACTIVE.pop()


def _end_of(job) -> int:
    return len(job.sequences[0].sequence_ids) - 1


def _partial(rc) -> dict:
    """{page hash: stale position} of a recurrent cache's partial checkpoints."""
    return rc.__dict__.setdefault("_bigmoe_partial", {})


def _hidden(rc, key) -> bool:
    stale = _partial(rc).get(key)
    if stale is None or key not in rc:
        return False
    return CUT is None or not _ACTIVE or _ACTIVE[-1][1] - stale < CUT.live


def _wrap_model(model):
    import torch
    orig = model.prefill

    @functools.wraps(orig)
    def prefill(input_ids, params=None):
        cut = CUT
        if cut is None or not _ACTIVE or not params or input_ids.shape[0] != 1 or params.get("cache_seqlens") is None:
            return orig(input_ids, params)
        job, end = _ACTIVE[-1]
        n = int(input_ids.shape[-1])
        stop = int(params["cache_seqlens"][0]) + n
        rc = getattr(job.generator, "recurrent_cache", None)
        # (the disk tier keeps checkpoints past this process, without their stale position)
        if len(job.sequences) != 1 or stop + cut.live > end or getattr(rc, "disk_tier", None) is not None:
            return orig(input_ids, params)
        was = model.last_kv_module_idx_instance
        model.last_kv_module_idx_instance = (cut.module, 0)
        cut.running = True
        try:
            out = orig(input_ids, params)
        finally:
            cut.running = False
            model.last_kv_module_idx_instance = was
        job._bigmoe_stale = stop
        STATS["dead_chunks"] += 1
        STATS["dead_tokens"] += n
        taps = params.get("export_state_layers")
        if taps:       # the drafter's rows for these positions leave its window before it drafts
            got = params.get("export_states") or []
            m = model.modules[cut.module]
            zero = torch.zeros((1, n, model.config.hidden_size), dtype=torch.half, device=m.device)
            params["export_states"] = got + [zero] * (len(taps) - len(got))
        return out
    prefill._bigmoe_prefill_skip = True
    model.prefill = prefill


def _wrap_classes():
    from exllamav3.cache.recurrent import RecurrentCache as RC
    from exllamav3.generator.job import Job
    if getattr(Job, "_bigmoe_prefill_skip", False):
        return
    prefill, alloc, stash, find = Job.prefill, Job.allocate_pages, Job.maybe_stash_recurrent, Job.find_recurrent_stash
    has, get, put, rekey = RC.has, RC.get_stashed, RC.put, RC.rekey

    @functools.wraps(prefill)          # (keeps last_page.py's marks on the function)
    def job_prefill(self, *a, **kw):
        return _enter(lambda: prefill(self, *a, **kw), self, _end_of(self))

    @functools.wraps(alloc)
    def allocate_pages(self):
        self._bigmoe_stale = 0
        _enter(lambda: alloc(self), self, _end_of(self))
        rc, seq = getattr(self.generator, "recurrent_cache", None), self.sequences[0]
        if rc is not None and seq.kv_position > 0:
            stale = _partial(rc).get(seq.allocated_pages[seq.kv_position // CUT.page - 1].phash, 0) if CUT else 0
            self._bigmoe_stale = stale
            STATS["partial_resumed"] += stale > 0

    @functools.wraps(stash)
    def maybe_stash_recurrent(self, *a, **kw):
        return _enter(lambda: stash(self, *a, **kw), self, _end_of(self))

    @functools.wraps(find)
    def find_recurrent_stash(self, target_pos):
        out = _enter(lambda: find(self, target_pos), self, target_pos)
        if out is not None and CUT is not None:
            rc, page = self.generator.recurrent_cache, self.sequences[0].allocated_pages[out["position"] // CUT.page - 1]
            self._bigmoe_stale = max(getattr(self, "_bigmoe_stale", 0), _partial(rc).get(page.phash, 0))
        return out

    @functools.wraps(has)
    def rc_has(self, key):
        if _hidden(self, key):
            STATS["partial_hidden"] += 1
            return False
        return has(self, key)

    @functools.wraps(get)
    def rc_get(self, key, default=None):
        return default if _hidden(self, key) else get(self, key, default)

    @functools.wraps(put)
    def rc_put(self, key, state):
        part = _partial(self)
        for k in [k for k in part if k not in self]:       # evicted
            del part[k]
        job = _ACTIVE[-1][0] if _ACTIVE else None
        stale = 0 if job is None or settled(job, state.position) else job._bigmoe_stale
        if key in part and stale < part[key]:              # a better state for a page that has a partial one
            del part[key]
            self._release(self.pop(key))
            self.update_total_size()
        new = key not in self
        put(self, key, state)
        if stale and new and key in self:
            part[key] = stale
            STATS["partial_ckpts"] += 1

    @functools.wraps(rekey)
    def rc_rekey(self, old_key, new_key):
        moves = old_key in self and new_key not in self
        rekey(self, old_key, new_key)
        part = _partial(self)
        if moves and old_key in part:
            part[new_key] = part.pop(old_key)

    Job.prefill, Job.allocate_pages = job_prefill, allocate_pages
    Job.maybe_stash_recurrent, Job.find_recurrent_stash = maybe_stash_recurrent, find_recurrent_stash
    RC.has, RC.get_stashed, RC.put, RC.rekey = rc_has, rc_get, rc_put, rc_rekey
    Job._bigmoe_prefill_skip = True


def install(model) -> str:
    """After last_page.apply (which reads Job.prefill's source) and before turn_resume.install (whose resume point
    replaces the one allocate_pages finds here). Returns a status line."""
    global CUT
    CUT, why = find_cut(model)
    if CUT is None:
        return f"prefill skip: off ({why})"
    _wrap_classes()
    if not getattr(model.prefill, "_bigmoe_prefill_skip", False):
        _wrap_model(model)
    return (f"prefill skip: a chunk ending {CUT.live} or more tokens before the prompt's end runs {CUT.moe_layers} MoE "
            f"layers instead of {CUT.moe_layers + CUT.readers}")


def summary():
    return dict(STATS, live=CUT.live) if CUT is not None else None
