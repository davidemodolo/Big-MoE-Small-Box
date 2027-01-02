"""The HTTP server end to end (vLLM front end, scheduler, engine with every tier, CPU lane, drafter, vision) on a tiny
DeepSeek-V4.1 with the release's tokenizer and chat template: concurrency, aborts, long conversations, images,
structured output, refused requests. Not collected by pytest.

  python tests/gpu_server_stress.py DIR SRC [exact|nvme|noskip] [batch]

with the runtime's Python and PYTHONPATH=src. SRC: a checkpoint such as tiny-random/deepseek-v4.1-flash-1017 (110 MB)
with the release's chat_template.jinja and tokenizer files beside it; DIR: a work directory on a disk with O_DIRECT.
The weights are random, so an answer means nothing, but it can still be checked: every generated token must be the
argmax, up to rounding, of a forward over the whole sequence without any cache (/generate, return_logprob). Random
weights bring near ties in the top-k selections (experts, pool positions), where rounding moves one token's logits by up
to ~0.25: single tokens may miss the tolerance, a wrong cache or state shows in most tokens of an answer.

STRESS_FUZZ=seconds runs random conversations instead of the sections; STRESS_DRAFT_WINDOW=auto: draft_window.py on.
"""
import base64
import http.client
import io
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("STRESS_PORT", "30917"))
CTX, CHUNK, SLOTS = 16384, 1024, 64

if os.environ.get("STRESS_SERVER"):      # the server and the EngineCore process it spawns (which imports this file again)
    import torch
    from bigmoe.engine import tiers
    _attach, _real = tiers.attach, torch.cuda.mem_get_info

    def _small(model):                   # a VRAM pool of SLOTS slots, so that every tier and the CPU lane are used
        rec = int(os.environ["STRESS_SERVER"])
        torch.cuda.mem_get_info = lambda dev=None: (3 * 1024 ** 3 + SLOTS * rec, 24 * 1024 ** 3)
        try:
            return _attach(model)
        finally:
            torch.cuda.mem_get_info = _real
    tiers.attach = _small


def widen_tower(src: Path, out: Path, dim=128):
    """The checkpoint with its random vision tower redrawn `dim` wide (exllamav3 needs multiples of 128; the release's
    is 1024). Raw safetensors bytes: the release's FP8 / FP4 dtypes pass through untouched."""
    import numpy as np
    import struct
    raw = (src / "model.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head, data, gen = json.loads(raw[8:8 + n]), raw[8 + n:], np.random.default_rng(5)
    cfg = json.loads((src / "config.json").read_text())
    old = cfg["vision_config"]["hidden_size"]
    k = dim // old
    meta, blobs, at = {}, [], 0
    for name, t in head.items():
        if name == "__metadata__":
            meta[name] = t
            continue
        shape, blob = list(t["shape"]), data[slice(*t["data_offsets"])]
        if k > 1 and name.startswith("vision."):
            shape = [x if x == 588 else x * k for x in shape]
        elif k > 1 and name == "aligner.w1.weight":
            shape[1] *= k
        if shape != t["shape"]:
            x = gen.standard_normal(shape, dtype=np.float32) * 0.02 + (1.0 if "norm" in name else 0.0)
            blob = (x.view(np.uint32) >> 16).astype(np.uint16).tobytes()       # BF16
        meta[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    out.mkdir(parents=True, exist_ok=True)
    h = json.dumps(meta).encode()
    h += b" " * (-len(h) % 8)
    (out / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    cfg["vision_config"].update(hidden_size=dim, intermediate_size=cfg["vision_config"]["intermediate_size"] * k)
    (out / "config.json").write_text(json.dumps(cfg))
    for f in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / f, out / f)


def build(d: Path, src: Path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from bigmoe.store import exl3_store_v2
    from exllamav3.conversion.convert_model import main, parser, prepare
    widen_tower(src, d / "src")
    src = d / "src"
    cal = torch.randint(4, 120000, (6, 512), generator=torch.Generator().manual_seed(9))
    save_file({"input_ids": cal}, str(d / "cal.safetensors"))
    args, state, ok, err = prepare(parser.parse_args(
        ["-i", str(src), "-w", str(d / "work"), "-o", str(d / "exl3"), "-b", "2.5", "-hb", "6", "-mb", "4",
         "-cd", str(d / "cal.safetensors"), "-cr", "6", "-cc", "512"]))
    assert ok, err
    main(args, state)
    weights = {}
    for p in sorted((d / "exl3").glob("*.safetensors")):
        with safe_open(str(p), "pt") as f:
            weights.update({k: p.name for k in f.keys()})
    (d / "exl3/model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weights}))
    for n in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(src / n, d / "exl3" / n)
    exl3_store_v2.pack(str(d / "exl3"), str(d), "experts", naming="deepseek")


def start(d: Path, mode: str, batch: int):
    from bigmoe import system
    from bigmoe.cpus import format_cpus, plan_layout
    c = json.loads((d / "exl3/config.json").read_text())["text_config"]
    experts, layers = c["n_routed_experts"], c["num_hidden_layers"]
    rnd = random.Random(0)
    (d / "warm.json").write_text(json.dumps({f"layers.{i}.ffn": [rnd.random() for _ in range(experts)]
                                             for i in range(layers)}))
    slot = -(-(d / "experts.bin").stat().st_size // (experts * layers))
    home = Path(os.environ.get("BIGMOE_HOME", Path.home() / ".cache/bigmoe"))
    lay = plan_layout(system.cpu_cores())
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DSV41_", "EXL3_", "BIGMOE_"))}
    env.update(BIGMOE_ENGINE_PREFIX="DSV41_", DSV41_NV_CPU=str(int(mode != "exact")), DSV41_EC_RESERVE_GB="3.0",
               DSV41_NV_POL="9,9,9,9,0.01,0.001,9,0.001,0.001,0.001", DSV41_EC_STAGE_SLOTS=str(experts),
               DSV41_EC_STAGE_MIN="512", DSV41_EC_ELASTIC_GB="0.001", DSV41_NV_RAM_GB=f"{96 * slot / 2 ** 30:.5f}",
               DSV41_MAIN_CPUS=format_cpus(lay.main), DSV41_NV_CTL_CPU=str(lay.controller),
               DSV41_NV_CPU_CPUS=format_cpus(lay.lane), DSV41_NV_READER_CPUS=format_cpus(lay.readers),
               DSV41_NV_SLRU="80", DSV41_RC_INTERVAL="256", DSV41_EC_WARM=str(d / "warm.json"), DSV41_MAX_RQ_TOKENS="4096",
               EXL3_DSPARK_CONF="0.0", DSV41_NV_STORE=str(d / "experts.bin"), STRESS_SERVER=str(slot),
               DSV41_DRAFT_WINDOW=os.environ.get("STRESS_DRAFT_WINDOW", ""),
               BIGMOE_HOME=str(d / "home"), BIGMOE_MM="1", BIGMOE_MM_DISK_DIR=str(d / "home/mm"), BIGMOE_MM_DISK_MB="64",
               PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
    for n in ("ec", "nv2", "x16"):
        env[f"BIGMOE_{n.upper()}_BUILD"] = str(max((home / "kernels").glob(f"bigmoe_{n}-*"), key=os.path.getmtime))
    if mode != "exact":
        env.update(DSV41_EC_WARM_PREFILL="1", DSV41_EC_PREFILL_SKIP=str(int(mode == "nvme")))
    try:
        call("GET", "/health", timeout=3)
    except OSError:
        pass
    else:
        raise SystemExit(f"port {PORT} is in use (STRESS_PORT)")
    log = open(d / f"server-{mode}-{batch}.log", "w")
    p = subprocess.Popen([sys.executable, str(HERE / "gpu_server_stress.py"), "--backend", "dsv41", "-m", str(d / "exl3"),
                          "-cs", str(CTX), "--max-batch-size", "4", "-chunk_size", str(CHUNK), "-ccs", "0", "-rcs", "0.5",
                          "-mtp", "-ambs", str(batch), "--port", str(PORT), "--served-name", "tiny",
                          "--", "--structured-outputs-config", '{"backend": "xgrammar", "disable_any_whitespace": true}'],
                         env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 180:
        if p.poll() is not None:
            break
        try:
            if call("GET", "/health")[0] == 200:
                print(f"server up in {time.time() - t0:.0f} s")
                return p
        except OSError:
            time.sleep(0.5)
    print(Path(log.name).read_text()[-6000:])
    stop(p)
    raise SystemExit("the server did not start")


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            print("!! the server ignored SIGTERM for 20 s")
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def call(method, path, body=None, timeout=40):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        c.request(method, path, body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw.decode(errors="replace")
    finally:
        c.close()


def complete(ids, n, **kw):
    s, r = call("POST", "/v1/completions", dict({"prompt": ids, "max_tokens": n, "temperature": 0, "ignore_eos": True,
                                                 "return_token_ids": True}, **kw))
    assert s == 200, (s, r)
    c = r["choices"][0]
    return c["token_ids"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0


TOL, TIES, TIE_MAX = 0.02, 2, 0.2       # rounding; tokens of an answer that may sit on a near tie, and by how much


def gaps(ids, out):
    """The log probability each generated token gives away to the argmax of an uncached forward."""
    s, r = call("POST", "/generate", {"input_ids": ids + out, "return_logprob": True, "logprob_start_len": len(ids),
                                      "top_logprobs_num": 1, "token_ids_logprob": sorted(set(out))})
    assert s == 200, (s, r)
    m = r["meta_info"]
    return [top[0][0] - {t: lp for lp, t, _ in row}[tok] for top, row, tok in
               zip(m["input_top_logprobs"], m["input_token_ids_logprobs"], out)]


def right(gs):
    return sum(g > TOL for g in gs) <= TIES and max(gs) <= TIE_MAX


def abort(ids, n, after, tokens=0):
    """Send a streaming request and drop the connection after `after` seconds, or once `tokens` events arrived."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("POST", "/v1/completions", json.dumps({"prompt": ids, "max_tokens": n, "temperature": 0, "stream": True,
                                                     "ignore_eos": True}).encode(), {"Content-Type": "application/json"})
    if tokens:
        r = c.getresponse()
        got = 0
        while got < tokens:
            got += r.readline().startswith(b"data:")
        r.close()
    else:
        time.sleep(after)
    c.close()


def idle(limit=20):
    t0 = time.time()
    while time.time() - t0 < limit:
        s = call("GET", "/stats")[1]
        if s["prefix_cache"] is not None and not busy():
            return s
        time.sleep(0.1)
    raise AssertionError("the engine is still busy after every request ended")


def busy():
    m = call("GET", "/metrics")[1]
    return sum(float(x.rsplit(" ", 1)[1]) for x in m.splitlines()
               if x.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting{")))


def image(seed, w=640, h=480):
    from PIL import Image
    im = Image.frombytes("RGB", (w // 16, h // 16), random.Random(seed).randbytes((w // 16) * (h // 16) * 3)).resize((w, h))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def chat(messages, n=24, **kw):
    return call("POST", "/v1/chat/completions", dict({"messages": messages, "max_tokens": n, "temperature": 0}, **kw))


FAILED = []


def section(name, fn):
    t0 = time.time()
    try:
        note = fn()
        print(f"ok    {name}: {note} ({time.time() - t0:.1f} s)", flush=True)
    except Exception as e:
        FAILED.append(name)
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:1500]}", flush=True)


def stress():
    rnd = random.Random(1)      # reseeded by every section: the same prompts in every mode
    prompt = lambda n: [rnd.randrange(1000, 120000) for _ in range(n)]

    def judged(pairs):
        gs = [gaps(i, o) for i, o in pairs]
        bad = [(len(i), [round(g, 3) for g in x]) for (i, _), x in zip(pairs, gs) if not right(x)]
        assert not bad, bad
        flat = sorted(g for x in gs for g in x)
        return (f"{len(pairs)} answers, gap {flat[int(.99 * (len(flat) - 1))]:.4f} at p99, {flat[-1]:.4f} at most, "
                f"{sum(g > TOL for g in flat)} of {len(flat)} tokens on a tie")

    def single():
        ps = [prompt(n) for n in (1, 5, 255, 256, 257, 1024, 1025, 3000, 5000, 7000)]
        pairs = [(p, complete(p, 32)[0]) for p in ps]
        text = judged(pairs)
        # the check must be able to fail: the same answers after a prompt with its last 40 tokens redrawn, and with
        # one token changed
        other = [gaps(i[:-40] + prompt(40), o) for i, o in pairs if len(i) > 40]
        one = [gaps(i, o[:-1] + [(o[-1] + 1) % 120000]) for i, o in pairs]
        assert not any(map(right, one)), ("a wrong token passes", [max(g) for g in one])
        caught = sum(not right(g) for g in other)
        assert caught >= len(other) - 2, ("wrong contexts pass", other)
        return f"{text}; rejects {caught} of {len(other)} wrong contexts, {len(one)} of {len(one)} wrong tokens"

    def concurrent():
        ps = [prompt(rnd.choice((8, 200, 900, 2500, 4000))) for _ in range(24)]
        with ThreadPoolExecutor(12) as ex:
            outs = list(ex.map(lambda p: complete(p, 40)[0], ps))
        assert all(len(o) == 40 for o in outs)
        return judged(list(zip(ps, outs)))

    def aborts():
        keep = [prompt(n) for n in (300, 2600, 5000)]
        with ThreadPoolExecutor(16) as ex:
            live = [ex.submit(complete, p, 64) for p in keep]
            gone = [ex.submit(abort, prompt(rnd.choice((50, 3000, 9000))), 400, rnd.choice((0.0, 0.02, 0.1, 0.3, 0.8)),
                              rnd.choice((0, 0, 1, 7))) for _ in range(40)]
            [f.result() for f in gone]
            outs = [f.result()[0] for f in live]
        idle()
        # a prompt that was cut off half way, sent again: what its aborted run left in the cache must be right
        again = []
        for after in (0.05, 0.15, 0.4):
            p = prompt(7000)
            abort(p, 200, after)
            o, cached = complete(p, 32)
            again.append((p, o))
        return judged(list(zip(keep, outs)) + again)

    def conversation():
        ids, pairs, cached = prompt(600), [], []
        for turn in range(18):
            o, c = complete(ids, 40)
            pairs.append((list(ids), o))
            cached.append(round(c / len(ids), 2))
            ids = ids + o + prompt(rnd.choice((20, 300, 700)))
        text = judged(pairs)
        assert min(cached[1:]) > 0.3, cached
        return f"{text}, up to {len(pairs[-1][0])} tokens, cached share {min(cached[1:])}..{max(cached[1:])}"

    def branches():
        base = prompt(5000)
        a = complete(base, 24)[0]
        pairs = [(base, a)]
        for cut in (4999, 4700, 3000, 1000, 100):
            p = base[:cut] + prompt(60)
            pairs.append((p, complete(p, 24)[0]))
        pairs.append((base, complete(base, 24)[0]))
        return judged(pairs)

    def chats():
        msgs = [{"role": "system", "content": "Sei un assistente."}]
        for i in range(6):
            msgs.append({"role": "user", "content": f"Domanda {i}: perché il cielo è blu? 🙂 " * (1 + 20 * i)})
            s, r = chat(msgs, chat_template_kwargs={"enable_thinking": bool(i % 2)})
            assert s == 200, (s, r)
            m = r["choices"][0]["message"]
            msgs.append({"role": "assistant", "content": m.get("content") or "x"})
        return f"{r['usage']['prompt_tokens']} prompt tokens at the last turn"

    def images():
        q = lambda im, t: [{"role": "user", "content": [im, {"type": "text", "text": t}]}]
        ans = []
        for im in (image(1), image(2, 1600, 900), image(1)):
            s, r = chat(q(im, "Cosa vedi?"))
            assert s == 200, (s, r)
            ans.append((r["choices"][0]["message"]["content"], r["usage"]))
        assert ans[0][1]["prompt_tokens"] == ans[2][1]["prompt_tokens"] > 200, ans
        s, r = chat(q(image(2, 1600, 900), "Cosa vedi?"))
        assert s == 200 and r["usage"]["prompt_tokens_details"]["cached_tokens"] >= 512, r["usage"]
        r2 = r["usage"]
        with ThreadPoolExecutor(4) as ex:
            rs = list(ex.map(lambda i: chat(q(image(10 + i, 320 + 64 * i, 400), "?")), range(6)))
        assert all(s == 200 for s, _ in rs), rs
        s, r = chat(q({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, "?"))
        assert 400 <= s < 500, (s, r)
        return (f"{ans[0][1]['prompt_tokens']} and {ans[1][1]['prompt_tokens']} prompt tokens, the large one resent: "
                f"{r2['prompt_tokens_details']['cached_tokens']} cached, same answer {ans[0][0] == ans[2][0]}")

    def structured():
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}, "c": {"enum": ["rosso", "verde"]},
                                                   "n": {"type": "array", "items": {"type": "boolean"}, "minItems": 3,
                                                         "maxItems": 3}},
                  "required": ["ok", "c", "n"], "additionalProperties": False}
        fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        with ThreadPoolExecutor(4) as ex:
            rs = list(ex.map(lambda i: chat([{"role": "user", "content": f"json {i}"}], 200, response_format=fmt), range(6)))
        for s, r in rs:
            assert s == 200, (s, r)
            c = r["choices"][0]
            assert c["finish_reason"] == "stop", (c["finish_reason"], c["message"]["content"][:300])
            o = json.loads(c["message"]["content"])
            assert set(o) == {"ok", "c", "n"} and len(o["n"]) == 3, o
        tools = [{"type": "function", "function": {"name": "meteo", "parameters": {
            "type": "object", "properties": {"domani": {"type": "boolean"}}, "required": ["domani"]}}}]
        s, r = chat([{"role": "user", "content": "che tempo fa?"}], 40, tools=tools)
        assert s == 200, (s, r)
        return "6 valid JSON answers, a request with tools"

    def refused():
        got = {}
        for name, args in {"too long": ("/v1/completions", {"prompt": prompt(CTX + 10), "max_tokens": 5}),
                           "logprobs": ("/v1/completions", {"prompt": [5], "max_tokens": 5, "logprobs": 3}),
                           "bad json": ("/v1/chat/completions", b"{nope"),
                           "no messages": ("/v1/chat/completions", {"messages": []}),
                           "bad token": ("/v1/completions", {"prompt": [10 ** 9], "max_tokens": 2}),
                           "negative budget": ("/v1/completions", {"prompt": [5], "max_tokens": -3})}.items():
            got[name] = call("POST", *args)[0]
        assert all(400 <= s < 500 for s in got.values()), got
        e = call("POST", "/v1/completions", {"model": "gpt-x", "prompt": prompt(CTX + 10), "max_tokens": 5})[1]["error"]
        assert e["code"] == "context_length_exceeded", e       # the alias and context middlewares are both installed
        p = prompt(CTX - 300)
        o, _ = complete(p, 200)
        assert len(o) == 200
        s, r = call("POST", "/v1/completions", {"prompt": prompt(CTX - 100), "temperature": 0, "ignore_eos": True})
        assert s == 200 or s == 400, (s, r)
        return f"{got}, context filled to {len(p) + len(o)}"

    def sampled():
        with ThreadPoolExecutor(6) as ex:
            rs = list(ex.map(lambda i: complete(prompt(500), 64, temperature=1.0, top_p=0.9, seed=i), range(12)))
        return f"{len(rs)} sampled answers"

    def bytes_ok():
        idle()
        s, v = call("GET", "/nv_verify?n=64")
        v = v[0] if isinstance(v, list) else v
        assert not any(v[k] for k in ("vram_bad", "ram_bad", "table_bad", "dev_bad_rows")), v
        st = call("GET", "/stats")[1]
        h = st["tiers"][0]["nv2"]["host"]
        assert not h["read_err"], h
        sch = st["scheduler"]
        if os.environ.get("STRESS_DRAFT_WINDOW"):
            assert st["draft_window"]["steps"] > 100, st["draft_window"]
            print("draft window", st["draft_window"], flush=True)
        return (f"CPU experts {h.get('cpu_experts')}, skip {st['tiers'][0]['vram']['prefill_skip']}, scheduler "
                f"{ {k: sch.get(k) for k in ('steps', 'no_pages', 'requeue_waits', 'verify_steps', 'corrections')} }")

    fuzz = int(os.environ.get("STRESS_FUZZ", "0"))      # seconds of random conversations instead of the sections
    if fuzz:
        def talk(seed):
            own, pairs = random.Random(seed), []
            draw = lambda n: [own.randrange(1000, 120000) for _ in range(n)]
            ids = draw(own.choice((30, 600, 2000, 4500)))
            for _ in range(8):
                o, _c = complete(ids, own.choice((5, 40, 90)))
                pairs.append((ids, o))
                ids = ids + o + draw(own.choice((1, 20, 300, 700, 2500)))
            return pairs
        t0, seed = time.time(), int(os.environ.get("STRESS_SEED", "0"))
        while time.time() - t0 < fuzz:
            def four():
                with ThreadPoolExecutor(4) as ex:
                    return judged(sum(ex.map(talk, range(seed, seed + 4)), []))
            section(f"conversations {seed}..{seed + 3}", four)
            seed += 4
        return
    for f in (single, concurrent, aborts, conversation, branches, chats, images, structured, refused, sampled, single,
              bytes_ok):
        rnd.seed(f.__name__)
        section(f.__name__, f)


def rss(pid):
    kb = 0
    for s in Path("/proc").glob("[0-9]*/stat"):
        try:
            f = s.read_text().rsplit(")", 1)[1].split()
            if int(f[3]) == pid:            # the server's session
                kb += int(next(x for x in (s.parent / "status").read_text().splitlines() if x.startswith("VmRSS")).split()[1])
        except (OSError, StopIteration, IndexError):
            pass
    return kb / 2 ** 20


def main():
    d, src = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    mode = sys.argv[3] if len(sys.argv) > 3 else "nvme"
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    if not (d / "experts.bin").is_file():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, __file__, "build", str(d), str(src)], check=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))      # a timeout: the server must not outlive the test
    p = start(d, mode, batch)
    try:
        r0 = rss(p.pid)
        stress()
        print(f"{mode}, {batch} at once: RSS {r0:.2f} -> {rss(p.pid):.2f} GiB, "
              + (f"FAILED: {FAILED}" if FAILED else "all ok"))
    finally:
        stop(p)
    sys.exit(bool(FAILED))


if __name__ == "__main__":
    if os.environ.get("STRESS_SERVER"):
        from bigmoe.vllm import serve
        sys.exit(serve.main())
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
