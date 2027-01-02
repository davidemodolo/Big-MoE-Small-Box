"""The whole engine (VRAM / RAM / NVMe tiers, CPU lane, staged prefill, prefill skip) on a tiny random DeepSeek-V4.1,
quantized here to EXL3 2 or 2.5 bpw: no download, ~2 minutes per rate, a few hundred MB of VRAM. Not collected by pytest.

  python tests/gpu_tiny_engine.py DIR [2|2.5]      with the runtime's Python and PYTHONPATH=src; DIR on a disk with O_DIRECT

Runs the same prompts through plain exllamav3 (ref), mode nvme-exact, and mode nvme without and with the prefill skip,
in tiers small enough that every lane is used. Fails if nvme-exact is not bit-identical to ref, if nvme is further from
it than rounding, or if a tier holds a wrong byte.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E, LAYERS, SLOT = 64, 8, 61440
RUNS = (("ref", 0), ("exact", 0), ("nvme", 0), ("nvme", 1))


def build(d: Path, bits: str):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from bigmoe.store import exl3_store_v2
    from exllamav3.conversion.convert_model import main, parser, prepare
    sys.path.insert(0, str(HERE))
    import tiny_dsv41
    tiny_dsv41.make(str(d / "src"), moe_intermediate_size=256, n_routed_experts=E)
    cal = torch.randint(4, 512, (6, 512), generator=torch.Generator().manual_seed(9))
    save_file({"input_ids": cal}, str(d / "cal.safetensors"))
    args, state, ok, err = prepare(parser.parse_args(
        ["-i", str(d / "src"), "-w", str(d / "work"), "-o", str(d / "exl3"), "-b", bits, "-hb", "6", "-mb", "4",
         "-cd", str(d / "cal.safetensors"), "-cr", "6", "-cc", "512"]))
    assert ok, err
    main(args, state)
    with safe_open(str(d / "exl3/model.safetensors"), "pt") as f:
        index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in f.keys()}}
    (d / "exl3/model.safetensors.index.json").write_text(json.dumps(index))
    exl3_store_v2.pack(str(d / "exl3"), str(d), "experts")
    rnd = random.Random(0)
    (d / "warm.json").write_text(json.dumps({f"layers.{i}.ffn": [rnd.random() for _ in range(E)] for i in range(LAYERS)}))


def run(d: Path, mode: str, skip: str):
    from bigmoe import system
    from bigmoe.cpus import format_cpus, plan_layout
    lay = plan_layout(system.cpu_cores())
    kernels = Path(os.environ.get("BIGMOE_HOME", Path.home() / ".cache/bigmoe")) / "kernels"
    env = dict(BIGMOE_ENGINE_PREFIX="DSV41_", DSV41_NV_CPU=str(int(mode == "nvme")), DSV41_EC_RESERVE_GB="3.0",
               DSV41_NV_POL="9,9,9,9,0.01,0.001,9,0.001,0.001,0.001",       # the planner prefers the CPU lane
               DSV41_EC_STAGE_SLOTS=str(E), DSV41_EC_STAGE_MIN="512", DSV41_EC_ELASTIC_GB="0.001",
               DSV41_NV_RAM_GB="0.021", DSV41_MAIN_CPUS=format_cpus(lay.main), DSV41_NV_CTL_CPU=str(lay.controller),
               DSV41_NV_CPU_CPUS=format_cpus(lay.lane), DSV41_NV_READER_CPUS=format_cpus(lay.readers),
               DSV41_NV_SLRU="80", DSV41_RC_INTERVAL="256", DSV41_EC_WARM=str(d / "warm.json"),
               EXL3_DSPARK_CONF="0.0")
    for n in ("ec", "nv2", "x16"):
        env[f"BIGMOE_{n.upper()}_BUILD"] = str(max(kernels.glob(f"bigmoe_{n}-*"), key=os.path.getmtime))
    if mode != "ref":
        env["DSV41_NV_STORE"] = str(d / "experts.bin")
    if mode == "nvme":
        env.update(DSV41_EC_WARM_PREFILL="1", DSV41_EC_PREFILL_SKIP=skip)
    os.environ.update(env)
    import torch
    from bigmoe.vllm.engine import ExlEngine
    if mode != "ref":
        from bigmoe.engine import tiers
        attach, real = tiers.attach, torch.cuda.mem_get_info

        def small(model):       # a VRAM pool of 64 slots
            torch.cuda.mem_get_info = lambda dev=None: (3 * 1024 ** 3 + 64 * SLOT, 24 * 1024 ** 3)
            try:
                return attach(model)
            finally:
                torch.cuda.mem_get_info = real
        tiers.attach = small
    e = ExlEngine("dsv41", ["-m", str(d / "exl3"), "-cs", "16384", "--max-batch-size", "4", "-chunk_size", "1024",
                            "-rcs", "0.5", "-mtp"])
    e.load()
    from exllamav3.generator import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    first, forward = [], e.model.forward

    def capture(*a, **kw):
        y = forward(*a, **kw)
        first.append(y[0, 0].float().cpu())
        return y
    e.model.forward = capture
    out = {}
    for n in (40, 700, 3000, 5000):
        ids, toks = torch.randint(4, 512, (1, n), generator=torch.Generator().manual_seed(n)), []
        first.clear()
        with torch.inference_mode():
            e.gen.enqueue(Job(input_ids=ids, max_new_tokens=48, sampler=ArgmaxSampler(), stop_conditions=[]))
            while e.gen.num_remaining_jobs():
                for r in e.gen.iterate():
                    if r.get("token_ids") is not None:
                        toks += r["token_ids"].view(-1).tolist()
        out[n] = (toks, first[0].clone())
    st = {}
    if mode != "ref":
        from bigmoe.engine import index_select
        s = tiers.summary()[0]
        st = {"verify": e.nv_verify(64), "host": s["nv2"]["host"], "stage": s["vram"]["stage"],
              "skip": s["vram"]["prefill_skip"], "index": dict(index_select.STATS)}
    torch.save((out, st), str(d / f"{mode}{skip}.pt"))
    sys.stdout.flush()
    os._exit(0)                # (the engine's threads)


def compare(d: Path):
    import torch
    got = {f"{m}{s}": torch.load(str(d / f"{m}{s}.pt")) for m, s in RUNS}
    ref = got["ref0"][0]
    for name, (out, st) in got.items():
        diff = {n: round(float((ref[n][1] - out[n][1]).abs().max()), 4) for n in ref}
        same = {n: sum(a == b for a, b in zip(ref[n][0], out[n][0])) for n in ref}
        h = st.get("host", {})
        print(f"{name:8s} first logits' max difference {diff}, equal tokens of 48 {same}, CPU experts {h.get('cpu_experts')}, "
              f"staged {st.get('stage', {}).get('experts')}, skip {st.get('skip')}, index {st.get('index')}")
        if st:
            v = st["verify"][0] if isinstance(st["verify"], list) else st["verify"]
            assert st["index"]["whole_pool"] > 0, "index selection"
            assert not any(v[k] for k in ("vram_bad", "ram_bad", "table_bad", "dev_bad_rows")) and not h["read_err"], v
        assert max(diff.values()) <= (0.0 if name == "exact0" else 0.1), name
        assert name != "exact0" or all(v == 48 for v in same.values()), "decode"
        assert ("nvme" in name) == bool(h.get("cpu_experts")), "CPU lane"
    assert got["nvme1"][1]["skip"]["dead_chunks"] == 6
    print("ok")


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 4:
        run(d, sys.argv[2], sys.argv[3])
    d.mkdir(parents=True, exist_ok=True)
    build(d, sys.argv[2] if len(sys.argv) > 2 else "2.5")
    for m, s in RUNS:
        subprocess.run([sys.executable, __file__, str(d), m, str(s)], check=True, timeout=120)
    compare(d)
