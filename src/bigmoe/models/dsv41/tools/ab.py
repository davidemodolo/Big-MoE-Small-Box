"""What each speed change is worth on this box, with the real model: one server start per variant, one thing changed in
each, the long-context benchmark (bench/longctx.py) on all of them. The base runs first and last, so the difference
between the two shows the noise. Finished variants are kept: run it again with the same --out to go on.

  python -m bigmoe.models.dsv41.tools.ab --out DIR [--only base prefill-skip-off ...] [--tokens 1024 8192 24576]
  python -m bigmoe.models.dsv41.tools.ab --dry-run

Greedy answers can differ between variants in mode nvme (the CPU lane rounds differently from the GPU), and with them the
number of tokens decoded; quality is measured by tools/quality.py and by `bigmoe verify`, not here.
"""
import argparse
import json
from pathlib import Path

from .. import PLANNER_COST, PLANNER_COST_AVX2, VBMI_FLAGS

TOKENS = (1024, 8192, 24576)        # the last one is past 16,384, where index_select.py works


def planner(cost: str, cpu_ms: float) -> str:
    v = cost.split(",")
    v[4] = f"{cpu_ms:g}"            # ms per expert on the CPU lane (Pol in nv2_host.cpp)
    return ",".join(v)


def variants(cores, cpu_flags) -> dict:
    """{name: AutoBox arguments}"""
    cost = PLANNER_COST if VBMI_FLAGS <= cpu_flags else PLANNER_COST_AVX2
    out = {"base": {},
           "prefill-skip-off": {"env": {"DSV41_EC_PREFILL_SKIP": "0"}},
           "index-select-off": {"env": {"DSV41_EC_INDEX_SELECT": "0"}},
           "draft-auto": {"env": {"DSV41_DRAFT_WINDOW": "auto"}},          # engine/draft_window.py
           "draft-0.7": {"env": {"EXL3_DSPARK_CONF": "0.7"}},
           "draft-off": {"speculation": "none"}}
    smt = [c for c in cores if len(c.threads) > 1]
    if smt and len(smt) < len(cores):
        out["e-cores-off"] = {"env": {"DSV41_NV_CPU_CPUS": ",".join(str(c.threads[0]) for c in smt[1:])}}
    now = float(cost.split(",")[4])
    for f in (0.75, 1.3, 1.7):
        out[f"planner-cpu-{now * f:.2f}"] = {"env": {"DSV41_NV_POL": planner(cost, round(now * f, 2))}}
    out["base-again"] = {}
    return out


def report(results: dict) -> str:
    """{variant: longctx result} -> a table; percentages against the mean of the base runs"""
    bases = [results[k]["runs"] for k in ("base", "base-again") if k in results]
    sizes = sorted({n for r in results.values() for n in r["runs"]}, key=int)
    lines = ["variant | " + " | ".join(f"{n} tokens: prefill, decode tok/s" for n in sizes)]

    def cell(run, n):
        if not run or "error" in run:
            return "failed" if run else "-"
        txt = []
        for key in ("prefill_tok_s", "decode_tok_s"):
            ref = [b[n][key] for b in bases if (b.get(n) or {}).get(key)]
            v = run.get(key)
            txt.append(f"{v} ({(v / (sum(ref) / len(ref)) - 1) * 100:+.1f}%)" if v and ref else str(v))
        return ", ".join(txt)
    return "\n".join(lines + [f"{k} | " + " | ".join(cell(r["runs"].get(n), n) for n in sizes)
                              for k, r in results.items()])


def run(out: Path, todo: dict, tokens, *, make_box, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    box = None
    try:
        for name, kw in todo.items():
            f = out / f"{name}.json"
            if f.is_file() and "finished" in json.loads(f.read_text()):
                log(f"[ab] {name}: done already ({f})")
                continue
            log(f"[ab] {name}: {kw}")
            box = make_box(**kw)
            box.start(restart=True)
            box.bench(list(tokens), prefill_tokens=(), out=f, log=log)
    finally:
        if box is not None:
            box.stop()
    res = {k: json.loads((out / f"{k}.json").read_text()) for k in todo if (out / f"{k}.json").is_file()}
    text = report(res)
    (out / "report.txt").write_text(text + "\n")
    log(text)
    return res


def main(argv=None):
    from .... import system
    from ....autobox import AutoBox
    ap = argparse.ArgumentParser(description="one server start per variant; see the module's docstring")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--only", nargs="+", metavar="VARIANT")
    ap.add_argument("--tokens", type=int, nargs="+", default=list(TOKENS))
    ap.add_argument("--dry-run", action="store_true", help="list the variants")
    a = ap.parse_args(argv)
    todo = variants(system.cpu_cores(), system.cpu_flags())
    if a.only:
        if set(a.only) - set(todo):
            ap.error(f"unknown variants {sorted(set(a.only) - set(todo))}; there are {list(todo)}")
        todo = {k: todo[k] for k in a.only}
    if a.dry_run:
        for k, kw in todo.items():
            AutoBox(a.model, **kw)          # the options are valid
            print(f"{k:22s} {kw}")
        return 0
    if not a.out:
        ap.error("--out is required")
    run(a.out, todo, a.tokens, make_box=lambda **kw: AutoBox(a.model, **kw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
