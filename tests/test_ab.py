"""models/dsv41/tools/ab.py without a server."""
import json

from bigmoe.system import Core
from bigmoe.models.dsv41.tools import ab


def test_variants():
    cores = [Core((2 * i, 2 * i + 1)) for i in range(6)] + [Core((i,)) for i in range(12, 16)]
    v = ab.variants(cores, {"avx2"})
    assert list(v)[0] == "base" and list(v)[-1] == "base-again" and v["base"] == v["base-again"] == {}
    assert v["e-cores-off"]["env"]["DSV41_NV_CPU_CPUS"] == "2,4,6,8,10"
    assert "e-cores-off" not in ab.variants(cores[:6], {"avx2"})
    assert ab.planner("1,2,3,4,0.43,6", 0.56) == "1,2,3,4,0.56,6"


def test_resumes_reports_and_stops_the_server(tmp_path):
    log, speed = [], {"base": 10.0, "x": 12.0, "base-again": 10.0}

    class Box:
        def __init__(self, **kw):
            pass

        def start(self, restart):
            log.append("start")

        def stop(self):
            log.append("stop")

        def bench(self, tokens, prefill_tokens, out, log):
            r = {"prefill_tok_s": 100.0, "decode_tok_s": speed[out.stem]}
            out.write_text(json.dumps({"runs": {str(n): r for n in tokens}, "finished": "now"}))
    todo = {"base": {}, "x": {}, "base-again": {}}
    ab.run(tmp_path, {"base": {}}, [1024], make_box=Box, log=lambda m: None)
    res = ab.run(tmp_path, todo, [1024], make_box=Box, log=lambda m: None)
    assert log == ["start", "stop", "start", "start", "stop"] and list(res) == list(todo)
    assert "x | 100.0 (+0.0%), 12.0 (+20.0%)" in (tmp_path / "report.txt").read_text()
    res["x"]["runs"]["1024"] = {"error": "OOM"}
    assert "x | failed" in ab.report(res)
