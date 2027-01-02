import shutil
import subprocess
from pathlib import Path

import pytest

from bigmoe import system

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("g++") or not {"avx2", "fma", "f16c"} <= system.cpu_flags(), reason="needs g++ and AVX2")
def test_trellis_kernels_match_the_scalar_reference(tmp_path):
    exe = tmp_path / "cpu_lane"
    subprocess.run(["g++", "-O2", "-mavx2", "-mfma", "-mf16c", "-std=c++17", f"-I{ROOT}/src/bigmoe/engine/kernels/nv2",
                    str(ROOT / "tests/native/cpu_lane.cpp"), "-o", str(exe), "-lpthread"], check=True, capture_output=True)
    r = subprocess.run([str(exe), "check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
