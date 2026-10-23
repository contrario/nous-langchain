"""K1.1: one compiled graph, byte-identical JSON and .nous across
processes with different PYTHONHASHSEED."""
import os
import subprocess
import sys
from pathlib import Path

CHILD = Path(__file__).resolve().parent / "_det_child.py"


def _run(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    p = subprocess.run([sys.executable, str(CHILD)], capture_output=True,
                       text=True, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout


def test_k11_byte_identical_across_hash_seeds():
    outs = {seed: _run(seed) for seed in range(6)}
    first = outs[0]
    assert first.count("\n") == 2
    for seed, out in outs.items():
        assert out == first, "seed %d differs" % seed
