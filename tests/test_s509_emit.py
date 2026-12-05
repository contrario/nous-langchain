"""S509 gate EM: what emit accepts, core reads back unchanged (AUDIT F5),
and the emit CLI refuses with 2 where it raised (F14). The generators are
P01's, seed 20261130."""
import json
import random
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from nous_langchain import emit as E

SRC = Path(__file__).resolve().parent.parent / "src"
H = "0" * 64
REAL = [
    "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18", "o3-2025-04-16",
    "gpt-5-2025-08-07", "gpt-5-mini-2025-08-07", "o1-2024-12-17",
    "deepseek-r1-0528", "claude-3-5-haiku-20241022",
    "claude-haiku-4-5-20251001", "claude-haiku-4-5", "gpt-5-mini",
    "mistral-small-2503", "claude-sonnet-4-5-20250929",
]
LEADING_ZERO = {"gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18",
                "o3-2025-04-16", "gpt-5-2025-08-07",
                "gpt-5-mini-2025-08-07", "deepseek-r1-0528"}


def decl(mind="claude-haiku-4-5", cost="0.50"):
    return json.dumps({"schema": E.SCHEMA,
                       "world": {"name": "W", "cost_cap": cost,
                                 "currency": "USD", "max_ticks": 4},
                       "souls": [{"name": "model", "mind": mind,
                                  "tier": "Tier1", "input": 10,
                                  "output": 10}],
                       "events": []}).encode("ascii")


def outcome(raw):
    """REFUSED code, EXACT, or MISMATCH: core's read against emit's."""
    from parser import parse_nous
    try:
        doc = E.check(raw)
    except E.EmitRefused as e:
        return ("REFUSED", e.code)
    prog = parse_nous(E.emit_bytes(raw))
    got = (prog.world.cost_cap.amount, prog.souls[0].mind.model)
    want = (Decimal(doc["world"]["cost_cap"]), doc["souls"][0]["mind"])
    return ("EXACT", None) if got == want else ("MISMATCH", got)


def test_e01_real_ids_refused_or_exact():
    res = {m: outcome(decl(mind=m)) for m in REAL}
    assert {m for m, r in res.items() if r == ("REFUSED", 19)} \
        == LEADING_ZERO, res
    assert all(r == ("EXACT", None) for m, r in res.items()
               if m not in LEADING_ZERO), res


def test_e02_generated_names_never_mismatch():
    rng = random.Random(20261130)
    n = {"EXACT": 0, "REFUSED": 0, "MISMATCH": 0}
    for _ in range(4000):
        parts = [rng.choice(["gpt", "claude", "llama", "x"])]
        for _ in range(rng.randint(1, 4)):
            parts.append(rng.choice([
                "%d" % rng.randint(0, 99), "%02d" % rng.randint(0, 9),
                "%d%s" % (rng.randint(0, 9), rng.choice("bko")),
                "0%d%s" % (rng.randint(0, 9), rng.choice("bko")),
                rng.choice(["mini", "pro", "flash"])]))
        n[outcome(decl(mind="-".join(parts)))[0]] += 1
    assert n["MISMATCH"] == 0, n
    assert n["EXACT"] >= 1000 and n["REFUSED"] >= 1000, n


def test_e03_cost_cap_core_reads_as_another_number():
    assert outcome(decl(cost="123456789012.123456789012")) \
        == ("REFUSED", 21)


def test_e04_generated_costs_never_mismatch():
    rng = random.Random(20261130)
    n = {"EXACT": 0, "REFUSED": 0, "MISMATCH": 0}
    for _ in range(2000):
        whole = str(rng.randint(0, 10 ** rng.randint(1, 12) - 1))
        frac = "".join(rng.choice("0123456789")
                       for _ in range(rng.randint(1, 12)))
        n[outcome(decl(cost=whole + "." + frac))[0]] += 1
    assert n["MISMATCH"] == 0, n
    assert n["EXACT"] >= 200 and n["REFUSED"] >= 200, n


@pytest.mark.parametrize("mind,cost", [
    ("claude-haiku-4-5", "0.50"), ("o1-2024-12-17", "1234.567890123456"),
    ("mistral-small-2503", "0.000000000001"), ("gpt-5-0", "999999999999"),
    ("claude-sonnet-4-5-20250929", "12")])
def test_e05_controls_stay_exact(mind, cost):
    assert outcome(decl(mind=mind, cost=cost)) == ("EXACT", None)


def cli(*args):
    return subprocess.run([sys.executable, "-I", "-c",
                           "import sys; sys.path.insert(0, %r); "
                           "from nous_langchain.emit import main; "
                           "sys.exit(main(sys.argv[1:]))" % str(SRC)]
                          + [str(a) for a in args],
                          capture_output=True, text=True)


def refused(p, code):
    assert p.returncode == 2, (p.returncode, p.stderr[-300:])
    assert "REFUSE %d" % code in p.stderr and "NOTHING_WRITTEN" in \
        p.stderr, p.stderr[-300:]
    assert "Traceback" not in p.stderr


def test_e06_deep_nesting_refuses_12(tmp_path):
    with pytest.raises(E.EmitRefused) as e:
        E.check(b"[" * 30000)
    assert e.value.code == 12
    src = tmp_path / "in.json"
    src.write_bytes(b"[" * 30000)
    out = tmp_path / "out.nous"
    refused(cli(src, out), 12)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["in.json"]


def test_e07_input_missing_refuses_25(tmp_path):
    refused(cli(tmp_path / "nope.json", tmp_path / "out.nous"), 25)
    assert list(tmp_path.iterdir()) == []


def test_e08_input_a_directory_refuses_25(tmp_path):
    (tmp_path / "adir").mkdir()
    refused(cli(tmp_path / "adir", tmp_path / "out.nous"), 25)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["adir"]


def test_e09_output_dir_missing_refuses_26(tmp_path):
    src = tmp_path / "in.json"
    src.write_bytes(decl())
    refused(cli(src, tmp_path / "no" / "such" / "out.nous"), 26)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["in.json"]


def test_e10_output_a_directory_refuses_26(tmp_path):
    src = tmp_path / "in.json"
    src.write_bytes(decl())
    (tmp_path / "out.nous").mkdir()
    refused(cli(src, tmp_path / "out.nous"), 26)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["in.json",
                                                           "out.nous"]
    assert list((tmp_path / "out.nous").iterdir()) == []


def test_e11_recorder_deep_nesting_refuses_61(pricing):
    from nous_langchain.record import NousRecorder, RecorderRefused
    with pytest.raises(RecorderRefused) as e:
        NousRecorder(b"[" * 30000, pricing, nous_version="t",
                     source_sha256=H, smt_spec_sha256=H, pricing_sha256=H)
    assert e.value.code == 61
