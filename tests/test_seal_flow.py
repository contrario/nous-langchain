"""The flow as ruled at 08:57Z: record, seal, verify, certify, each
step its own process, the trace in core's persisted form."""
import dataclasses
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import TODAY, decl_b
from g2_support import Fake, ai, chain, recorder, spec_of
from nous_langchain import emit as _emit
from nous_langchain.emit import emit_bytes
from nous_langchain.serialize import serialize

ROOT = Path(__file__).resolve().parent.parent
SEAL = ROOT / "tools" / "nlc_seal.py"
# __dt_clock_v1__ core's verify reads the clock in smt_emit (emit_smt with
# today=None) for pricing staleness (90 days under --smt) and model
# removal. The child reads it at the date it is given, TODAY by default,
# so the flow does not depend on the day it runs. The assert fails the
# child if core stops reading the clock through that name.
NOUS = ("import sys\nsys.argv = ['nous'] + sys.argv[1:]\n"
        "import datetime as _dt\nimport smt_emit\n"
        "assert smt_emit.datetime is _dt.datetime, 'smt_emit clock'\n"
        "class _Day(_dt.datetime):\n"
        "    @classmethod\n"
        "    def now(cls, tz=None):\n"
        "        return cls(%d, %d, %d, tzinfo=tz)\n"
        "smt_emit.datetime = _Day\nimport cli\n"
        "try:\n    rc = cli.main()\nexcept SystemExit as e:\n"
        "    rc = e.code\nsys.exit(rc if isinstance(rc, int) else 1)\n")
# __s516_nlc13_v1__ core's pricing retires gpt-5-mini after 2026-12-11 and
# "nous verify" reads today's date: this flow's Router declares and
# plays gpt-4o-mini (cheaper, under cost_cap; core's table removes it
# after 2027-01-14, later than TODAY).
ROUTER = "gpt-4o-mini"


def _souls():
    s = decl_b()["souls"]
    s["Router"] = dict(s["Router"], mind=ROUTER)
    return s


def _env(tmp):
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    return {"PATH": os.environ.get("PATH", ""), "HOME": str(home)}


def _seal(args, cwd, tmp):
    return subprocess.run([sys.executable, "-I", str(SEAL)] + args,
                          cwd=cwd, capture_output=True, text=True,
                          env=_env(tmp))


def _nous(args, cwd, tmp, day=TODAY):
    code = NOUS % (day.year, day.month, day.day)
    return subprocess.run([sys.executable, "-I", "-c", code] + args,
                          cwd=cwd, capture_output=True, text=True,
                          env=_env(tmp))


def _prices():
    return str(Path(os.environ["NLC_CORE_REPO"]) / "pricing"
               / "defaults.toml")


def _record(pricing, calls=None):
    models = {"Router": Fake(model=ROUTER, script=[ai()]),
              "Researcher": Fake(model="deepseek-flash", script=[ai()]),
              "Writer": Fake(model="claude-haiku-4-5", script=[ai()])}
    g = chain(models, calls)
    decl = serialize(g, **decl_b(souls=_souls()))
    rec = recorder(decl, pricing)
    g.invoke({"n": 0}, {"callbacks": [rec]})
    return decl, rec.finalize()


def _flow(pricing, tmp, form, calls=None):
    decl, env = _record(pricing, calls)
    w = tmp / "w"
    w.mkdir()
    (w / "b.nous").write_text(emit_bytes(decl))
    if form == "nulls":
        (w / "run.json").write_text(env.model_dump_json())
    else:
        (w / "run.json").write_text(json.dumps(env.persisted_dict(),
                                               indent=2))
    s = _seal(["run.json", "run.sealed.json"], w, tmp)
    assert s.returncode == 0, s.stdout + s.stderr
    assert "LANGCHAIN_MODULES 0" in s.stdout
    v = _nous(["verify", "b.nous", "--smt", "--no-lint", "--prices",
               _prices(), "--key-path", str(tmp / "op.key"),
               "--manifest-out", "m.json"], w, tmp)
    assert v.returncode == 0, v.stdout + v.stderr
    c = _nous(["conformance", "verify", "run.sealed.json", "--manifest",
               "m.json", "--prices", _prices(), "--source", "b.nous"],
              w, tmp)
    return w, c


@pytest.mark.parametrize("form", ["nulls", "persisted"])
def test_record_seal_verify_certify(pricing, tmp_path, form):
    from conformance import verify_certificate_from_json
    w, c = _flow(pricing, tmp_path, form)
    assert c.returncode == 0, c.stdout + c.stderr
    k = _nous(["conformance", "certify", "run.sealed.json", "--manifest",
               "m.json", "--prices", _prices(), "--source", "b.nous",
               "--out", "cert.json", "--key-path",
               str(tmp_path / "op.key"), "--issued-utc",
               "2026-10-23T00:00:00Z"], w, tmp_path)
    assert k.returncode == 0, k.stdout + k.stderr
    r = verify_certificate_from_json(*(
        (w / n).read_text() for n in ("cert.json", "run.sealed.json",
                                      "m.json")))
    assert r.verdict == "PASS", r.errors
    assert r.trace_binding.ok and r.trace_signature.ok


def test_the_extra_call_fails(pricing, tmp_path):
    _, c = _flow(pricing, tmp_path, "persisted", {"Router": 2})
    assert c.returncode == 1
    assert re.search(r"assumption_discharge\s+FAIL", c.stdout)


def test_refusals_write_nothing(pricing, tmp_path):
    _, env = _record(pricing)
    w = tmp_path / "r"
    w.mkdir()
    (w / "run.json").write_text(json.dumps(env.persisted_dict()))
    assert _seal(["run.json", "sealed.json"], w, tmp_path).returncode == 0
    r1 = _seal(["sealed.json", "again.json"], w, tmp_path)
    (w / "junk.json").write_text("not json")
    r2 = _seal(["junk.json", "j.json"], w, tmp_path)
    before = (w / "sealed.json").read_bytes()
    r3 = _seal(["run.json", "sealed.json"], w, tmp_path)
    assert [r.returncode for r in (r1, r2, r3)] == [2, 2, 2]
    assert all("NOTHING_WRITTEN" in r.stdout for r in (r1, r2, r3))
    assert not (w / "again.json").exists() and not (w / "j.json").exists()
    assert (w / "sealed.json").read_bytes() == before


def test_the_readme_names_the_flow():
    text = (ROOT / "README.md").read_text()
    m = re.search(r"^## Recording and sealing a run\n(.*?)(?=^## |\Z)",
                  text, re.S | re.M)
    assert m, "no section"
    sec = m.group(1)
    order = [sec.find(t) for t in ("NousRecorder", "tools/nlc_seal.py",
                                   "nous conformance verify",
                                   "nous conformance certify")]
    assert all(i >= 0 for i in order) and order == sorted(order)
    assert "persisted_dict" in sec


def test_the_readme_installs_the_solver_before_it_is_used():
    text = (ROOT / "README.md").read_text()
    install = text.find('       pip install "nous-lang[smt]"\n')
    assert 0 <= install < text.find("       nous verify X.nous --smt ")
    assert any(r.startswith("z3-solver") and "smt" in r.partition(";")[2]
               for r in importlib.metadata.requires("nous-lang"))


def test_the_readme_asks_for_one_core_version(pricing):
    text = " ".join((ROOT / "README.md").read_text().split())
    assert "Use one nous-lang version for all four steps" in text
    graph = chain({"model": Fake(model=ROUTER, script=[ai()])})
    spec = spec_of(serialize(graph, **decl_b(
        souls={"model": {"mind": ROUTER, "tier": "Tier1", "input": 10,
                         "output": 10}})), pricing)
    other = dataclasses.replace(spec, nous_version="0.0.1")
    assert other.sha256() != spec.sha256()


def _verify_one(tmp, mind, day):
    """nous verify --smt of a one-soul declaration, its clock at day."""
    raw = json.dumps({"schema": _emit.SCHEMA,
                      "world": {"name": "W", "cost_cap": "0.50",
                                "currency": "USD", "max_ticks": 1},
                      "souls": [{"name": "model", "mind": mind,
                                 "tier": "Tier1", "input": 1000,
                                 "output": 200}],
                      "events": []}).encode("ascii")
    w = tmp / "v"
    w.mkdir()
    (w / "b.nous").write_text(emit_bytes(raw))
    return _nous(["verify", "b.nous", "--smt", "--no-lint", "--prices",
                  _prices(), "--key-path", str(tmp / "op.key"),
                  "--manifest-out", "m.json"], w, tmp, day)


def test_c01_the_child_reads_the_given_date(tmp_path):
    # gpt-5-mini is removed after 2026-12-11 in core's table; at TODAY it
    # verifies, so the child did not read the real date.
    v = _verify_one(tmp_path, "gpt-5-mini", TODAY)
    assert v.returncode == 0, v.stdout + v.stderr


def test_c02_a_given_late_date_reaches_the_staleness_check(pricing,
                                                           tmp_path):
    # __s520_nlc14_v1__ the day comes from the pinned core's table: 90 days
    # after the entry was verified it still verifies, at 91 core refuses it
    # as too old. A model the table removes by then is refused as removed
    # first, as gpt-4o-mini is from core 14.0.0 on.
    from datetime import timedelta
    mind = "claude-haiku-4-5"
    _, entry = pricing.resolve(mind)
    for days, ok in ((90, True), (91, False)):
        t = tmp_path / str(days)
        t.mkdir()
        v = _verify_one(t, mind,
                        entry.verified_date + timedelta(days=days))
        out = v.stdout + v.stderr
        assert (v.returncode == 0) is ok, out
        assert ("too old" in out) is not ok, out
