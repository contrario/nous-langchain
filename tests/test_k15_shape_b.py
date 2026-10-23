"""K1.5: shape B, written by G1 with no nervous_system, gives C1 to C5 as
G0's kill criteria state, and the same spec and z3 verdicts as G0's B."""
import dataclasses

import pytest

from conftest import TODAY, core_checks, decl_b, make_chain, trace
from nous_langchain.emit import emit_bytes
from nous_langchain.serialize import serialize


@pytest.fixture(scope="module")
def emitted():
    return emit_bytes(serialize(make_chain(), **decl_b()))


def test_c1_to_c3(emitted, pricing):
    prog, v, vr, spec = core_checks(emitted, pricing)
    assert sorted(s.name for s in prog.souls) == [
        "Researcher", "Router", "Writer"]
    assert prog.nervous_system is None or not prog.nervous_system
    assert v.ok and not v.errors
    assert vr.ok


def test_c4_proven_and_refuted(emitted, pricing):
    from smt_verify import verify
    _, _, _, spec = core_checks(emitted, pricing)
    assert verify(spec).verdict == "proven"
    low = emit_bytes(serialize(make_chain(), **decl_b(cost_cap="0.0001")))
    _, _, _, spec_low = core_checks(low, pricing)
    assert verify(spec_low).verdict == "refuted"


def test_spec_equals_g0_b_but_the_source_hash(emitted, pricing, g0_b_text):
    _, _, _, mine = core_checks(emitted, pricing)
    _, _, _, g0 = core_checks(g0_b_text, pricing)
    diff = [f.name for f in dataclasses.fields(mine)
            if getattr(mine, f.name) != getattr(g0, f.name)]
    assert diff == ["source_sha256"]


def _c5(spec, pricing, rows):
    from conformance import verify_conformance
    from manifest import manifest_from_verify
    from smt_verify import verify
    man = manifest_from_verify(verify(spec), nous_version="g1")
    return verify_conformance(trace(spec, rows), man, spec, pricing)


CLEAN = [(0, "Router", "llm_call", 900, 150, None),
         (0, "Researcher", "llm_call", 2500, 900, None),
         (0, "Writer", "llm_call", 2800, 1400, None)]


def test_c5_clean_ok(emitted, pricing):
    _, _, _, spec = core_checks(emitted, pricing)
    assert _c5(spec, pricing, CLEAN).ok is True


def test_c5_extra_call_fails(emitted, pricing):
    _, _, _, spec = core_checks(emitted, pricing)
    rows = CLEAN + [(1, "Router", "llm_call", 900, 150, None)]
    assert _c5(spec, pricing, rows).ok is False


def test_c5_tokens_over_fails(emitted, pricing):
    _, _, _, spec = core_checks(emitted, pricing)
    rows = CLEAN[:2] + [(0, "Writer", "llm_call", 2800, 1501, None)]
    assert _c5(spec, pricing, rows).ok is False


def test_c5_undeclared_soul_refused(emitted, pricing):
    from conformance import ConformancePreconditionError
    _, _, _, spec = core_checks(emitted, pricing)
    rows = CLEAN + [(0, "Ghost", "llm_call", 10, 10, None)]
    with pytest.raises(ConformancePreconditionError):
        _c5(spec, pricing, rows)


def test_c5_zero_cost_tool_call_accepted(emitted, pricing):
    _, _, _, spec = core_checks(emitted, pricing)
    rows = CLEAN + [(0, "Router", "tool_call", 0, 0, "lookup")]
    assert _c5(spec, pricing, rows).ok is True


def test_today_is_pinned():
    assert TODAY.isoformat() == "2026-10-23"
