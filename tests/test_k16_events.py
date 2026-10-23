"""K1.6: create_agent with two tools gives a world of declared events
with no messages that passes C1 to C3, z3 and conformance."""
import pytest

from conftest import core_checks, decl_a, make_agent, trace
from nous_langchain.emit import emit_bytes
from nous_langchain.serialize import serialize


@pytest.fixture(scope="module")
def emitted():
    return emit_bytes(serialize(make_agent(), **decl_a()))


def test_c1_to_c3_and_events(emitted, pricing):
    prog, v, vr, spec = core_checks(emitted, pricing)
    assert list(prog.world.events) == ["get_weather", "search_docs"]
    assert not prog.messages
    assert v.ok and not v.errors
    assert vr.ok
    assert tuple(spec.declared_events) == ("get_weather", "search_docs")


def test_z3_proven(emitted, pricing):
    from smt_verify import verify
    _, _, _, spec = core_checks(emitted, pricing)
    assert verify(spec).verdict == "proven"


def _conf(spec, pricing, labels):
    from conformance import verify_conformance
    from manifest import manifest_from_verify
    from smt_verify import verify
    rows = [(0, "model", "llm_call", 3000, 500, None)]
    rows += [(1 + i, "model", "tool_call", 0, 0, lab)
             for i, lab in enumerate(labels)]
    man = manifest_from_verify(verify(spec), nous_version="g1")
    return verify_conformance(trace(spec, rows), man, spec, pricing)


def test_declared_labels_ok(emitted, pricing):
    _, _, _, spec = core_checks(emitted, pricing)
    assert _conf(spec, pricing, ["search_docs", "get_weather"]).ok is True


def test_undeclared_label_refused(emitted, pricing):
    from conformance import ConformancePreconditionError
    _, _, _, spec = core_checks(emitted, pricing)
    with pytest.raises(ConformancePreconditionError):
        _conf(spec, pricing, ["search_docs", "delete_all"])
