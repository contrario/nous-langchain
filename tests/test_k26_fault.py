"""K2.6: a fault inside the recorder never alters the run (raise_error
False). It marks the recorder faulted and finalize refuses. Driven red
by an injected fault."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, invoke, recorder
from nous_langchain.serialize import serialize


def _script():
    return [ai(tools=["search_docs"]), ai("final")]


def _shape(out):
    return [(type(x).__name__, x.content) for x in out["messages"]]


@pytest.mark.parametrize("inner", ["_on_start", "_on_end", "_on_tool"])
def test_a_fault_never_alters_the_run(pricing, monkeypatch, inner):
    from nous_langchain.record import RecorderRefused
    m0 = Fake(model="claude-haiku-4-5", script=_script())
    base = invoke(agent(m0), None)
    m1 = Fake(model="claude-haiku-4-5", script=_script())
    g = agent(m1)
    rec = recorder(serialize(g, **decl_a()), pricing)
    assert rec.raise_error is False

    def boom(*a, **k):
        raise ZeroDivisionError("injected")
    monkeypatch.setattr(rec, inner, boom)
    out = invoke(g, rec)
    assert _shape(out) == _shape(base)
    assert m1.calls == m0.calls == 2
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    assert e.value.code == 64
