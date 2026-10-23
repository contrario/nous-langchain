"""K2.10: the recorder refuses to start on Python below 3.11."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, spec_of
from nous_langchain.serialize import serialize


def _args(pricing):
    decl = serialize(agent(Fake(model="claude-haiku-4-5",
                                script=[ai()])), **decl_a())
    spec = spec_of(decl, pricing)
    return (decl, pricing), dict(
        nous_version="g2", source_sha256=spec.source_sha256,
        smt_spec_sha256=spec.sha256(), pricing_sha256=spec.pricing_sha256)


def test_refuses_below_3_11(pricing, monkeypatch):
    from nous_langchain import record
    a, kw = _args(pricing)
    monkeypatch.setattr(record.sys, "version_info", (3, 10, 14, "final", 0))
    with pytest.raises(record.RecorderRefused) as e:
        record.NousRecorder(*a, **kw)
    assert e.value.code == 60


def test_starts_on_this_python(pricing):
    from nous_langchain import record
    a, kw = _args(pricing)
    assert record.NousRecorder(*a, **kw).event_count == 0
