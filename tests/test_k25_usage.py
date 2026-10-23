"""K2.5: a call with no usage_metadata, or with cache_creation above 0,
makes finalize refuse (typed). v1 does not price cache writes."""
import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, invoke, recorder
from nous_langchain.serialize import serialize


@pytest.mark.parametrize("item, code", [
    (ai("done", no_usage=True), 66),
    (ai("done", details={"cache_creation": 5}), 67)])
def test_finalize_refuses(pricing, item, code):
    from nous_langchain.record import RecorderRefused
    m = Fake(model="claude-haiku-4-5", script=[item])
    g = agent(m)
    rec = recorder(serialize(g, **decl_a()), pricing)
    out = invoke(g, rec)
    assert out["messages"][-1].content == "done"
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    assert e.value.code == code


def test_zero_cache_creation_and_a_cache_read_pass(pricing):
    item = ai("done", details={"cache_creation": 0, "cache_read": 40})
    m = Fake(model="claude-haiku-4-5", script=[item])
    g = agent(m)
    rec = recorder(serialize(g, **decl_a()), pricing)
    invoke(g, rec)
    env = rec.finalize()
    assert [(e.input_tokens, e.output_tokens) for e in env.events] == [
        (100, 10)]
