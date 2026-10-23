"""K2.2: a fallback to a second model is recorded as soul
"<node>@<canonical model>", outside the proof surface, and conformance
raises its precondition error. Names resolve through the pricing
table's own canonicalisation; an unresolvable name is refused."""
import pytest

from conftest import decl_a, decl_b
from g2_support import (Fake, agent, ai, chain, conform, invoke, kinds,
                        recorder)
from nous_langchain.serialize import serialize


def test_fallback_is_recorded_outside_the_surface(pricing):
    from conformance import ConformancePreconditionError
    from langchain.agents.middleware import ModelFallbackMiddleware
    primary = Fake(model="claude-haiku-4-5", script=[RuntimeError("down")])
    fallback = Fake(model="gpt-5-mini", script=[ai()])
    g = agent(primary, middleware=[ModelFallbackMiddleware(fallback)])
    decl = serialize(g, **decl_a())
    rec = recorder(decl, pricing)
    out = invoke(g, rec)
    assert out["messages"][-1].content == "ok"
    env = rec.finalize()
    assert [(e.soul, e.input_tokens) for e in kinds(env, "llm_call")] == [
        ("model", 0), ("model@gpt-5-mini", 100)]
    with pytest.raises(ConformancePreconditionError,
                       match="model@gpt-5-mini"):
        conform(decl, pricing, env)


def test_the_served_model_is_not_read(pricing):
    from langchain_core.messages import AIMessage

    def served_elsewhere():
        return AIMessage(content="ok", usage_metadata={
            "input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
            response_metadata={"model_name": "gpt-5-mini"})
    g = agent(Fake(model="claude-haiku-4-5", script=[served_elsewhere]))
    decl = serialize(g, **decl_a())
    rec = recorder(decl, pricing)
    invoke(g, rec)
    env = rec.finalize()
    assert [e.soul for e in kinds(env, "llm_call")] == ["model"]
    assert conform(decl, pricing, env).ok is True


def test_the_readme_states_it():
    from pathlib import Path
    readme = Path(__file__).resolve().parent.parent / "README.md"
    text = " ".join(readme.read_text().split())
    assert ("does not read the model the provider reports serving"
            in text)


def _b_models(researcher="deepseek-flash"):
    return {"Router": Fake(model="gpt-5-mini", script=[ai()]),
            "Researcher": Fake(model=researcher, script=[ai()]),
            "Writer": Fake(model="claude-haiku-4-5", script=[ai()])}


def test_an_alias_of_the_declared_model_keeps_the_soul(pricing):
    g = chain(_b_models("deepseek-v4-flash"))
    decl = serialize(g, **decl_b())
    rec = recorder(decl, pricing)
    g.invoke({"n": 0}, {"callbacks": [rec]})
    env = rec.finalize()
    assert [e.soul for e in env.events] == ["Router", "Researcher",
                                            "Writer"]
    assert conform(decl, pricing, env).ok is True


def test_a_declared_alias_resolves(pricing):
    souls = {"model": {"mind": "claude-opus-4", "tier": "Tier1",
                       "input": 4000, "output": 800}}
    m = Fake(model="claude-opus-4-7", script=[ai()])
    g = agent(m)
    decl = serialize(g, **decl_a(souls=souls))
    rec = recorder(decl, pricing)
    invoke(g, rec)
    env = rec.finalize()
    assert [e.soul for e in env.events] == ["model"]
    assert conform(decl, pricing, env).ok is True


@pytest.mark.parametrize("make", [
    lambda: Fake(model="gpt-unknown-9", script=[ai("done")]),
    lambda: _nameless()])
def test_an_unresolvable_or_absent_name_is_refused(pricing, make):
    from nous_langchain.record import RecorderRefused
    m = make()
    g = agent(m)
    rec = recorder(serialize(g, **decl_a()), pricing)
    out = invoke(g, rec)
    assert out["messages"][-1].content == "done"
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    assert e.value.code == 65


def _nameless():
    from langchain_core.language_models.fake_chat_models import (
        GenericFakeChatModel,
    )
    from langchain_core.messages import AIMessage

    class _F(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self
    msg = AIMessage(content="done", usage_metadata={
        "input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
    return _F(messages=iter([msg]))
