"""The recorder's other refusals, each typed: a declaration the emitter
refuses (61), a declared mind the pricing cannot resolve (62), a subject
binding that is ill-formed or names another pricing table (63), a model
call still open or ended without a start (68), a tool call no recorded
model output asked for (69)."""
import uuid

import pytest

from conftest import decl_a
from g2_support import Fake, agent, ai, recorder, spec_of
from nous_langchain.serialize import serialize

H = "0" * 64


def _decl():
    return serialize(agent(Fake(model="claude-haiku-4-5", script=[ai()])),
                     **decl_a())


def _kw(spec, **over):
    kw = dict(nous_version="g2", source_sha256=spec.source_sha256,
              smt_spec_sha256=spec.sha256(),
              pricing_sha256=spec.pricing_sha256)
    kw.update(over)
    return kw


def _code(fn):
    from nous_langchain.record import RecorderRefused
    with pytest.raises(RecorderRefused) as e:
        fn()
    return e.value.code


def test_a_refused_declaration(pricing):
    from nous_langchain.record import NousRecorder
    spec = spec_of(_decl(), pricing)
    assert _code(lambda: NousRecorder(b"{}", pricing, **_kw(spec))) == 61


def test_an_escaped_digit_declaration(pricing):
    import json
    from nous_langchain.record import NousRecorder
    spec = spec_of(_decl(), pricing)
    d = json.loads(_decl())
    d["world"]["cost_cap"] = "\u0661.\u0665"
    bad = json.dumps(d).encode("ascii")
    assert _code(lambda: NousRecorder(bad, pricing, **_kw(spec))) == 61


def test_an_unresolvable_declared_mind(pricing):
    from nous_langchain.record import NousRecorder
    spec = spec_of(_decl(), pricing)
    souls = {"model": {"mind": "gpt-unknown-9", "tier": "Tier1",
                       "input": 10, "output": 10}}
    decl = serialize(agent(Fake(model="x", script=[ai()])),
                     **decl_a(souls=souls))
    assert _code(lambda: NousRecorder(decl, pricing, **_kw(spec))) == 62


@pytest.mark.parametrize("over", [{"pricing_sha256": H},
                                  {"source_sha256": "abc"}])
def test_a_bad_binding(pricing, over):
    from nous_langchain.record import NousRecorder
    spec = spec_of(_decl(), pricing)
    assert _code(lambda: NousRecorder(_decl(), pricing,
                                      **_kw(spec, **over))) == 63


def test_a_pricing_object_of_another_type(pricing):
    from nous_langchain.record import NousRecorder
    spec = spec_of(_decl(), pricing)
    assert _code(lambda: NousRecorder(_decl(), object(), **_kw(spec))) == 63


def test_an_open_call_at_finalize(pricing):
    rec = recorder(_decl(), pricing)
    rec.on_chat_model_start({}, [[]], run_id=uuid.uuid4(),
                            metadata={"langgraph_node": "model",
                                      "ls_model_name": "claude-haiku-4-5"})
    assert _code(rec.finalize) == 68


def test_an_end_without_a_start(pricing):
    from langchain_core.outputs import ChatGeneration, LLMResult
    rec = recorder(_decl(), pricing)
    res = LLMResult(generations=[[ChatGeneration(message=ai()())]])
    rec.on_llm_end(res, run_id=uuid.uuid4())
    assert _code(rec.finalize) == 68


def test_a_tool_call_nobody_asked_for(pricing):
    rec = recorder(_decl(), pricing)
    rec.on_tool_start({"name": "search_docs"}, "q", run_id=uuid.uuid4(),
                      tool_call_id="call_none")
    assert _code(rec.finalize) == 69


def test_a_completion_model_call(pricing):
    rec = recorder(_decl(), pricing)
    rec.on_llm_start({}, ["p"], run_id=uuid.uuid4(),
                     metadata={"langgraph_node": "model"})
    assert _code(rec.finalize) == 65
