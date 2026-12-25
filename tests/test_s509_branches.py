"""The refusals no other test reached, one by one: the recorder's marks
over malformed callbacks, the serializer's over a changed framework, the
emitter's over malformed documents."""
import json
import os
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from conftest import decl_a, decl_b, make_agent, make_chain
from g2_support import agent, ai, Fake, recorder
from nous_langchain import emit as E
from nous_langchain import serialize as S
from nous_langchain.record import RecorderRefused

MIND = "claude-haiku-4-5"
META = {"langgraph_node": "model", "ls_model_name": MIND}


@pytest.fixture
def rec(pricing):
    g = agent(Fake(model=MIND, script=[ai()]))
    return recorder(S.serialize(
        g, world="W", cost_cap="5.00", currency="USD", max_ticks=8,
        souls={"model": {"mind": MIND, "tier": "Tier1", "input": 1000,
                         "output": 200}}), pricing)


def _start(rec, meta=META, **kw):
    rid = uuid.uuid4()
    rec.on_chat_model_start({}, [[]], run_id=rid, metadata=meta, **kw)
    return rid


def _end(rec, rid, *messages):
    rec.on_llm_end(LLMResult(generations=[
        [ChatGeneration(message=m) for m in messages]]), run_id=rid)


def _code(rec, word):
    assert rec.marks and word in rec.marks[0][1], rec.marks
    with pytest.raises(RecorderRefused) as e:
        rec.finalize()
    assert (e.value.code, e.value.reason) == rec.marks[0]
    return e.value.code


def _msg(**usage):
    m = AIMessage(content="ok")
    m.usage_metadata = dict({"input_tokens": 1, "output_tokens": 1}, **usage)
    return m


def test_w01_two_names_in_one_request(rec):
    _start(rec, invocation_params={"model": "gpt-4o-mini"})
    assert _code(rec, "names 2 different models") == 65


def test_w02_one_run_id_started_twice(rec):
    rid = _start(rec)
    rec.on_chat_model_start({}, [[]], run_id=rid, metadata=META)
    assert _code(rec, "started twice") == 68


@pytest.mark.parametrize("node", ["", 7, None])
def test_w03_a_node_that_is_no_name(rec, node):
    _start(rec, dict(META, langgraph_node=node))
    assert _code(rec, "langgraph_node") == 65


@pytest.mark.parametrize("n", [0, 2])
def test_w04_other_than_one_generation(rec, n):
    _end(rec, _start(rec), *[_msg() for _ in range(n)])
    assert _code(rec, "other than one") == 66


def test_w05_one_tool_call_id_asked_for_twice(rec):
    call = {"name": "search_docs", "args": {}, "id": "c1"}
    m = _msg()
    m.tool_calls = [call, dict(call)]
    _end(rec, _start(rec), m)
    assert _code(rec, "asked for twice") == 69


def test_w06_a_tool_call_without_an_id_is_asked_for_by_no_one(rec):
    m = _msg()
    m.tool_calls = [{"name": "search_docs", "args": {}, "id": None}]
    _end(rec, _start(rec), m)
    assert rec.marks == ()
    rec.on_tool_start({"name": "search_docs"}, "q", run_id=uuid.uuid4(),
                      tool_call_id=None)
    assert _code(rec, "no recorded model output asked for") == 69


@pytest.mark.parametrize("usage", [
    {"input_tokens": -1}, {"output_tokens": -1}, {"input_tokens": 1.0},
    {"output_tokens": None}, {"input_tokens": True}])
def test_w07_counts_that_are_no_counts(rec, usage):
    _end(rec, _start(rec), _msg(**usage))
    assert _code(rec, "non-negative ints") == 66


@pytest.mark.parametrize("field", ["input_token_details",
                                   "output_token_details"])
def test_w08_details_that_are_no_dict(rec, field):
    _end(rec, _start(rec), _msg(**{field: [1]}))
    assert _code(rec, "malformed %s" % field) == 66


def test_w09_an_error_of_an_unsupported_call_records_nothing(rec):
    rid = _start(rec, dict(META, langgraph_node=""))
    rec.on_llm_error(ValueError("x"), run_id=rid)
    assert rec.event_count == 0 and len(rec.marks) == 1


@pytest.mark.parametrize("serialized", [None, {}, {"name": ""},
                                        {"name": 7}])
def test_w10_a_tool_without_a_name(rec, serialized):
    rec.on_tool_start(serialized, "q", run_id=uuid.uuid4())
    assert _code(rec, "without a name") == 69


def _refuses(graph, decl, code, word):
    with pytest.raises(S.SerializeRefused) as e:
        S.serialize(graph, **decl)
    assert e.value.code == code and word in e.value.reason, e.value.reason


@pytest.mark.parametrize("builder,word", [
    (SimpleNamespace(), "nodes is absent"),
    (SimpleNamespace(nodes=[]), "nodes is not a dict"),
    (SimpleNamespace(nodes={"Router": object()}), "has no runnable")])
def test_w11_a_builder_of_another_shape(builder, word):
    g = make_chain()
    g.builder = builder
    _refuses(g, decl_b(), 30, word)


def test_w12_no_get_subgraphs(monkeypatch):
    g = make_chain()

    def gone(self):
        raise AttributeError("get_subgraphs")
    monkeypatch.setattr(type(g), "get_subgraphs", gone)
    _refuses(g, decl_b(), 30, "get_subgraphs is absent")


def test_w13_a_subgraph_only_the_nodes_show(monkeypatch):
    from langgraph.graph import START, StateGraph
    from conftest import _St
    b = StateGraph(_St)
    b.add_node("Router", make_chain())
    b.add_edge(START, "Router")
    g = b.compile()
    monkeypatch.setattr(type(g), "get_subgraphs", lambda self: iter(()))
    _refuses(g, decl_b(), 32, "'Router' is a subgraph")


@pytest.mark.parametrize("tools,word", [
    ([], "is not a dict"), ({7: None}, "not a string")])
def test_w14_a_tool_node_of_another_shape(tools, word):
    g = make_agent()
    node = g.builder.nodes["tools"].runnable
    node._tools_by_name = tools
    assert node.tools_by_name is tools
    _refuses(g, decl_a(), 35, word)


@pytest.mark.parametrize("souls", [{}, [], None])
def test_w15_no_souls(souls):
    _refuses(make_chain(), decl_b(souls=souls), 33, "non-empty dict")


@pytest.mark.parametrize("fields", [None, {"name": "Router"}])
def test_w16_fields_that_are_no_fields(fields):
    _refuses(make_chain(), decl_b(souls={"Router": fields}), 33,
             "a dict without name")


def test_w17_a_declaration_that_is_no_json():
    souls = {"Router": dict(decl_b()["souls"]["Router"], input={1})}
    _refuses(make_chain(), decl_b(souls=souls), 36, "not JSON")


def _doc():
    return json.loads(S.serialize(make_chain(), **decl_b()))


def _emit_refuses(raw, code, word):
    with pytest.raises(E.EmitRefused) as e:
        E.check(raw)
    assert e.value.code == code and word in e.value.reason, e.value.reason


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity"])
def test_w18_a_number_json_does_not_have(text):
    doc = json.dumps(dict(_doc(), events=[])).replace(
        '"events": []', '"events": [%s]' % text)
    _emit_refuses(doc.encode(), 12, "non-finite number")


def test_w19_other_than_an_object():
    _emit_refuses(b"[]", 16, "declaration is not an object")


def test_w20_other_than_bytes():
    _emit_refuses("{}", 10, "must be bytes")


@pytest.mark.parametrize("mind", ["", "-x", "4o", "a" * 300])
def test_w21_a_mind_that_is_no_model_name(mind):
    doc = _doc()
    doc["souls"][0]["mind"] = mind
    _emit_refuses(json.dumps(doc).encode(), 19, "not a model name")


@pytest.mark.parametrize("events", [
    {}, ["e%d" % i for i in range(E.MAX_EVENTS + 1)]])
def test_w22_events_that_are_no_list_or_too_many(events):
    _emit_refuses(json.dumps(dict(_doc(), events=events)).encode(), 24,
                  "at most %d" % E.MAX_EVENTS)


def test_w23_the_first_error_stands_when_the_staged_file_is_gone(
        tmp_path, monkeypatch):
    def gone(path, mode):
        os.unlink(path)
        raise PermissionError("first")
    monkeypatch.setattr(E.os, "chmod", gone)
    with pytest.raises(PermissionError, match="first"):
        E.write_text("x", tmp_path / "a.nous")
    assert list(tmp_path.iterdir()) == []


def test_w24_a_failed_stage_leaves_nothing(tmp_path, monkeypatch):
    def fail(path, mode):
        raise PermissionError("no")
    monkeypatch.setattr(S.os, "chmod", fail)
    with pytest.raises(PermissionError):
        S.write(make_chain(), tmp_path / "a.json", tmp_path / "a.nous",
                **decl_b())
    assert list(tmp_path.iterdir()) == []


def test_w25_usage():
    p = subprocess.run([sys.executable, "-m", "nous_langchain.emit", "one"],
                       capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH="src"))
    assert p.returncode == 64 and p.stderr.startswith("usage:")
