"""S509 gate: the recorder's refusals for the audit's F1, F3, F4, F8 and F9,
and the record extra's floor (F2). Each test names the probe it comes
from. No network: the provider adapters talk to a mock on 127.0.0.1.
Pricing and date are conftest's (NLC_CORE_REPO, TODAY).
"""
import json
import os
import threading
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

os.environ.pop("OPENAI_BASE_URL", None)
for _k in ("NO_PROXY", "no_proxy"):
    if "127.0.0.1" not in os.environ.get(_k, "").split(","):
        os.environ[_k] = ",".join(
            x for x in (os.environ.get(_k), "127.0.0.1") if x)

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from conftest import TODAY
from nous_langchain import emit, serialize
from nous_langchain.record import NousRecorder, RecorderRefused

ROOT = Path(__file__).resolve().parent.parent
SOUL = {"mind": "claude-haiku-4-5", "tier": "Tier1", "input": 100000,
        "output": 8000}


class Fake(BaseChatModel):
    model_name: str = "claude-haiku-4-5"
    script: list = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-s509"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        turn = self.script[self.calls] if self.calls < len(self.script) \
            else {}
        self.calls += 1
        tcs = [{"name": n, "args": {"q": "x"}, "id": "call_%s" %
                uuid.uuid4().hex[:12], "type": "tool_call"}
               for n in turn.get("tools", [])]
        tin, tout = turn.get("usage", (100, 20))
        um = {"input_tokens": tin, "output_tokens": tout,
              "total_tokens": tin + tout}
        if "details" in turn:
            um["input_token_details"] = turn["details"]
        if "out_details" in turn:
            um["output_token_details"] = turn["out_details"]
        msg = AIMessage(content="ok", tool_calls=tcs, usage_metadata=um)
        return ChatResult(generations=[ChatGeneration(message=msg)])


def tool(name, fn=None):
    def f(q: str) -> str:
        return "r"
    return StructuredTool.from_function(fn or f, name=name, description="t")


def record(price, graph, souls):
    """Run the graph under a recorder; the envelope or the refusal."""
    from parser import parse_nous
    from smt_emit import emit_smt
    decl = serialize.serialize(graph, world="AgentLoop", cost_cap="0.50",
                               currency="USD", max_ticks=8, souls=souls)
    text = emit.emit_bytes(decl)
    spec = emit_smt(parse_nous(text), price, source_text=text, today=TODAY)
    rec = NousRecorder(decl, price, nous_version="s509",
                       source_sha256=spec.source_sha256,
                       smt_spec_sha256=spec.sha256(),
                       pricing_sha256=price.sha256())
    try:
        graph.invoke({"messages": [HumanMessage("go")]},
                     config={"callbacks": [rec]})
    except Exception:
        pass
    try:
        env = rec.finalize()
    except RecorderRefused as e:
        return None, e
    return [(e.kind, e.soul, e.tick, e.input_tokens, e.output_tokens,
             e.action) for e in env.events], None


def one_node(model):
    g = StateGraph(MessagesState)
    g.add_node("model", lambda s: {"messages": [model.invoke(s["messages"])]})
    g.add_edge(START, "model")
    g.add_edge("model", END)
    return g.compile()


def refused(res, code, *words):
    ev, err = res
    assert ev is None, "recorded, not refused: %r" % (ev,)
    assert err.code == code, str(err)
    for w in words:
        assert w in err.reason, (w, err.reason)


class Mock:
    def __init__(self):
        self.plan = []
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                step = srv.plan.pop(0) if srv.plan else {}
                if self.path.endswith("/messages"):
                    doc = {"id": "m1", "type": "message", "role": "assistant",
                           "model": body.get("model"),
                           "content": [{"type": "text", "text": "ok"}],
                           "stop_reason": "end_turn", "stop_sequence": None,
                           "usage": step["usage"]}
                else:
                    doc = {"id": "c1", "object": "chat.completion",
                           "created": 1, "model": body.get("model"),
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant",
                                                    "content": "ok"}}],
                           "usage": step["usage"]}
                    doc.update(step.get("extra", {}))
                data = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]


@pytest.fixture(scope="module")
def mock():
    m = Mock()
    yield m
    m.httpd.shutdown()


# ---- F1 (P02, P09): a tool call outside the declared events

def graph_b(events_tool=None):
    m = Fake(script=[{"tools": ["delete_all"]}, {}])
    tools = {t.name: t for t in (tool("search_docs"), tool("delete_all"))}

    def act(s):
        return {"messages": [tools[tc["name"]].invoke(tc)
                             for tc in s["messages"][-1].tool_calls]}
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [m.invoke(s["messages"])]})
    g.add_node("act", act)
    if events_tool:
        g.add_node("tools", ToolNode([tool(events_tool)]))
        g.add_edge("tools", "agent")
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "act" if s["messages"][-1]
                            .tool_calls else END, ["act", END])
    g.add_edge("act", "agent")
    return g.compile()


def test_t01_f1_empty_events_custom_executor_refuses(pricing):
    refused(record(pricing, graph_b(), {"agent": dict(SOUL)}), 69,
            "delete_all")


def test_t02_f1_undeclared_tool_with_events_refuses(pricing):
    refused(record(pricing, graph_b("search_docs"), {"agent": dict(SOUL)}),
            69, "delete_all")


def test_t03_f1_declared_tool_records(pricing):
    from langchain.agents import create_agent
    m = Fake(script=[{"tools": ["search_docs"]}, {}])
    g = create_agent(m, tools=[tool("search_docs"), tool("get_weather")])
    ev, err = record(pricing, g, {"model": dict(SOUL)})
    assert err is None, str(err)
    assert [e[0] for e in ev] == ["llm_call", "tool_call", "llm_call"]
    assert ev[1][5] == "search_docs"


# ---- F2 (P09): the record extra's floor

def test_t04_f2_record_floor_is_7():
    p = ROOT / "pyproject.toml"
    rec = tomllib.load(open(p, "rb"))["project"]["optional-dependencies"][
        "record"]
    assert "nous-lang>=7.0.0" in rec, rec
    assert not any(r.startswith("nous-lang") and r != "nous-lang>=7.0.0"
                   for r in rec), rec


# ---- F3 (P04, P04b): usage detail keys the rate model does not price

def anthropic_usage(ttl):
    u = {"input_tokens": 50, "cache_read_input_tokens": 0,
         "output_tokens": 300, "cache_creation_input_tokens": 3000}
    if ttl == "5m":
        u["cache_creation"] = {"ephemeral_5m_input_tokens": 3000,
                               "ephemeral_1h_input_tokens": 0}
    if ttl == "1h":
        u["cache_creation"] = {"ephemeral_5m_input_tokens": 0,
                               "ephemeral_1h_input_tokens": 3000}
    return u


def run_anthropic(pricing, mock, ttl):
    from langchain_anthropic import ChatAnthropic
    m = ChatAnthropic(model="claude-haiku-4-5", base_url=mock.url,
                      api_key="x", max_retries=0)
    mock.plan = [{"usage": anthropic_usage(ttl)}]
    return record(pricing, one_node(m), {"model": dict(SOUL)})


def test_t05_f3_anthropic_ttl_5m_refuses(pricing, mock):
    refused(run_anthropic(pricing, mock, "5m"), 67,
            "ephemeral_5m_input_tokens")


def test_t06_f3_anthropic_ttl_1h_refuses(pricing, mock):
    refused(run_anthropic(pricing, mock, "1h"), 67,
            "ephemeral_1h_input_tokens")


def test_t07_f3_anthropic_no_ttl_refuses(pricing, mock):
    refused(run_anthropic(pricing, mock, None), 67)


def test_t08_f3_bedrock_cachedetails_refuses(pricing):
    from langchain_aws.chat_models.bedrock_converse import \
        _extract_usage_metadata
    um = _extract_usage_metadata({"usage": {
        "inputTokens": 50, "outputTokens": 300, "cacheReadInputTokens": 0,
        "cacheWriteInputTokens": 3000,
        "cacheDetails": [{"ttl": "1h", "inputTokens": 3000}]}})
    m = Fake(script=[{"usage": (um["input_tokens"], um["output_tokens"]),
                      "details": dict(um["input_token_details"])}])
    refused(record(pricing, one_node(m), {"model": dict(SOUL)}), 67,
            "ephemeral_1h_input_tokens")


def test_t09_f3_cache_read_records(pricing):
    m = Fake(script=[{"usage": (1000, 200),
                      "details": {"cache_read": 500, "cache_creation": 0}}])
    ev, err = record(pricing, one_node(m), {"model": dict(SOUL)})
    assert err is None, str(err)
    assert ev == [("llm_call", "model", 0, 1000, 200, None)]


def test_t10_f3_output_audio_refuses(pricing):
    m = Fake(script=[{"usage": (1000, 200), "out_details": {"audio": 10}}])
    refused(record(pricing, one_node(m), {"model": dict(SOUL)}), 67, "audio")


def test_t11_f3_output_reasoning_records(pricing):
    m = Fake(script=[{"usage": (1000, 200),
                      "out_details": {"reasoning": 50}}])
    ev, err = record(pricing, one_node(m), {"model": dict(SOUL)})
    assert err is None, str(err)
    assert ev == [("llm_call", "model", 0, 1000, 200, None)]


def test_t12_f3_negative_detail_refuses_66(pricing):
    m = Fake(script=[{"usage": (1000, 200), "details": {"cache_read": -1}}])
    refused(record(pricing, one_node(m), {"model": dict(SOUL)}), 66)


# ---- F4 (P03): a model call inside a graph invoked from a tool

def test_t13_f4_nested_agent_refuses_65(pricing):
    from langchain.agents import create_agent
    inner = create_agent(Fake(script=[{"usage": (3000, 700)}]), tools=[])

    def ask_expert(q: str) -> str:
        return inner.invoke({"messages": [HumanMessage(q)]})[
            "messages"][-1].content
    outer = create_agent(Fake(script=[{"tools": ["ask_expert"]}, {}]),
                         tools=[tool("ask_expert", ask_expert)])
    refused(record(pricing, outer, {"model": dict(SOUL)}), 65, "nested")


def test_t14_f4_flat_agent_records(pricing):
    from langchain.agents import create_agent
    g = create_agent(Fake(script=[{"tools": ["ask_expert"]}, {}]),
                     tools=[tool("ask_expert")])
    ev, err = record(pricing, g, {"model": dict(SOUL)})
    assert err is None, str(err)
    assert [e[0] for e in ev] == ["llm_call", "tool_call", "llm_call"]


# ---- F8 (P14): one tool_call executed more than once

def flaky():
    st = {"n": 0}

    def search_docs(q: str) -> str:
        st["n"] += 1
        if st["n"] == 1:
            raise ConnectionError("transient")
        return "r"
    return tool("search_docs", search_docs), st


def test_t15_f8_toolretry_middleware_records_each_execution(pricing):
    from langchain.agents import create_agent
    from langchain.agents.middleware import ToolRetryMiddleware
    t, st = flaky()
    g = create_agent(Fake(script=[{"tools": ["search_docs"]}, {}]),
                     tools=[t], middleware=[ToolRetryMiddleware(
                         max_retries=2, initial_delay=0.0,
                         retry_on=(ConnectionError,))])
    ev, err = record(pricing, g, {"model": dict(SOUL)})
    assert st["n"] == 2
    assert err is None, str(err)
    tc = [e for e in ev if e[0] == "tool_call"]
    assert tc == [("tool_call", "model", 0, 0, 0, "search_docs")] * 2


def test_t16_f8_retrypolicy_records_each_execution(pricing):
    from langgraph.types import RetryPolicy
    t, st = flaky()
    m = Fake(script=[{"tools": ["search_docs"]}, {}])
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [m.invoke(s["messages"])]})
    g.add_node("tools", ToolNode([t], handle_tool_errors=False),
               retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.0,
                                        retry_on=ConnectionError))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1]
                            .tool_calls else END, ["tools", END])
    g.add_edge("tools", "agent")
    ev, err = record(pricing, g.compile(), {"agent": dict(SOUL)})
    assert st["n"] == 2
    assert err is None, str(err)
    tc = [e for e in ev if e[0] == "tool_call"]
    assert tc == [("tool_call", "agent", 0, 0, 0, "search_docs")] * 2


def test_t17_f8_unasked_tool_call_refuses(pricing):
    m = Fake(script=[{}])
    t = tool("search_docs")

    def act(s):
        return {"messages": [t.invoke({"name": "search_docs",
                                       "args": {"q": "x"},
                                       "id": "call_unasked",
                                       "type": "tool_call"})]}
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [m.invoke(s["messages"])]})
    g.add_node("act", act)
    g.add_node("tools", ToolNode([tool("search_docs")]))
    g.add_edge(START, "agent")
    g.add_edge("agent", "act")
    g.add_edge("act", END)
    g.add_edge("tools", END)
    refused(record(pricing, g.compile(), {"agent": dict(SOUL)}), 69,
            "search_docs")


# ---- F9 (P04c): OpenAI service tiers and cache writes

def run_openai(pricing, mock, tier, write=0):
    from langchain_openai import ChatOpenAI
    m = ChatOpenAI(model="gpt-5-mini", base_url=mock.url + "/v1",
                   api_key="x", max_retries=0)
    ptd = {"cached_tokens": 0}
    if write:
        ptd["cache_write_tokens"] = write
    mock.plan = [{"usage": {"prompt_tokens": 3050, "completion_tokens": 300,
                            "total_tokens": 3350,
                            "prompt_tokens_details": ptd,
                            "completion_tokens_details": {
                                "reasoning_tokens": 0}},
                  "extra": {"service_tier": tier}}]
    return record(pricing, one_node(m),
                  {"model": dict(SOUL, mind="gpt-5-mini")})


def test_t18_f9_openai_priority_refuses(pricing, mock):
    refused(run_openai(pricing, mock, "priority"), 67, "priority")


def test_t19_f9_openai_flex_refuses(pricing, mock):
    refused(run_openai(pricing, mock, "flex"), 67, "flex")


def test_t20_f9_openai_default_records(pricing, mock):
    ev, err = run_openai(pricing, mock, "default")
    assert err is None, str(err)
    assert ev == [("llm_call", "model", 0, 3050, 300, None)]


def test_t21_f9_openai_default_cache_write_refuses(pricing, mock):
    refused(run_openai(pricing, mock, "default", write=3000), 67)
