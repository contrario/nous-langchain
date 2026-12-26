"""A model call that did not reach the recorder: refused (74) when it
carries the namespace of one of the run's nodes or when a node returned
its answer, counted when nothing ties it to a graph, and out of sight
when LangChain did not make it. Right runs are neither refused nor
changed. The cases are CG-GATE-1's."""
import asyncio
import gc
import queue
import re
import subprocess
import sys
import threading
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import FakeListLLM
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import ContextThreadPoolExecutor
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, MessagesState
from langgraph.types import Command, interrupt

from g2_support import Fake, agent, ai, conform, kinds, recorder
from nous_langchain import record
from nous_langchain.record import RecorderRefused
from nous_langchain.serialize import serialize
from test_seal_flow import _prices

SRC = Path(__file__).resolve().parent.parent / "src"
MIND = "gpt-4o-mini"
INP = {"messages": [("user", "hi")]}
USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


class Other(BaseCallbackHandler):
    pass


OWN = {"callbacks": [Other()]}


def _fake(*script):
    return Fake(model=MIND, script=list(script) or [ai()])


def _graph(saver=None, **nodes):
    b, prev = StateGraph(MessagesState), START
    for name, fn in nodes.items():
        b.add_node(name, fn)
        b.add_edge(prev, name)
        prev = name
    b.add_edge(prev, END)
    return b.compile(checkpointer=saver)


def _calls(model):
    return lambda s: {"messages": [model.invoke(s["messages"])]}


class Recorded:
    """A graph, its declaration and one recorder."""

    def __init__(self, graph, pricing):
        self.graph, self.pricing = graph, pricing
        self.decl = serialize(graph, world="W", cost_cap="5.00",
                              currency="USD", max_ticks=8, souls={
                                  "model": {"mind": MIND, "tier": "Tier1",
                                            "input": 1000, "output": 200}})
        self.rec = recorder(self.decl, pricing)

    def cfg(self, thread=None):
        c = {"callbacks": [self.rec]}
        if thread is not None:
            c["configurable"] = {"thread_id": thread}
        return c

    def run(self, inputs=INP, thread=None):
        return self.graph.invoke(inputs, self.cfg(thread))

    def arun(self):
        return asyncio.run(self.graph.ainvoke(INP, self.cfg()))

    def code(self):
        with pytest.raises(RecorderRefused) as e:
            self.rec.finalize()
        return e.value.code, e.value.reason

    def passes(self, calls):
        env = self.rec.finalize()
        assert len(kinds(env, "llm_call")) == calls
        assert conform(self.decl, self.pricing, env).ok
        return env


def _thread(fn, *args):
    out = []
    t = threading.Thread(target=lambda: out.append(fn(*args)))
    t.start()
    t.join()
    return out[0]


def _pool(cls, fn, *args):
    with cls(1) as ex:
        return ex.submit(fn, *args).result()


def _worker(model):
    ask, answer = queue.Queue(), queue.Queue()
    threading.Thread(target=lambda: answer.put(model.invoke(ask.get())),
                     daemon=True).start()

    def call(x):
        ask.put(x)
        return answer.get(timeout=10)
    return call


def _streamed(model, x):
    out = None
    for chunk in model.stream(x):
        out = chunk if out is None else out + chunk
    return out


def _chain(model):
    return ChatPromptTemplate.from_messages([("user", "{q}")]) | model


# Each makes one model call that a node returns the answer of.
SYNC = {
    "own callbacks": lambda m, x: m.invoke(x, OWN),
    "no callbacks": lambda m, x: m.invoke(x, {"callbacks": []}),
    "with_config": lambda m, x: m.with_config(**OWN).invoke(x),
    "a chain's own callbacks": lambda m, x: _chain(m).invoke({"q": "x"}, OWN),
    "thread pool": lambda m, x: _pool(ThreadPoolExecutor, m.invoke, x),
    "thread": lambda m, x: _thread(m.invoke, x),
    "worker": lambda m, x: _worker(m)(x),
    "streamed in a thread": lambda m, x: _thread(_streamed, m, x),
}


async def _own_async(m, x):
    return await m.ainvoke(x, OWN)


async def _in_executor(m, x):
    return await asyncio.get_running_loop().run_in_executor(
        None, m.invoke, x)

ASYNC = {"own callbacks": _own_async, "executor": _in_executor}


@pytest.mark.parametrize("how", SYNC)
def test_w01_a_missed_call_refuses_74(pricing, how):
    m = _fake()
    r = Recorded(_graph(model=lambda s: {
        "messages": [SYNC[how](m, s["messages"])]}), pricing)
    r.run()
    code, reason = r.code()
    assert m.calls == 1 and code == 74
    assert "1 model call(s)" in reason and "'model'" in reason


@pytest.mark.parametrize("how", ASYNC)
def test_w02_a_missed_async_call_refuses_74(pricing, how):
    m = _fake()

    async def node(s):
        return {"messages": [await ASYNC[how](m, s["messages"])]}
    r = Recorded(_graph(model=node), pricing)
    r.arun()
    assert m.calls == 1 and r.code()[0] == 74


@pytest.mark.parametrize("fails", [False, True])
def test_w03_a_node_s_own_call_needs_no_returned_answer(pricing, fails):
    m = _fake(RuntimeError("down")) if fails else _fake()

    def node(s):
        try:
            m.invoke(s["messages"], {"callbacks": []})
        except RuntimeError:
            pass
        return {}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    assert m.calls == 1 and r.code()[0] == 74


def test_w04_a_tool_s_call_is_seen_too(pricing):
    inner = _fake()
    r = Recorded(agent(_fake(ai(tools=("search_docs",)), ai()), tool_fns={
        "search_docs": lambda q: inner.invoke(q, OWN).content}), pricing)
    r.run()
    code, reason = r.code()
    assert inner.calls == 1 and code == 74 and "'tools'" in reason


@pytest.mark.parametrize("config, code", [(OWN, 74), (None, 65)])
def test_w05_a_completion_model_is_seen_too(pricing, config, code):
    llm = FakeListLLM(responses=["ok"])
    r = Recorded(_graph(model=lambda s: {
        "messages": [("ai", llm.invoke("x", config))]}), pricing)
    r.run()
    assert r.code()[0] == code


class Box:
    def __init__(self, message):
        self.message = message


@pytest.mark.parametrize("how", ["command", "commands"])
def test_w06_an_answer_inside_a_command(pricing, how):
    m = _fake()

    def node(s):
        c = Command(update={"messages": [_thread(m.invoke, s["messages"])]})
        return c if how == "command" else [c]
    r = Recorded(_graph(model=node), pricing)
    r.run()
    assert r.code()[0] == 74


def test_w07_the_ids_found_in_a_node_s_output():
    from dataclasses import dataclass

    from pydantic import BaseModel

    class P(BaseModel):
        x: object

    @dataclass
    class D:
        x: object
    loop = [AIMessage("a", id="1")]
    loop.append(loop)
    out = {"a": loop, "b": (P(x=AIMessage("b", id="2")),
                            D(x={"c": AIMessage("c", id="3")})),
           "d": Box(AIMessage("d", id="4")), "e": HumanMessage("e"),
           "f": D, "g": "text"}
    out["e"].id = None
    assert record._message_ids(out) == {"1", "2", "3"}


def test_w08_a_missed_call_is_named_before_what_it_caused(pricing):
    m = _fake(ai(tools=("search_docs",)), ai())
    from langgraph.prebuilt import ToolNode

    from g2_support import tool
    r = Recorded(_graph(model=lambda s: {
        "messages": [_thread(m.invoke, s["messages"])]},
        tools=ToolNode([tool("search_docs")])), pricing)
    r.run()
    assert [c for c, _ in r.rec.marks] == [69]
    assert r.code()[0] == 74


@pytest.mark.parametrize("how", ["dropped", "text"])
def test_w09_a_call_nothing_ties_to_the_run_is_counted(pricing, how):
    m = _fake()

    def node(s):
        text = _thread(m.invoke, s["messages"]).content
        return {"messages": [("user", text)]} if how == "text" else {}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    assert m.calls == 1 and r.rec.unmatched_calls == 1
    r.passes(0)
    assert r.rec.unmatched_calls == 1


def test_w10_a_provider_s_sdk_is_out_of_sight(pricing):
    r = Recorded(_graph(model=lambda s: {"messages": [AIMessage(
        "from an SDK", id="msg_1", usage_metadata=USAGE)]}), pricing)
    r.run()
    assert r.rec.unmatched_calls == 0
    r.passes(0)


@pytest.mark.parametrize("how", ["call", "pool", "chain"])
def test_w11_the_node_s_config_brings_the_call_back(pricing, how):
    m = _fake()

    def node(s, config: RunnableConfig):
        if how == "call":
            out = m.invoke(s["messages"], config)
        elif how == "pool":
            out = _pool(ThreadPoolExecutor, m.invoke, s["messages"], config)
        else:
            out = _chain(m).invoke({"q": "x"}, config)
        return {"messages": [out]}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    r.passes(1)


# Right runs. Each returns its recorded runs, the model calls each made
# and the unmatched calls each is to count.
def _turns(pricing):
    g = _graph(InMemorySaver(), model=_calls(_fake()))
    a, b = Recorded(g, pricing), Recorded(g, pricing)
    a.run(thread="t")
    b.run(thread="t")
    return [(a, 1, 0), (b, 1, 0)]


def _trimmed(pricing):
    r = Recorded(_graph(model=_calls(_fake()), trim=lambda s: {"messages": [
        RemoveMessage(id=REMOVE_ALL_MESSAGES), s["messages"][0]]}), pricing)
    r.run()
    return [(r, 1, 0)]


def _old_in_input(pricing):
    r = Recorded(_graph(model=_calls(_fake())), pricing)
    r.run({"messages": [("user", "a"), AIMessage(
        "old", id="lc_run--%s" % uuid.uuid4(), usage_metadata=USAGE),
        ("user", "b")]})
    return [(r, 1, 0)]


def _resumed(pricing):
    r = Recorded(_graph(InMemorySaver(), model=_calls(_fake()),
                        ask=lambda s: {"messages": [
                            ("user", str(interrupt("ok?")))]}), pricing)
    r.run(thread="t")
    r.run(Command(resume="yes"), thread="t")
    return [(r, 1, 0)]


def _side_by_side(pricing):
    gate, runs = threading.Barrier(2), []
    for _ in range(2):
        m = _fake()

        def node(s, m=m):
            gate.wait(10)
            return {"messages": [m.invoke(s["messages"])]}
        runs.append(Recorded(_graph(model=node), pricing))
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda r: r.run(), runs))
    return [(r, 1, 0) for r in runs]


def _other_work(pricing):
    other, m = _fake(), _fake()

    def node(s):
        _thread(other.invoke, "something else")
        return {"messages": [m.invoke(s["messages"])]}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    return [(r, 1, 1)]


HELD = {}


def _other_graph(pricing):
    HELD["graph"], m = _graph(model=_calls(_fake())), _fake()

    def node(s):
        _thread(lambda: HELD["graph"].invoke(INP))
        return {"messages": [m.invoke(s["messages"])]}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    return [(r, 1, 0)]


def _interleaved(pricing):
    runs = [Recorded(_graph(first=lambda s: {}, model=_calls(_fake()),
                            last=lambda s: {}), pricing) for _ in range(2)]
    a, b = (r.graph.stream(INP, r.cfg()) for r in runs)
    next(a)
    next(b)
    list(a)
    list(b)
    return [(r, 1, 0) for r in runs]


def _loaded(pricing, when):
    box, made = [], _fake()
    if when == "before the run":
        box.append(made.invoke("earlier"))

    def first(s):
        if when == "before the node":
            box.append(_thread(made.invoke, "background"))
        return {}
    r = Recorded(_graph(first=first, load=lambda s: {"messages": [box[0]]},
                        model=_calls(_fake())), pricing)
    r.run()
    return [(r, 1, 0 if when == "before the run" else 1)]


def _renamed(pricing):
    r = Recorded(_graph(model=_calls(_fake()), rename=lambda s: {
        "messages": [RemoveMessage(id=s["messages"][-1].id),
                     s["messages"][-1].model_copy(update={"id": "new"})]}),
        pricing)
    r.run()
    return [(r, 1, 0)]


def _left_early(pricing):
    r = Recorded(_graph(model=_calls(_fake()), last=lambda s: {}), pricing)
    it = r.graph.stream(INP, r.cfg())
    next(it)
    it.close()
    _fake().invoke("unrelated")
    return [(r, 1, 0)]


def _cached(pricing):
    from langchain_core.caches import InMemoryCache
    m = Fake(model=MIND, script=[ai()], cache=InMemoryCache())
    g = _graph(model=_calls(m))
    g.invoke(INP)
    r = Recorded(g, pricing)
    r.run()
    assert m.calls == 1
    return [(r, 1, 0)]


def _one_answer_for_two(pricing):
    """Other work and the node ask the same and get one cached message,
    so its id is that of a call the recorder did not get as well."""
    from langchain_core.caches import InMemoryCache
    m = Fake(model=MIND, script=[lambda: AIMessage(
        "ok", id="msg_1", usage_metadata=USAGE)], cache=InMemoryCache())

    def node(s):
        _thread(m.invoke, "same")
        return {"messages": [m.invoke("same")]}
    r = Recorded(_graph(model=node), pricing)
    r.run()
    assert m.calls == 1
    return [(r, 1, 1)]


def _context_kept(pricing):
    m = _fake()
    r = Recorded(_graph(model=lambda s: {"messages": [_pool(
        ContextThreadPoolExecutor, m.invoke, s["messages"])]}), pricing)
    r.run()
    return [(r, 1, 0)]


def _an_agent(pricing):
    r = Recorded(agent(_fake(ai(tools=("search_docs",)), ai())), pricing)
    r.run()
    return [(r, 2, 0)]


def _a_fallback(pricing):
    from langchain.agents.middleware import ModelFallbackMiddleware
    r = Recorded(agent(_fake(RuntimeError("down")),
                       middleware=[ModelFallbackMiddleware(_fake())]),
                 pricing)
    r.run()
    return [(r, 2, 0)]


RIGHT = {f.__name__.strip("_"): f for f in (
    _turns, _trimmed, _old_in_input, _resumed, _side_by_side, _other_work,
    _other_graph, _interleaved, _renamed, _left_early, _cached,
    _one_answer_for_two, _context_kept, _an_agent, _a_fallback)}
for _when in ("before the run", "before the node"):
    RIGHT["loaded, made " + _when] = (
        lambda pricing, w=_when: _loaded(pricing, w))


def _events(env):
    return [e.model_dump() for e in env.events]


@pytest.mark.parametrize("name", RIGHT)
def test_w12_a_right_run_passes_and_is_unchanged(pricing, monkeypatch,
                                                 name):
    got = []
    for r, calls, loose in RIGHT[name](pricing):
        assert r.rec.unmatched_calls == loose
        got.append(_events(r.passes(calls)))
    monkeypatch.setattr(record._WITNESS, "watch", lambda rec: None)
    plain = [_events(r.passes(n)) for r, n, _ in RIGHT[name](pricing)]
    assert got == plain


def test_w13_a_nested_recorded_graph_and_the_outer_node(pricing):
    """The inner graph's model call carries a nested namespace, which is
    refused with 65 as before; the outer node's own call, made while the
    inner run is open, is not the inner run's."""
    r, own = Recorded(_graph(first=lambda s: {}, model=_calls(_fake())),
                      pricing), _fake()
    HELD["inner"] = r

    def outer(s):
        it = HELD["inner"].graph.stream(INP, HELD["inner"].cfg())
        next(it)
        own.invoke("the outer node's own", OWN)
        list(it)
        return {}
    _graph(outer=outer).invoke(INP)
    assert own.calls == 1 and r.rec.unmatched_calls == 0
    assert r.code()[0] == 65


@pytest.mark.parametrize("inner", ["_on_call", "_on_answer", "_on_run_end"])
def test_w14_a_fault_in_the_watch_never_alters_the_run(
        pricing, monkeypatch, inner):
    m = _fake()
    r = Recorded(_graph(model=_calls(m)), pricing)

    def boom(*a):
        raise ZeroDivisionError("injected")
    monkeypatch.setattr(r.rec, inner, boom)
    out = r.run()
    assert m.calls == 1 and out["messages"][-1].content == "ok"
    assert r.code()[0] == 64


def test_w15_the_witness_enters_at_the_first_recorded_run():
    code = """
import sys
sys.path[:0] = %r
from langchain_core.tracers.context import _configure_hooks as hooks
import g2_support as g2
from nous_langchain.serialize import serialize
seen = [len(hooks)]
m = g2.Fake(model="gpt-4o-mini", script=[g2.ai()])
g = g2.agent(m)
d = serialize(g, world="W", cost_cap="5.00", currency="USD", max_ticks=8,
              souls={"model": {"mind": "gpt-4o-mini", "tier": "Tier1",
                               "input": 1000, "output": 200}})
import tomllib
from pathlib import Path
from pricing import PricingTable
p = PricingTable.model_validate(tomllib.loads(Path(sys.argv[1]).read_text()))
for _ in range(2):
    r = g2.recorder(d, p)
    seen.append(len(hooks))
    g2.invoke(g, r)
    seen.append(len(hooks))
print([n - seen[0] for n in seen])
""" % [str(Path(__file__).parent), str(SRC)]
    r = subprocess.run([sys.executable, "-c", code,
                        _prices()], capture_output=True, text=True)
    assert r.stdout.strip() == "[0, 0, 1, 1, 1]", r.stderr


@pytest.mark.parametrize("left", [False, True])
def test_w16_nothing_keeps_a_recorder_after_its_run(pricing, left):
    r = Recorded(_graph(model=_calls(_fake()), last=lambda s: {}), pricing)
    if left:
        it = r.graph.stream(INP, r.cfg())
        next(it)
        assert record._WITNESS.watching(r.rec)
    else:
        r.run()
        it = None
        assert not record._WITNESS.watching(r.rec)
    ref = weakref.ref(r.rec)
    del r, it
    gc.collect()
    assert ref() is None
    _fake().invoke("after")


def test_w17_a_recorder_lost_during_its_run(pricing, caplog):
    r = Recorded(_graph(model=_calls(_fake())), pricing)
    record._WITNESS.watch(r.rec)
    ref = weakref.ref(r.rec)
    del r
    gc.collect()
    assert ref() is None
    assert _fake().invoke("nobody listens").content == "ok"
    assert caplog.records == []


def test_w18_finalize_ends_the_watch(pricing):
    r = Recorded(_graph(model=_calls(_fake()), last=lambda s: {}), pricing)
    it = r.graph.stream(INP, r.cfg())
    next(it)
    r.passes(1)
    assert not record._WITNESS.watching(r.rec)
    it.close()


def test_w19_the_watch_holds_ids_only(pricing):
    m = _fake(ai("SECRET-ANSWER"))
    r = Recorded(_graph(model=lambda s: {
        "messages": [_thread(m.invoke, s["messages"])]}), pricing)
    r.run({"messages": [("user", "SECRET-PROMPT")]})
    assert "SECRET" not in repr(vars(r.rec))
    assert r.code()[0] == 74 and "SECRET" not in r.code()[1]


@pytest.mark.parametrize("space", [None, ["x"], 7])
def test_w20_a_namespace_that_is_no_text_is_none(pricing, space):
    """Told by hand: a node and a model call whose metadata hold no
    usable namespace are tied by nothing."""
    r = Recorded(_graph(model=_calls(_fake())), pricing)
    top, node, call = (uuid.uuid4() for _ in range(3))
    meta = {"langgraph_node": "model", record.NAMESPACE: space}
    r.rec.on_chain_start({}, INP, run_id=top, name="LangGraph")
    r.rec.on_chain_start({}, INP, run_id=node, parent_run_id=top,
                         metadata=meta, name="model")
    record._WITNESS.on_chat_model_start({}, [[]], run_id=call, metadata=meta)
    r.rec.on_chain_end({}, run_id=node)
    r.rec.on_chain_end({}, run_id=top)
    assert r.rec.unmatched_calls == 1
    r.passes(0)


def test_w21_the_readme_states_the_limit():
    root = SRC.parent
    readme = " ".join((root / "README.md").read_text().split())
    assert "(74)" in readme and "`recorder.unmatched_calls`" in readme
    assert "no independent record" in readme
    assert re.search(r"^  74 ", record.__doc__, re.M)


def test_w22_two_open_runs_each_miss_a_call(pricing):
    def node(s):
        return {"messages": [_thread(_fake().invoke, s["messages"])]}
    runs = [Recorded(_graph(first=lambda s: {}, model=node), pricing)
            for _ in range(2)]
    its = [r.graph.stream(INP, r.cfg()) for r in runs]
    for it in its:
        next(it)
    for it in reversed(its):
        list(it)
    assert [r.code()[0] for r in runs] == [74, 74]
