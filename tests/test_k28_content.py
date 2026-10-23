"""K2.8: sentinel strings planted in prompts, completions, tool
arguments and tool outputs occur 0 times in the envelope bytes."""
from conftest import decl_a
from g2_support import Fake, agent, ai, invoke, recorder
from nous_langchain.serialize import serialize

SENT = {"prompt": "SENTPROMPT7731", "completion": "SENTCOMPLETION7731",
        "args": "SENTARGS7731", "output": "SENTOUTPUT7731"}


def test_no_content_in_the_envelope(pricing):
    m = Fake(model="claude-haiku-4-5",
             script=[ai(SENT["completion"], tools=["search_docs"],
                        args=SENT["args"]), ai(SENT["completion"])])
    g = agent(m, tool_fns={"search_docs": lambda q: q + SENT["output"]})
    rec = recorder(serialize(g, **decl_a()), pricing)
    out = invoke(g, rec, text=SENT["prompt"])
    seen = repr(out["messages"])
    assert all(s in seen for s in SENT.values())
    env = rec.finalize()
    assert len(env.events) == 3
    data = env.model_dump_json().encode() + env.canonical_body_bytes()
    for s in SENT.values():
        assert data.count(s.encode()) == 0, s
