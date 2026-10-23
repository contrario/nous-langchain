"""K1.3: names carrying NOUS syntax are refused, at both ends."""
import json

import pytest

from conftest import decl_a, decl_b, make_agent, make_chain
from nous_langchain import emit as E
from nous_langchain import serialize as S


def _doc(**over):
    d = {"schema": E.SCHEMA,
         "world": {"name": "AgentLoop", "cost_cap": "0.50",
                   "currency": "USD", "max_ticks": 8},
         "souls": [{"name": "model", "mind": "claude-haiku-4-5",
                    "tier": "Tier1", "input": 4000, "output": 800}],
         "events": ["get_weather", "search_docs"]}
    for path, value in over.items():
        node = d
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[int(k)] if k.isdigit() else node[k]
        node[int(keys[-1]) if keys[-1].isdigit() else keys[-1]] = value
    return json.dumps(d).encode()


INJECT = {
    "souls.0.name": "a}\nsoul Evil {",
    "events.0": "x }\nlaw at_most(0, y)",
    "souls.0.mind": "claude-haiku-4-5 @ Tier1\n    tokens: input=1 output=1",
    "world.cost_cap": "0.50 USD\n    max_ticks: 999",
    "souls.0.tier": "Tier1\n}",
    "world.name": "AgentLoop {\n}\nworld Evil",
}


@pytest.mark.parametrize("path", sorted(INJECT))
def test_emitter_refuses_injection(path):
    with pytest.raises(E.EmitRefused):
        E.emit_bytes(_doc(**{path: INJECT[path]}))


NO_SPACE = {
    "souls.0.name": "a}",
    "events.0": "x:y",
    "world.name": "W{",
    "events.1": "b{c",
}


@pytest.mark.parametrize("path", sorted(NO_SPACE))
def test_a_name_with_syntax_and_no_space(path):
    with pytest.raises(E.EmitRefused) as e:
        E.emit_bytes(_doc(**{path: NO_SPACE[path]}))
    assert e.value.code == 17


def test_emitter_accepts_the_clean_doc():
    text = E.emit_bytes(_doc())
    assert "soul model {" in text


def test_serializer_refuses_injected_node(tmp_path):
    bad = "a}\nsoul Evil {"
    g = make_chain(("Router", bad, "Writer"))
    souls = decl_b()["souls"]
    souls[bad] = souls.pop("Researcher")
    with pytest.raises(S.SerializeRefused):
        S.write(g, tmp_path / "d.json", tmp_path / "d.nous",
                **decl_b(souls=souls))
    assert list(tmp_path.iterdir()) == []


def test_serializer_refuses_injected_tool(tmp_path):
    g = make_agent(("search_docs", "x }\nlaw at_most(0, y)"))
    with pytest.raises(S.SerializeRefused):
        S.write(g, tmp_path / "d.json", tmp_path / "d.nous", **decl_a())
    assert list(tmp_path.iterdir()) == []
