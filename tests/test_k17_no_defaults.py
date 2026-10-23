"""K1.7: no defaults. A declared node missing a field, or carrying the
wrong type, is refused at both ends."""
import json

import pytest

from conftest import decl_b, make_chain
from nous_langchain import emit as E
from nous_langchain import serialize as S

SOUL = {"name": "model", "mind": "claude-haiku-4-5", "tier": "Tier1",
        "input": 4000, "output": 800}


def _doc(soul):
    return json.dumps({"schema": E.SCHEMA,
                       "world": {"name": "W", "cost_cap": "0.50",
                                 "currency": "USD", "max_ticks": 8},
                       "souls": [soul], "events": []}).encode()


@pytest.mark.parametrize("field", ["mind", "tier", "input", "output"])
def test_emitter_refuses_a_missing_field(field):
    s = dict(SOUL)
    del s[field]
    with pytest.raises(E.EmitRefused):
        E.emit_bytes(_doc(s))


@pytest.mark.parametrize("field,value", [
    ("input", True), ("output", 800.0), ("input", "4000"), ("output", 0),
    ("input", -1), ("mind", 5), ("tier", None)])
def test_emitter_refuses_a_wrong_value(field, value):
    s = dict(SOUL, **{field: value})
    with pytest.raises(E.EmitRefused):
        E.emit_bytes(_doc(s))


def test_emitter_accepts_the_full_soul():
    assert "tokens: input=4000 output=800" in E.emit_bytes(_doc(SOUL))


@pytest.mark.parametrize("field", ["mind", "tier", "input", "output"])
def test_serializer_refuses_a_missing_field(tmp_path, field):
    souls = decl_b()["souls"]
    del souls["Writer"][field]
    with pytest.raises(S.SerializeRefused):
        S.write(make_chain(), tmp_path / "d.json", tmp_path / "d.nous",
                **decl_b(souls=souls))
    assert list(tmp_path.iterdir()) == []
