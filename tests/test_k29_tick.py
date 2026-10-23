"""K2.9: tick is the per-soul call ordinal; shapes B and C conform
clean, and one extra call fails."""
from conftest import decl_b
from g2_support import Fake, ai, chain, conform, cycle, recorder
from nous_langchain.serialize import serialize

C_DECL = dict(world="ReviewLoop", cost_cap="1.00", currency="USD",
              max_ticks=3, souls={
                  "Writer": {"mind": "claude-haiku-4-5", "tier": "Tier1",
                             "input": 3000, "output": 1500},
                  "Reviewer": {"mind": "gpt-5-mini", "tier": "Tier1",
                               "input": 1000, "output": 200}})


def _b(calls=None):
    models = {"Router": Fake(model="gpt-5-mini", script=[ai()]),
              "Researcher": Fake(model="deepseek-flash", script=[ai()]),
              "Writer": Fake(model="claude-haiku-4-5", script=[ai()])}
    return chain(models, calls)


def _run(g, decl, pricing, state):
    rec = recorder(decl, pricing)
    g.invoke(state, {"callbacks": [rec]})
    return rec.finalize()


def test_shape_b_conforms_clean(pricing):
    g = _b()
    decl = serialize(g, **decl_b())
    env = _run(g, decl, pricing, {"n": 0})
    assert [(e.soul, e.tick) for e in env.events] == [
        ("Router", 0), ("Researcher", 0), ("Writer", 0)]
    assert conform(decl, pricing, env).ok is True


def test_shape_b_one_extra_call_fails(pricing):
    g = _b({"Router": 2})
    decl = serialize(g, **decl_b())
    env = _run(g, decl, pricing, {"n": 0})
    d = conform(decl, pricing, env)
    assert d.assumption_discharge_ok is False


def _c(rounds):
    return cycle(Fake(model="claude-haiku-4-5", script=[ai()]),
                 Fake(model="gpt-5-mini", script=[ai()]), rounds)


def test_shape_c_conforms_clean(pricing):
    g = _c(3)
    decl = serialize(g, **C_DECL)
    env = _run(g, decl, pricing, {"n": 0})
    assert [(e.soul, e.tick) for e in env.events] == [
        ("Writer", 0), ("Reviewer", 0), ("Writer", 1), ("Reviewer", 1),
        ("Writer", 2), ("Reviewer", 2)]
    assert conform(decl, pricing, env).ok is True


def test_shape_c_one_extra_round_fails(pricing):
    g = _c(4)
    decl = serialize(g, **C_DECL)
    env = _run(g, decl, pricing, {"n": 0})
    d = conform(decl, pricing, env)
    assert d.assumption_discharge_ok is False
