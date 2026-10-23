"""K2.7: nodes in one superstep, async: no lost event, seq contiguous.
The clock sleeps so that core's window between reading and advancing
seq is wide enough for a missing lock to show."""
import time

import pytest

from g2_support import STAMP, Fake, ai, ainvoke, parallel, recorder
from nous_langchain.serialize import serialize


def _slow():
    time.sleep(0.005)
    return STAMP


@pytest.mark.parametrize("width", [2, 8])
def test_one_superstep(pricing, width):
    names = ["P%d" % i for i in range(width)]
    souls = {n: {"mind": "claude-haiku-4-5", "tier": "Tier1",
                 "input": 1000, "output": 200} for n in names}
    for _ in range(10):
        models = {n: Fake(model="claude-haiku-4-5", script=[ai()])
                  for n in names}
        g = parallel(models)
        decl = serialize(g, world="Fan", cost_cap="1.00", currency="USD",
                         max_ticks=1, souls=souls)
        rec = recorder(decl, pricing, clock=_slow)
        ainvoke(g, rec)
        env = rec.finalize()
        assert len(env.events) == width
        assert [e.seq for e in env.events] == list(range(width))
        assert sorted(e.soul for e in env.events) == sorted(names)
        assert {e.tick for e in env.events} == {0}
