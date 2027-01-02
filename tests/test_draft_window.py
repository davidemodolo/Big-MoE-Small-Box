"""engine/draft_window.py: the window maximises tokens per second on simulated boxes."""
import random
import types

from bigmoe.engine.draft_window import HIGH, DraftWindow, install


def simulate(pick, base, cost, steps=4000, seed=3, observe=None):
    rnd, ms, tok = random.Random(seed), 0.0, 0
    for _ in range(steps):
        level = rnd.choice((0.5, 0.75, 0.95))             # easy and hard text
        conf = [min(0.99, max(0.05, rnd.gauss(level, 0.08))) for _ in range(5)]
        k = pick(conf)
        acc = 0
        while acc < k and rnd.random() < conf[acc]:
            acc += 1
        t = (base + cost * k) * rnd.uniform(0.85, 1.15)
        ms, tok = ms + t, tok + 1 + acc
        if observe:
            observe(k, t, acc)
    return tok / ms * 1000


def per_position(thr):
    def pick(conf):
        n = 0
        while n < len(conf) and conf[n] >= thr:
            n += 1
        return n
    return pick


def test_beats_every_fixed_threshold_on_slow_and_fast_boxes():
    for base, cost in ((166, 100), (110, 25), (60, 4)):   # NVMe-bound, mostly in RAM, all in memory
        c = DraftWindow()
        auto = simulate(c.window, base, cost, observe=c.observe)
        fixed = {t: simulate(per_position(t), base, cost) for t in (0.0, 0.3, 0.5, 0.7, 2.0)}
        assert auto > 0.985 * max(fixed.values()), (base, cost, auto, fixed)
        assert abs(c.cost_ms - cost) < 0.35 * cost + 3


def test_window_uses_the_product_and_survives_stalls():
    c = DraftWindow()
    assert c.window([0.6] * 5) == 2 and c.window([0.1, 0.99]) == 0 and c.window([0.99] * 5) == 5
    for _ in range(50):
        c.observe(3, 300, 2)
    before = c.summary()
    c.observe(0, 60000, 0)
    assert c.summary() == before and 0 < c.threshold <= HIGH


def test_an_overconfident_drafter_is_not_believed():
    c, rnd, used = DraftWindow(), random.Random(1), []
    for _ in range(400):
        k = c.window([0.95] * 5)
        used.append(k)
        c.observe(k, 100 + 20 * k, int(k > 0 and rnd.random() < 0.05))
    assert c.trust < 0.3 and sum(used[200:]) / 200 < 2.5 and used[0] == 5


def test_install():
    assert install(types.SimpleNamespace()) is None
    out = types.SimpleNamespace(shape=(1, 6))

    def sample(state, params):
        params["draft_confidence_len"] = 5
        m._conf_stats.append([0.9, 0.9, 0.1, 0.9, 0.9])
        return out
    m = types.SimpleNamespace(_conf_stats=None, draft_conf_threshold=0.5, sample_from_state=sample)
    assert install(m) is not None
    p = {}
    assert m.sample_from_state(None, p) is out and p["draft_confidence_len"] == 2
    out.shape = (2, 6)
    m.sample_from_state(None, p)
    assert p["draft_confidence_len"] == 5
