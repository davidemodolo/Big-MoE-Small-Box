"""How many of the block drafter's tokens to verify (DeepSeek's DSpark), chosen every step from what a token costs here.

exllamav3 cuts a draft at the first position whose own confidence is below a fixed threshold. But draft token j is only
of use when tokens 1..j-1 are right too: its worth is the product of the confidences so far. And it is not free: every
verified token picks its own experts, which costs little when they are in memory and a lot when they come from NVMe.

Tokens per second are highest when draft token j is verified as long as

    P(tokens 1..j all accepted)  >  rate * cost

with `rate` the tokens per ms this server reaches now and `cost` the ms one more verified token adds to a step. Both are
measured while decoding (decayed sums; the cost is the slope of step time over window length), so the window follows the
box, the memory given to the experts and the text. So is how far the confidences can be believed: the drafts accepted
over those they promised. Nothing but the window length changes: the target model verifies
every draft as before.
"""

DECAY = 0.985               # per step: about the last 70 steps count
PRIOR_STEPS = 12.0          # weight of the prior slope, in units of (window length)^2
PRIOR_COST = 0.12           # prior cost of a verified token, as a share of the mean step
PRIOR_DRAFTS = 10.0         # accepted drafts' worth of trust in the confidences as they are
LOW, HIGH = 0.05, 0.9       # bounds of the threshold


class DraftWindow:
    def __init__(self):
        self.n = self.w = self.ww = self.t = self.wt = self.tok = 0.0
        self.threshold = 0.3
        self.cost_ms = self.tok_ms = 0.0
        self.expected = self.accepted = 0.0         # since the start
        self.exp = self.acc = 0.0                   # decayed
        self.trust = 1.0
        self.steps = 0
        self._p = []                    # cumulative confidences of the draft being verified

    def window(self, conf) -> int:
        """conf: the drafter's confidence per position -> how many draft tokens to verify"""
        p, self._p, out = 1.0, [], 0
        for c in conf:
            p *= c
            self._p.append(p)
            if out == len(self._p) - 1 and p > self.threshold:
                out += 1
        return out

    def observe(self, k: int, ms: float, accepted: int):
        """One step that verified k draft tokens and took ms (drafting included)."""
        if self.n > 8 and ms > 4 * self.t / self.n:     # a stall (another process, a tier resize) is not a token's cost
            return
        self.steps += 1
        promised, d = sum(self._p[:k]), DECAY
        self.expected, self.accepted = self.expected + promised, self.accepted + accepted
        self.exp, self.acc = self.exp * d + promised, self.acc * d + accepted
        self.trust = (self.acc + PRIOR_DRAFTS) / (self.exp + PRIOR_DRAFTS)
        self.n, self.w, self.ww = self.n * d + 1, self.w * d + k, self.ww * d + k * k
        self.t, self.wt, self.tok = self.t * d + ms, self.wt * d + k * ms, self.tok * d + 1 + accepted
        mean = self.t / self.n
        var, cov = self.ww - self.w * self.w / self.n, self.wt - self.w * mean
        self.cost_ms = max(0.0, (cov + PRIOR_STEPS * PRIOR_COST * mean) / (var + PRIOR_STEPS))
        self.tok_ms = self.tok / self.t
        if self.steps >= 8:
            self.threshold = min(HIGH, max(LOW, self.tok_ms * self.cost_ms / self.trust))

    def summary(self) -> dict:
        return {"threshold": round(self.threshold, 3), "cost_ms": round(self.cost_ms, 1),
                "step_ms": round(self.t / self.n, 1) if self.n else None, "steps": self.steps, "trust": round(self.trust, 3),
                "expected_accepted": round(self.expected, 1), "accepted": int(self.accepted)}


def install(draft_model):
    """-> a DraftWindow that decides for this drafter, or None when it has no confidence head to ask. Batches of more
    than one sequence keep exllamav3's rule."""
    if not hasattr(draft_model, "_conf_stats") or not hasattr(draft_model, "draft_conf_threshold"):
        return None
    ctl, sample = DraftWindow(), draft_model.sample_from_state

    def sample_from_state(state, params):
        draft_model._conf_stats = []
        out = sample(state, params)
        if out.shape[0] == 1 and draft_model._conf_stats:
            params["draft_confidence_len"] = ctl.window(draft_model._conf_stats[-1])
        return out
    draft_model.sample_from_state = sample_from_state
    return ctl
