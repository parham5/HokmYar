"""Neural agents: raw NN policy and NN-guided PIMC search (belief sampling +
candidate pruning by NN prior + exact endgame + match-value DP scoring)."""
from __future__ import annotations
import random, time
import numpy as np
from .hokm_env import Obs, suit_of, team_of, legal_from_hand, distinct_sorted
from .features import encode, legal_mask
from .pimc import PimcAgent
from .policies import tactical_v3, ZOO

class NNPolicy:
    def __init__(self, net, temperature=0.0, seed=0):
        self.net = net; self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.times = []
    def probs(self, obs: Obs):
        x = encode(obs)
        logits, _vals = self.net.predict(x)
        logits = logits[0]
        mask = legal_mask(obs)
        masked = np.where(mask > 0, logits, -1e9)
        if self.temperature and self.temperature > 0:
            z = masked / self.temperature
            z = z - z.max()
            e = np.exp(z) * mask
            p = e / (e.sum() + 1e-12)
            return p, mask
        e = np.exp(masked - masked.max()) * mask
        return e / (e.sum() + 1e-12), mask
    def __call__(self, obs_build, ctx, rng):
        t0 = time.perf_counter()
        obs = obs_build() if callable(obs_build) else obs_build
        p, mask = self.probs(obs)
        if self.temperature and self.temperature > 0:
            card = int(self.rng.choice(52, p=p))
        else:
            card = int(np.argmax(p))
        # safety: must be in hand & legal
        legal = legal_from_hand(list(obs.userHand), obs.leadSuit)
        if card not in legal:
            card = int(np.argmax(np.where(mask > 0, p, -1)))
            if card not in legal: card = legal[0]
        self.times.append((time.perf_counter() - t0) * 1000)
        return card

class NNSearchAgent:
    """PIMC search guided by NN: top-k candidate pruning (+tactical always),
    v3-tactical rollouts (or NN-argmax rollout if rollout='nn-approx' not used),
    exact endgame, match-value scoring. Modes via n_worlds/topk."""
    def __init__(self, net, n_worlds=32, topk=4, rollout='v3', exact_max=14, seed=0,
                 value_blend=0.0):
        self.net = net; self.topk = topk; self.value_blend = value_blend
        self.times = []
        self._nn = NNPolicy(net, temperature=0.0, seed=seed)
        def candidates_fn(obs, tactical_card):
            p, _m = self._nn.probs(obs)
            order = np.argsort(-p)
            cand = []
            for c in order:
                if p[c] > 0 and int(c) in legal_from_hand(list(obs.userHand), obs.leadSuit):
                    cand.append(int(c))
                if len(cand) >= self.topk: break
            if tactical_card not in cand: cand.append(tactical_card)
            return cand
        self.agent = PimcAgent(n_worlds=n_worlds, rollout=rollout, exact_max=exact_max,
                               behavior_weights=False, candidates=candidates_fn, seed=seed)
        self.rng = random.Random(seed)
    def config(self):
        return {'n_worlds': self.agent.n_worlds, 'topk': self.topk, 'rollout': self.agent.rollout_name,
                'exact_max': self.agent.exact_max}
    def decide(self, obs: Obs, seed=None):
        t0 = time.perf_counter()
        dec = self.agent.decide(obs, seed=seed)
        self.times.append((time.perf_counter() - t0) * 1000)
        return dec
    def __call__(self, obs_build, ctx, rng):
        obs = obs_build() if callable(obs_build) else obs_build
        return self.decide(obs)['best']

def make_agent(name, net=None, trump_net=None, seed=0, worlds=32):
    if name == 'nn':
        return NNPolicy(net, temperature=0.0, seed=seed)
    if name == 'nn-search':
        return NNSearchAgent(net, n_worlds=worlds, topk=4, rollout='v3', seed=seed)
    if name == 'nn-search-pro':
        return NNSearchAgent(net, n_worlds=worlds * 2, topk=5, rollout='v3', seed=seed)
    if name == 'pimc-py':
        ag = PimcAgent(n_worlds=worlds, rollout='v2', exact_max=14, seed=seed)
        return _PimcCallable(ag)
    if name == 'pimc-teacher':
        ag = PimcAgent(n_worlds=worlds, rollout='v3', exact_max=14, seed=seed)
        return _PimcCallable(ag)
    if name == 'pimc-behavior':
        ag = PimcAgent(n_worlds=worlds, rollout='v3', exact_max=14, seed=seed, behavior_weights=True)
        return _PimcCallable(ag)
    if name in ZOO:
        fn = ZOO[name]
        return lambda o, c, r: fn(list((o() if callable(o) else o).userHand), c, r)
    raise ValueError(name)

class _PimcCallable:
    def __init__(self, agent): self.agent = agent; self.times = []
    def __call__(self, obs_build, ctx, rng):
        t0 = time.perf_counter()
        obs = obs_build() if callable(obs_build) else obs_build
        card = self.agent.decide(obs)['best']
        self.times.append((time.perf_counter() - t0) * 1000)
        return card

def nn_trump_chooser(trump_net, rules, redeal_margin_threshold=None):
    from .features import encode_trump
    from .hokm_env import is_dehlokam
    def chooser(fCards, hakimSeat, seed, nPlayers=4, nDecks=1, scores=None, handSize=13, winTricks=7):
        # play_match calls chooser(fCards, hakimSeat, seed) only; context defaults 4x1 refined by factory below
        x = encode_trump(fCards, nPlayers, nDecks, handSize, winTricks, scores or [0, 0], hakimSeat, rules.targetScore)
        margins = trump_net.predict(x)[0] * 13.0
        best = int(np.argmax(margins))
        if redeal_margin_threshold is not None and rules.allowDehlokam and is_dehlokam(fCards):
            if margins[best] < redeal_margin_threshold:
                return 'redeal'
        return best
    return chooser
