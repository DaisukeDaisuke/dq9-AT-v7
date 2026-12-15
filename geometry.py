"""Pointwise Q12 geometry. Unknown pose is handled by keeping separate paths."""
from functools import lru_cache
from math import isqrt
from player.movement import mul, div, TAU
from resources import Q, node_at


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def dist(a, b):
    v = sub(a, b)
    return (isqrt(dot(v, v) << 2) + 1) >> 1


def norm(v):
    sq = dot(v, v)
    if not sq:
        return v
    k = ((1 << 56) // sq) * isqrt(sq << 2)
    return tuple((k*x + (1 << 44)) >> 45 for x in v)


def advance(x, d, n):
    return tuple(a+mul(b, n) for a, b in zip(x, d))


def correct(p, home, node):
    # GetDistanceToSegment_02031468, then the >5 cut in func_020733d8
    r, length = dist(p, node), dist(home, node)
    if r <= Q*10 or not length:
        return node
    u = tuple(mul(x, div(Q, length)) for x in sub(home, node))
    v = tuple(mul(x, div(Q, r)) for x in sub(p, node))
    cosine = (dot(u, v)+2048) >> 12
    if cosine <= 0:
        return None
    walk = mul(r, cosine)
    near = home if walk > length else advance(node, u, walk)
    radius = dist(p, near)
    if radius >= Q*10:
        return None
    if radius == 0:
        return node
    sq = max(0, Q-div(mul(radius, radius), 100*Q))
    span = 10*((isqrt(sq << 32)+512) >> 10)
    if span <= Q*5:
        return node
    return advance(near, norm(sub(node, near)), min(span, dist(node, near)))


class Geometry:
    def __init__(self, nodes, assets):
        self.nodes = nodes
        self.points = [tuple(x*Q for x in n['xyz']) for n in nodes]
        self.trig = assets.sincos

    @lru_cache(8192)
    def home(self, xyz):
        return node_at(self.nodes, xyz)

    def options(self, p, yaw, occupied=(), home=None):
        """Return (fallback draw required, ordered choices BEFORE rejection)."""
        h = self.home(tuple(x//Q*Q for x in p)) if home is None else home
        free = [j for j in self.nodes[h]['adj'] if j not in occupied]
        if self.nodes[h]['adj'] and dist(self.points[h], p) > Q*5 and h not in occupied and h not in free:
            free.append(h)
        si, co = map(int, self.trig[(yaw % TAU)*4096//TAU])
        high, winner = 0, None
        for j in free:
            direction = norm(sub(self.points[j], p))
            score = (dot((si, 0, co), direction)+2048) >> 12
            if score > high:
                high, winner = score, j
        indices = [winner] if winner is not None else free
        opts = []
        for j in indices:
            point = correct(p, self.points[h], self.points[j])
            if self.nodes[j]['flags'] & 2 or point is None or dist(point, p) < 14336:
                point = None
            opts.append((j, point))
        return winner is None and bool(free), opts
