"""Necessary conditions only: unordered observations -> nonoverlapping draw pairs."""
from collections import Counter
from functools import lru_cache
from itertools import product
import numpy as np

from resources import birth_guards


def tape(seed, stop):
    if stop < 0 or not 0 <= seed < 2**32:
        raise ValueError("bad seed or terminal index")
    out = np.empty(stop+1, np.uint16)
    for i in range(stop+1):
        out[i] = (seed >> 16) & 32767
        seed = (seed * 0x41c64e6d + 0x3039) & 0xffffffff
    return out


def demands(frames, errors=0, minimal=True):
    """Minimal multisets of physical births that can cover every image.

    Each item in a frame is a list of possible species at one distinct box.
    Across frames reuse is allowed, not required; taking maxima only relaxes.
    errors is a total over boxes, NOT over species. 0 means trust all boxes.
    """
    if errors < 0:
        raise ValueError('negative error budget')
    state = {(): 0}
    for frame in frames:
        if not frame:
            continue
        if any(not box or min(box) <= 0 for box in frame):
            raise ValueError("expected positive species IDs")
        choices = [set(box) | ({0} if errors else set()) for box in frame]
        new = {}
        for row in product(*choices):
            current = Counter(row)
            omitted = current.pop(0, 0)
            for profile, used in state.items():
                cost = used + omitted
                if cost <= errors:
                    key = tuple(sorted((Counter(profile) | current).elements()))
                    new[key] = min(new.get(key, cost), cost)
        if not minimal:
            # Fixed gap ceilings are not monotone under dropping constraints:
            # removing a paired birth could exceed a between-pair ceiling.
            state = new
            continue
        # Dominated states can never lower the minimum end in a continuation.
        state = {}
        kept = []
        for key, cost in sorted(new.items(), key=lambda x: (len(x[0]), x[1])):
            counts = Counter(key)
            if not any(c <= cost and p <= counts for p, c in kept):
                kept.append((counts, cost))
                state[key] = cost
    if not minimal:
        return tuple(state)
    return tuple(k for k in state if not any(Counter(p) < Counter(k) for p in state))


def mask(values):
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


_BYTE_POSITIONS=tuple(tuple(j for j in range(8) if value>>j&1) for value in range(256))


def members(bits):
    if bits<0:raise ValueError('expected unsigned bitset')
    size=bits.bit_length()
    if size>=256 and bits.bit_count()>=128:
        # Avoid a large integer negation/XOR for each retained AT in dense
        # cohorts. Byte order agrees with the native engine's rank masks.
        for i,value in enumerate(bits.to_bytes((size+7)//8,'little')):
            for j in _BYTE_POSITIONS[value]:
                yield 8*i+j
        return
    while bits:
        b = bits & -bits
        yield b.bit_length()-1
        bits ^= b


def interval(a, b):
    if a < 0 or b < a:
        raise ValueError('bad index interval')
    return ((1 << (b-a+1))-1) << a


def spread(bits, first, last):
    """OR of all translations [first,last], in O(log(width)) big-int ops."""
    if not 0 <= first <= last:
        raise ValueError('bad gap')
    n, width = last-first+1, 1
    while width*2 <= n:
        bits |= bits << width
        width *= 2
    return (bits | bits << (n-width)) << first


class Pairs:
    """Index B is the species draw, paired with B-1 on this SAME tape."""
    def __init__(self, game, key, raw):
        self.raw = raw
        self.groups = game.groups(key)
        self.attrs = {n['attr'] for n in game.graph(key)}
        self.cache = {}

    def possible(self, species, attrs=None, times=(0, 1)):
        attrs = self.attrs if attrs is None else attrs
        key = (species, tuple(sorted(attrs)), tuple(times))
        if key not in self.cache:
            guards = {g for attr in attrs for time in times
                      for g in birth_guards(self.groups, attr, time, {species})}
            if not guards:
                raise ValueError(f'species {species} has no eligible draw pair')
            a, b = self.raw[1:-1], self.raw[2:]
            yes = np.zeros(len(b), bool)
            for _, lo, hi, p, q in guards:
                yes |= (lo <= a) & (a < hi) & (p <= b) & (b < q)
            self.cache[key] = mask(yes) << 2
        return self.cache[key]


def reduce_field(pairs, frames, start, errors=0):
    """Return earliest relaxed witness, or prove it lies beyond the tape."""
    @lru_cache(None)
    def earliest(needed):
        if not needed:
            return start, ()
        best = None
        for sp in set(needed):
            i = needed.index(sp)
            parent = earliest(needed[:i] + needed[i+1:])
            if parent is None:
                continue
            hits = pairs.possible(sp) >> (parent[0] + 2)
            if hits:
                b = parent[0] + 1 + (hits & -hits).bit_length()
                item = b, parent[1] + ((sp, b),)
                if best is None or item < best:
                    best = item
        return best

    profiles = demands(frames, errors)
    best = min((r for p in profiles if (r := earliest(p)) is not None), default=None)
    return dict(lower=best[0] if best else max(start, len(pairs.raw)),
                pairs=best[1] if best else None, profiles=len(profiles),
                states=earliest.cache_info().currsize)


def slide(pairs, frames, entries, before, between, after, errors=0):
    """Bounded outer set. Extra draws can include wholly unseen births.

    Rewind each species in every admissible last-earliest order. Offset d
    always means A-B for that branch. The returned key keeps A-Z and the
    offset of the last required B for subsequent evidence. No clocks inferred.
    """
    if not entries:
        return {}
    out = {}
    stop = len(pairs.raw)-1

    @lru_cache(None)
    def parents(needed):
        # (total width, latest tail) -> bitset of possible current A
        if not needed:
            return {}
        ans = {}
        for sp in set(needed):
            i = needed.index(sp)
            rest = needed[:i] + needed[i+1:]
            prev = parents(rest) if rest else {(0, 0): entries}
            gap = between if rest else before
            for (width, _), prev_bits in prev.items():
                for extra in range(gap[0], gap[1]+1):
                    step = extra+2
                    born = (prev_bits << step) & pairs.possible(sp)
                    if born:
                        key = width+step, 0
                        ans[key] = ans.get(key, 0) | born
        return ans

    for gap in (before, between, after):
        if len(gap) != 2 or not 0 <= gap[0] <= gap[1]:
            raise ValueError('bad gap interval')
    for p in demands(frames, errors, minimal=False):
        if not p:
            raise ValueError("no trusted pair: leave total consumption unconstrained")
        max_width = before[1]+2*len(p)+(len(p)-1)*between[1]+after[1]
        if entries.bit_length()-1 + max_width > stop:
            raise ValueError("tape shorter than the hypothesized horizon")
        for (width, _), bits in parents(p).items():
            for tail in range(after[0], after[1]+1):
                k = width+tail, tail
                out[k] = out.get(k, 0) | bits << tail
    return out
