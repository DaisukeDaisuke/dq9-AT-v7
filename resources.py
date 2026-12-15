"""JPN data readers. Adapted MIT readers: see docs/progress.md."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import base64
import hashlib
import json
import math
import struct
import subprocess

from rom.rom_assets import narc, nitro, script

Q = 4096
JPN = 'b7a7f82f9da6f5bd08b5ae436d67cbde020f15e79534e0d34853201cd24d775d'


def read_nodes(path):
    """Read the same ROM path.gp2 member as field.cpp, in ROM order."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    def u32(p):
        return struct.unpack_from("<I", data, p)[0]
    p = next((p for p in range(0, len(data)-7, 4)
              if u32(p) == 0x01010068), None)
    if p is None:
        raise ValueError("no ROM node tag")
    n = u32(p+4)
    p += 8
    nodes, ids = [], {}
    for i in range(n):
        if u32(p) != 0xa5050064:
            raise ValueError("bad node record")
        ident = u32(p+8)
        if ident in ids:
            raise ValueError("duplicate node id")
        ids[ident] = i
        attr_flags = u32(p+12)
        nodes.append({"id": ident,
                      "attr": attr_flags & 255,
                      "flags": (attr_flags >> 8) & 255,
                      "xyz": tuple(math.trunc(x) for x in struct.unpack_from("<3f", data, p+16)),
                      "adj": []})
        p += 28
    if u32(p) != 0xff000069 or u32(p+4) != 0x0101006a:
        raise ValueError("bad edge header")
    n_edges = u32(p+8)
    p += 12
    for _ in range(n_edges):
        if u32(p) != 0x15030065:
            raise ValueError("bad edge record")
        a,b = ids[u32(p+4)], ids[u32(p+8)]
        nodes[a]["adj"].append(b)
        nodes[b]["adj"].append(a)
        p += 16
    if not nodes:
        raise ValueError("empty ROM graph")
    return nodes


def node_at(nodes, raw):
    # Arithmetic right shift and first-index tie rule from func_02028524.
    xyz = tuple(v//Q for v in raw)
    return min(range(len(nodes)),
               key=lambda i: sum(abs(a-b) for a,b in zip(xyz,nodes[i]["xyz"])))

def read_groups(path, zone):
    b = path if isinstance(path, bytes) else Path(path).read_bytes()
    groups, current, active = [], None, None
    p = 16
    while p + 4 <= len(b):
        tag, = struct.unpack_from('<I', b, p)
        if tag == 0xffffffff:
            break
        kind, words = tag & 65535, (tag >> 16) & 255
        end = p + 4 + 4 * words
        if end > len(b):
            raise ValueError('truncated encounter record')
        values = struct.unpack_from('<' + 'I' * words, b, p + 4)
        if kind == 0x69:
            active, current = values[1] & 65535, None
        elif active == zone and kind == 0x68:
            current = dict(id=values[0], entries=[])
            groups.append(current)
        elif current is not None and kind == 0x66:
            v = values[0]
            current.update(tod=v & 7, attr=(v >> 13) & 255,
                           delay=7 - ((v >> 21) & 15))
        elif current is not None and kind == 0x67:
            v = values[0]
            current['entries'].append((v & 4095, (v >> 12) & 7))
        p = end
    if not groups:
        raise ValueError('no encounter groups for zone')
    return groups


def scaled_range(n, lo, hi):
    """Half-open raw interval of v4 func_02032370's scaled selection."""
    if not 0 <= lo < hi <= n:
        raise ValueError('invalid selection range')
    def lower(k):
        a, b = 0, 32768
        while a < b:
            m = (a + b) // 2
            if int(n * ((m - 1) / 32767.0)) < k:
                a = m + 1
            else:
                b = m
        return a
    return lower(lo), lower(hi)


def eligible_groups(groups, attr, tod):
    valid = [g for g in groups if not (g['tod'] == 0 and tod == 0)
             and not (g['tod'] == 1 and tod != 0)]
    return [g for g in valid if not g['attr'] or g['attr'] & attr] or valid


def birth_guards(groups, attr, tod, species):
    """ROM-order group and weighted species draws, kept as paired predicates."""
    eligible = eligible_groups(groups, attr, tod)
    result = []
    for i, g in enumerate(eligible):
        total = sum(w for _, w in g['entries'])
        offset = 0
        for sp, w in g['entries']:
            if w > 0 and sp in species:
                result.append((g['id'], *scaled_range(len(eligible), i, i + 1),
                               *scaled_range(total, offset, offset + w)))
            offset += w
    return tuple(result)


def containers(files, key):
    """One draw for each registered container with a nonempty rank."""
    if key+'.bin' not in files:
        return 0
    counts = {}
    for table in ('randTBox.bin','randTTT.bin'):
        rows = list(script(files[table]))
        capacity, = [v[0] for op,v in rows if op==106]
        ranks = [(v[0]>>26)&31 for op,v in rows if op==105]
        if len(ranks)>capacity:
            raise ValueError('distribution capacity')
        counts[table] = Counter(ranks)
    total = 0
    for op,v in script(files[key+'.bin']):
        if op==103:
            kind = v[1]>>4 & 7
            if kind in (1,2,3,4):
                table = 'randTBox.bin' if kind==4 else 'randTTT.bin'
                total += counts[table][v[0]&65535]>0
    return total


class Game:
    def __init__(self, path):
        self.path = path
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != JPN:
            raise ValueError("expected Japanese DQIX")
        fs = nitro(data)

        def get(key):
            return data[slice(*fs[key])]

        self.enc = get('data/prm/encfld.bin')
        self.treasure = dict(narc(get('data/scenario/treasure.nsarc')))
        self.ids = {v[4]: v[0] for op, v in script(get('data/map/maplist9.bin'))
                    if op == 103 and v[0]}
        self.packed = get('data/pack_lv5/path.gp2')

    @lru_cache(None)
    def graph(self, key):
        if not hasattr(self, 'members'):
            bridge = Path(__file__).parent / 'rom' / 'gp2_bridge.cjs'
            self.members = dict(json.loads(subprocess.check_output(
                ['node', str(bridge)], input=self.packed)))
        name = (key[:3]+'P'+key[4:] if 'M' in key[2:] else key+'P00')+'.bin'
        return read_nodes(base64.b64decode(self.members[name]))

    @lru_cache(None)
    def groups(self, key):
        return read_groups(self.enc, self.ids[key])

    def load(self, key):
        return containers(self.treasure, key)


def initial_scan_pairs(path):
    """Number of ordinary two-draw sites IF a fresh, empty sweep completed."""
    data = Path(path).read_bytes()
    entries = dict(narc(data[slice(*nitro(data)['data/scenario/flditem.pac'])]))
    sites = set()
    for name, blob in entries.items():
        if not name.startswith('F') or not name.endswith('flditem.bin'):
            continue
        for op, v in script(blob):
            if op == 102 and v[0]<98:
                if v[2]!=1:
                    raise ValueError('unsupported site activation')
                sites.add(v[0])
    if len(sites)!=87:
        raise ValueError('unexpected ordinary site table')
    return len(sites)
