"""Build the approach and shrine field-model bank. Input: JPN ROM only."""
import argparse
from pathlib import Path

import numpy as np

from .render import extract, map_species, materials, raster


def build(rom, output, zones):
    ids = set().union(*(map_species(rom, zone)[0] for zone in zones))
    textures = {}
    views = {}
    catalog = []
    for sid, name, stem, v, triangles, billboard, pose, uv, mi, model in extract(rom, ids, True):
        if pose in ('bind','appear0'):
            continue
        # The existing renderer treats billboards as ordinary geometry.
        # Record that approximation; do not silently omit the species.
        if sid not in textures:
            print(sid, name, 'billboard approximation' if billboard else '', flush=True)
            catalog.append((str(sid),stem.removesuffix('_f'),name))
            textures[sid] = materials(model)
        for angle in range(0, 360, 30):
            for pitch in (30, 45):
                a, p = np.deg2rad([angle, pitch])
                image = raster(v, triangles, uv, mi, textures[sid], a, p, size=80)
                if not image.size:
                    raise ValueError(f'empty raster: {sid} {pose}')
                # Preserve projected model bounds before raster() normalizes size.
                x = v[:, 0]*np.cos(a) - v[:, 2]*np.sin(a)
                z = v[:, 0]*np.sin(a) + v[:, 2]*np.cos(a)
                y = z*np.sin(p) - v[:, 1]*np.cos(p)
                key = f'{sid}_{pose}_{angle}_{pitch}'
                views[key] = image, (x.min(), y.min(), np.ptp(x), np.ptp(y))
    missing = ids - textures.keys()
    if missing:
        raise ValueError(f'missing species: {missing}')
    images = np.zeros((len(views), 80, 80, 4), np.uint8)
    for i, (image, _) in enumerate(views.values()):
        images[i, :image.shape[0], :image.shape[1]] = image
    with output.open('wb') as f:
        np.savez_compressed(f, views=list(views), bounds=[b for _, b in views.values()],
                            bgra=images, catalog=catalog)
    print(len(views), 'views')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rom', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--zones',type=int,nargs='+',default=[20005,20006,7402])
    args = parser.parse_args()
    build(args.rom, args.output,args.zones)
