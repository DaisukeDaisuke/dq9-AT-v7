"""Match the top-screen title against JPN 10x10 text, not minimap colour.

Format reference: Nds9ToFonts.js f23beb3, font-parser.js (MIT).
Only the raw f10.mes bitmap stream is needed here; no font files are saved.
"""
import base64
import json
from pathlib import Path
import struct
import subprocess

import cv2
import numpy as np

from rom.rom_assets import nitro


def glyphs(data):
    stride,w,h,count,table,bitmap = struct.unpack_from('<HBB2xHII',data)
    if (stride,w,h) != (13,10,10) or bitmap+count*stride > len(data):
        raise ValueError('expected complete 10x10 f10.mes')
    raw = np.frombuffer(data,np.uint8,count*stride,bitmap).reshape(count,stride)
    tiles = np.unpackbits(raw,axis=1,bitorder='little')[:,:100].reshape(count,10,10)
    chars = data[table:table+count*2].decode('cp932')
    return dict(zip(chars,tiles,strict=True)) | {'　':np.zeros((10,10),np.uint8)}


def load_font(path):
    rom = Path(path).read_bytes()
    a,b = nitro(rom)['data/pack_lv5/font_lv5.gp2']
    bridge = Path(__file__).resolve().parents[1]/'rom'/'gp2_bridge.cjs'
    files = json.loads(subprocess.check_output(['node',str(bridge)],input=rom[a:b]))
    return glyphs(base64.b64decode(dict(files)['f10.mes']))


class Titles:
    def __init__(self, font, names):
        self.templates = {}
        for key,name in names.items():
            if not name or len(name)>25 or set(name)-font.keys():
                continue
            if name not in self.templates:
                mask = np.hstack([font[c] for c in name]).astype(np.float32)
                self.templates[name] = cv2.GaussianBlur(mask,(3,3),.55), []
            self.templates[name][1].append(key)

    def scores(self, top):
        band = cv2.cvtColor(top[:18],cv2.COLOR_BGR2GRAY).astype(np.float32)
        for name,(template,keys) in self.templates.items():
            result = cv2.matchTemplate(band,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y) = cv2.minMaxLoc(result)
            if score >= .78 and band[y:y+10,x:x+template.shape[1]].std() >= 14:
                yield score,name,keys,x,y

    def read(self, top):
        ranked = sorted(self.scores(top),reverse=True)
        if not ranked:
            return None
        # A city name can be embedded in a region, or a floor can extend
        # the exterior's title. Only ignore a substring at the same pixels.
        near = [r for r in ranked if r[0] >= ranked[0][0]-.035]
        score,title,keys,x,y = max(near,key=lambda r:len(r[1]))
        for _,name,_,u,v in near:
            pos = title.find(name)
            if pos < 0 or abs(u-x-10*pos)>1 or abs(v-y)>1:
                return None
        if score < .86:
            return None
        return dict(title=title,keys=keys,xy=[x,y],score=round(score,4))


class AnchoredTitles(Titles):
    """All ROM names, comparing only likely left/right title-box positions.

    A name token need not be unique: preserve every key with the same name.
    """
    def __init__(self,font,names):
        super().__init__(font,names)
        self.batches=[]
        for width in sorted({v[0].shape[1] for v in self.templates.values()}):
            items=[(name,v) for name,v in self.templates.items() if v[0].shape[1]==width]
            positions=[(x,y) for y in (2,3,4)
                       for x in sorted({*range(3,15),*range(max(0,256-width-18),max(1,256-width-3))})
                       if x+width<=256]
            if not positions:continue
            rows=np.stack([v[0].ravel() for _,v in items])
            rows-=rows.mean(axis=1,keepdims=True)
            rows/=np.maximum(1.,np.linalg.norm(rows,axis=1,keepdims=True))
            self.batches.append((width,items,positions,rows))

    def scores(self,top):
        band=cv2.cvtColor(top[:18],cv2.COLOR_BGR2GRAY).astype(np.float32)
        for width,items,positions,rows in self.batches:
            screen=np.stack([band[y:y+10,x:x+width].ravel() for x,y in positions])
            screen-=screen.mean(axis=1,keepdims=True)
            norms=np.linalg.norm(screen,axis=1)
            screen/=np.maximum(1.,norms)[:,None]
            sim=cv2.gemm(rows,screen,1,None,0,flags=cv2.GEMM_2_T)
            sim[:,norms<14*np.sqrt(width*10)]=0
            indices=sim.argmax(axis=1)
            for i,j in enumerate(indices):
                score=float(sim[i,j])
                if score>=.78:
                    x,y=positions[j]
                    name,(_,keys)=items[i]
                    yield score,name,keys,x,y


def main():
    import argparse
    cli=argparse.ArgumentParser(description='Dump the map-title font dynamically from a local ROM.')
    cli.add_argument('rom',type=Path)
    cli.add_argument('out',type=Path)
    a=cli.parse_args()
    # Do not ship the extracted glyph artwork together with the program.
    font=load_font(a.rom)
    with a.out.open('x',encoding='utf8') as out:
        json.dump({name:[''.join(str(i) for i in row) for row in m]
                   for name,m in font.items()},out,ensure_ascii=False)


if __name__=='__main__':
    main()
