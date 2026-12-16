"""Generate a sealed train/test set with separate emulator episodes.
The local original is never changed. See corpus.json for every interval.
"""
import argparse,json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

def run(args):
    base=Path(__file__).resolve().parent
    plan=json.loads(args.plan.read_text())
    args.data.mkdir(parents=True,exist_ok=True)
    dst=args.data/'inputs';logs=args.data/'logs'
    dst.mkdir(exist_ok=True);logs.mkdir(exist_ok=True)
    files={}
    with ZipFile(args.states)as z:
        for t in sorted({m['first']for p in plan.values()for m in p}):
            member=next(n for n in z.namelist() if n.rsplit('/',1)[-1].endswith(f'_v5-{t:06d}.dst'))
            target=dst/member.rsplit('/',1)[-1]
            if not target.exists():target.write_bytes(z.read(member))
            files[t]=target
    tasks=[m for partition,p in plan.items()if args.partition in ('all',partition) for m in p]
    def task(m):
        work=args.data/m['name']
        if work.exists():raise FileExistsError(work)
        first=m['first']
        command=[sys.executable,str(base/'rompair.py'),str(args.rom),str(args.headless),str(args.assets),
                 str(files[first]),str(args.movie),str(work),'--first',str(first),'--skip',str(m['skip']),
                 '--frames',str(m['frames']),'--twin','--sync',str(args.sync),'--alpha-mode','scale']
        if args.save_hidden:command+=['--save-hidden']
        for k in ('seed','idle'):
            if k in m:command+=['--'+k,str(m[k])]
        with (logs/m['name']).open('x')as fp:
            done=subprocess.run(command,stdout=fp,stderr=subprocess.STDOUT)
        print(m['name'],done.returncode,flush=True)
        return done.returncode
    with ThreadPoolExecutor(args.jobs)as pool:
        outcome=list(pool.map(task,tasks))
    if any(outcome):raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('rom','headless','assets','states','movie','data'):p.add_argument(k,type=Path)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--save-hidden',action='store_true')
    p.add_argument('--partition',choices=['all','train','test'],default='all')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--sync',type=int,default=12)
    run(p.parse_args())
