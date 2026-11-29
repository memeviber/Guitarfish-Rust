"""Repeated fixed-depth or fixed-node UCI benchmark, only standard Python.
Run each candidate separately on the same machine, CPU affinity and model.
Example: python tools/bench_native.py --engine 'target/release/guitarfish.exe' --model sf12 --nodes 30000
"""
import argparse, json, pathlib, queue, re, subprocess, threading, time
FENS = [
 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
 'r4rk1/1pp2ppp/p1npbn2/4p3/4P3/1PNPB1P1/PBP2P1P/R2Q1RK1 w - - 0 15',
 '8/6k1/8/4P3/3K4/8/8/8 b - - 0 1',
]

def main():
 p=argparse.ArgumentParser();p.add_argument('--engine',required=True);p.add_argument('--model',choices=['sf12','v64','v9'],default='v64');p.add_argument('--depth',type=int,default=9);p.add_argument('--nodes',type=int);p.add_argument('--repeats',type=int,default=3);p.add_argument('--hash',type=int,default=64);p.add_argument('--timeout',type=float,default=180);p.add_argument('--out',default='bench_results.json');a=p.parse_args()
 exe=pathlib.Path(a.engine).resolve();root=pathlib.Path(__file__).resolve().parents[1]
 proc=subprocess.Popen([str(exe),'--model',a.model],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
 q=queue.Queue()
 def reader():
  for line in proc.stdout:q.put(line.strip())
  q.put(None)
 threading.Thread(target=reader,daemon=True).start()
 def send(s):proc.stdin.write(s+'\n');proc.stdin.flush()
 def read_until(prefix):
  end=time.monotonic()+a.timeout;out=[]
  while True:
   remaining=end-time.monotonic()
   if remaining<=0:raise TimeoutError(f'Waiting for {prefix}: {out[-5:]}')
   line=q.get(timeout=remaining)
   if line is None:raise RuntimeError('Engine exited')
   out.append(line)
   if line.startswith(prefix):return out
 results=[]
 try:
  send('uci');read_until('uciok');send(f'setoption name Hash value {a.hash}');send('isready');read_until('readyok')
  for repeat in range(a.repeats):
   for fen in FENS:
    send('ucinewgame');send('isready');read_until('readyok');send('position fen '+fen)
    t=time.perf_counter();send(f'go nodes {a.nodes}' if a.nodes else f'go depth {a.depth}');out=read_until('bestmove ');wall=time.perf_counter()-t
    infos=[x for x in out if x.startswith('info depth ')]
    info=infos[-1] if infos else ''
    row={'repeat':repeat,'fen':fen,'wall_s':wall,'bestmove':out[-1].split()[1],'last_completed_info':info}
    for field in ('depth','nodes','nps','time'):
     m=re.search(r'\b'+field+r' (\d+)',info);row[field]=int(m.group(1)) if m else None
    if a.nodes:row['note']='nodes/NPS are from last completed iteration, not total interrupted iteration'
    results.append(row);print(json.dumps(row),flush=True)
 finally:
  if proc.poll() is None:
   try:send('quit');proc.wait(timeout=3)
   except Exception:proc.kill();proc.wait()
  pathlib.Path(a.out).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
