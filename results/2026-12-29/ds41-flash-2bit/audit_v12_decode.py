"""Recompute V12 decode budgets and holdout sensitivity from raw logs, Python 3."""
from pathlib import Path
from statistics import mean,median
import csv,re
R=Path(__file__).resolve().parent/'runs'
modes=['base_k6','v10_k6','v11_dyn070','v12_det','v12_cold4']
def load(f):
 s=f.read_text()
 t=s.split('  Breakdown (ms/tok):')[-1]
 r={k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',t)}
 n,r['ms'],hits,lookups,gb=map(float,re.search(r'Decode +\(\d+ tok, (\d+) steps\): ([\d.]+) ms/tok .*?\((\d+)/(\d+)\) \| SSD=([\d.]+)',s).groups())
 assert n==255 and lookups>0, f
 r['ids']=lookups/n
 r['miss']=(lookups-hits)/n
 r['hit']=hits/n
 r['gb']=r.get('ssd_bytes',gb*1e9*n)/1e9/n
 r['pf']=float(re.search(r'Prefill \(.+?\): ([\d.]+) ms',s)[1])/1000
 r['body']=s.split('[PREFILL-MACRO]')[-1].split('\n',1)[-1].split('=== [TELEMETRY]')[0].strip()
 r['expert']=r['moe_hit']+r['miss_comp']
 r['rest']=r['ms']-r['expert']-r['io_wait']-r['het_wait']
 r['a78hits']=r['hit']-r.get('A55_exp',0)-r.get('NPU_exp',0)
 r['a78']=r['a78hits']+r['miss']
 r['dh']=r['dense']+r['head']
 r['prompt']=re.search(r'^\[PROMPT\].*',s,re.M)[0]
 return r
def nll(mode):
 d={}
 for domain in ['code','en','num','zh']:
  for r in csv.DictReader((R/'v12-holdout'/mode/(domain+'.csv')).open()):
   if r['phase']=='decode':d[domain,int(r['pos']),int(r['target'])]=float(r['nll'])
 return d
def avg(d,k):return mean(x[k] for x in d)
allr={m:[load(f) for f in sorted((R/'v12-accept/core').glob('*__'+m+'-*.log'))] for m in modes}

for mode,rows in allr.items():
 assert len(rows)==8
 keys='ms ids A55_exp NPU_exp a78 a78hits miss moe_hit miss_comp expert io_wait het_wait rest gb pf'.split()
 print(mode,' '.join('%s=%.4f'%(k,avg(rows,k)) for k in keys))
d=allr['v12_det']
pairs=list(zip(d[::2],d[1::2]))
assert all(a['prompt']==b['prompt'] for a,b in pairs)
print('Fast repeat body matches',sum(a['body']==b['body'] for a,b in pairs),'/ 4, det_merge',set(r['det_merge'] for r in d))
print('Fast dense+head', sorted(round(r['dh'],1) for r in d))
print('Mean / worst task / worst run ms gap to 3',*[round(x-1000/3,3) for x in
 (avg(d,'ms'),max(avg(p,'ms') for p in pairs),max(x['ms'] for x in d))])
profile=(R/'v12-sec4-bc/expc_fast_en.log').read_text()
qt={int(i):list(map(int,x.split('/'))) for i,x in re.findall(r'L(\d+) q=([0-9/]+)',profile)}
assert set(qt)==set(range(40)) and all(len(q)==3 for q in qt.values())
for kind in [29,16,17]:
 fraction=sum(avg(d,'L'+str(i))*q.count(kind) for i,q in qt.items())/(3*sum(avg(d,'L'+str(i)) for i in qt))
 print('qtype',kind,'routed MAC share %.3f%%'%(100*fraction))
 if kind==29: print('IQ1 time reduction needed IF wall share = MAC share: %.3f%%'%(100*(avg(d,'ms')-1000/3)/(fraction*avg(d,'expert'))))
print('Zero wait tok/s',1000/(avg(d,'rest')+avg(d,'expert')))
for t in [3,3.5,4,5]:
 budget=1000/t-avg(d,'rest')
 print('target %.1f | available %.3f ms | no-wait expert speedup %.3fx | per routed expert %.4f ms | GB/s stage %.3f full %.3f'%
       (t,budget,avg(d,'expert')/budget,budget/avg(d,'ids'),avg(d,'gb')*1000/budget,avg(d,'gb')*t))
b=nll('k6')
assert len(b)==600
outliers={('code',195,394),('code',108,26411)}
for m in ['dyn070','v12_det','v12_cold4']:
 y=nll(m)
 assert b.keys()==y.keys() and outliers<=b.keys()
 def pct(keys):
  keys=list(keys)
  return 100*(sum(y[i] for i in keys)/sum(b[i] for i in keys)-1)
 print(m,'paired dNLL%', {k:round(pct(i for i in b if k=='all' or i[0]==k),3) for k in ['all','en','zh','num','code']},
       'no code %.3f, excluding two influential targets %.3f'%(pct(i for i in b if i[0]!='code'),pct(b.keys()-outliers)))
 if m=='v12_det':
  delta=sum(y[i]-b[i] for i in b if i[0]=='code')
  print('code total dNLL',delta,'two tokens',[(i,y[i]-b[i]) for i in sorted(outliers)],'share',sum(y[i]-b[i] for i in outliers)/delta)

