"""Check Linux against the independent macOS run, then verify aggregate claims."""
import csv
import json
import hashlib
from pathlib import Path

root=Path(__file__).resolve().parents[1]
path=root/'results/solution_study'

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def frames(p):
    rows=read(p/'frames.csv')
    fs={(r['channel'],r['snr'],r['seed'],r['frame']):r for r in rows}
    check(len(fs)==len(rows)==1500,'Duplicate or missing frame')
    meta=json.loads((p/'run.json').read_text())
    for name,sha in meta['source_sha256'].items():
        check(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name)
    return fs

a,b=frames(path),frames(path/'mac')
check(a.keys()==b.keys(),'Unpaired runs')
float_fields=['clip_f','pgd_f','ref_f','pgd_phi','robust_phi','max_cost_error','max_violation',
              'max_gap','max_mapping','max_distance']
for key,r in a.items():
    for k in r.keys()-set(float_fields):
        check(r[k]==b[key][k],(key,k))
    check(int(r['clip_errors'])-int(r['pgd_errors'])==int(r['rescued'])-int(r['introduced']),key)
    check(float(r['max_mapping'])<=1e-5 and float(r['max_violation'])<=1e-12,key)
    check(float(r['max_cost_error'])<2e-8 and int(r['sign_mismatches'])==0,key)
s=read(path/'summary.csv')
check(len(s)==len({(r['channel'],r['snr']) for r in s})==15,'Condition count')
for row in s:
    rows=[r for key,r in a.items() if key[:2]==(row['channel'],row['snr'])]
    check(len(rows)==100,'Frame count')
    for k in ('certified','sign_mismatches','rescued','introduced','strict_gain','ridge_outside',
              'pgd_errors','clip_errors','ref_errors','ml_errors','robust_errors'):
        check(sum(int(r[k]) for r in rows)==int(row[k]),k)
    for k in float_fields:
        values=[float(r[k]) for r in rows]
        v=max(values) if k.startswith('max_') else sum(values)/len(rows)
        check(abs(v-float(row[k]))<1e-10,k)
print('Matched per-frame counts across Linux and macOS:',len(a),'frames')
print('Worst absolute difference in frame mean PGD cost:',max(abs(float(a[k]['pgd_f'])-float(b[k]['pgd_f'])) for k in a))
print('Certified signs:',sum(int(r['certified']) for r in s),'of',len(a)*768)
print('KKT sign disagreements:',sum(int(r['sign_mismatches']) for r in s))
