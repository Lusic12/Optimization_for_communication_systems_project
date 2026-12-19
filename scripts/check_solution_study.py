"""Verify the archived Linux solution study and its aggregate claims."""
import csv
import json
import hashlib
from itertools import product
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
    check(meta['platform'].startswith('Linux'),'Expected the archived Linux run')
    expected=set(product(meta['channels'],map(str,meta['snr_db']),
                         map(str,meta['seeds']),map(str,range(meta['frames_per_seed']))))
    check(fs.keys()==expected,'Unexpected condition, seed or frame')
    for name,sha in meta['source_sha256'].items():
        check(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name)
    return fs

a=frames(path)
float_fields=['clip_f','pgd_f','ref_f','pgd_phi','robust_phi','max_cost_error','max_violation',
              'max_gap','max_mapping','max_distance']
for key,r in a.items():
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
print('Verified archived Linux solution study:',len(a),'frames across',len(s),'conditions')
print('Certified signs:',sum(int(r['certified']) for r in s),'of',len(a)*768)
print('KKT sign disagreements:',sum(int(r['sign_mismatches']) for r in s))
