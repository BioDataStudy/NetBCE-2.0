"""Reproduce website bands from previously scored regions. No model imports."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import hashlib
blob=(ROOT/'website_policy.json').read_bytes()
if hashlib.sha256(blob).hexdigest()!='3911826067170c559e82795afdc4a1453bb5412dfb0ea37b0553c1670ceef855':
    raise ValueError('Unexpected structure website policy')
POLICY=json.loads(blob)
BANDS = POLICY['bands']
if not 0 <= BANDS['candidate'] == BANDS['medium'] < BANDS['high'] <= 1:
    raise ValueError('Inconsistent structure policy')

def representative_groups(rows):
    """Keep the highest original scores first, with no shared residue per chain.

    Suppressed windows remain in raw window exports and group metadata; they
    are not separate displayed candidates and do not alter position means.
    """
    groups=[]
    for w in sorted(rows,key=lambda w:(-float(w['score']),-(w['end']-w['start']+1),w['start'],w['end'])):
        anchor=next((g for g in groups if max(g['start'],w['start'])<=min(g['end'],w['end'])),None)
        member=dict(start=w['start'],end=w['end'],sequence=w['sequence'],score=w['score'])
        if anchor is None:groups.append(dict(w,groupId='REG'+str(len(groups)+1).zfill(3),groupMembers=[member],groupCount=1))
        else:anchor['groupMembers'].append(member);anchor['groupCount']+=1
    return groups

def band(score):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid score')
    if score >= BANDS['high']:
        return 'High'
    return 'Mid' if score >= BANDS['medium'] else 'Below cutoff'


def summarize(rows):
    """Input rows use one-based inclusive coordinates as in a web report."""
    chains = {}
    seen = set()
    for r in rows:
        key = (r['chain'], r['start'], r['end'])
        if not key[0] or key[1] < 1 or key[2] < key[1] or key in seen:
            raise ValueError('Missing chain, invalid or duplicate interval')
        seen.add(key)
        group = chains.setdefault(r['chain'], {'candidates': [], 'windows': [], 'excluded': 0})
        score = float(r['score'])
        tier = band(score)
        if r['end'] - r['start'] + 1 not in POLICY['windowLengths']:
            group['excluded'] += 1
            continue
        group['windows'].append(dict(r, score=score, tier=tier, sequence=r.get('sequence','')))
    for group in chains.values():
        passing = [w for w in group['windows'] if w['score'] >= BANDS['candidate']]
        group['candidates'] = representative_groups(passing)
    return {'policy': POLICY, 'chains': chains}


def read_tables(regions, scores):
    def read_rows(f):
        with f.open(encoding='utf-8-sig',newline='') as stream:
            table = list(csv.DictReader(stream,delimiter='\t'))
        by_id = {x['id']: x for x in table}
        if not by_id or not all(by_id) or len(table) != len(by_id):
            raise ValueError('Missing or duplicate region IDs')
        return by_id
    inputs, outputs = read_rows(regions), read_rows(scores)
    if inputs.keys() != outputs.keys():
        raise ValueError('Mismatched region IDs')
    for name, row in inputs.items():
        start,end = int(row['start']),int(row['end'])
        result = outputs[name]
        if end-start != int(result['length']):
            raise ValueError('Inconsistent interval length')
        yield dict(id=name,chain=row['chain'],start=start+1,end=end,
                   sequence=row.get('sequence',''),score=float(result['ensemble_score']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('regions',type=Path,help='Regions table with id, chain, start, end (zero-based, end excluded)')
    parser.add_argument('scores',type=Path,help='Unrounded TSV from predict_regions.py')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    data=summarize(read_tables(args.regions,args.scores))
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
