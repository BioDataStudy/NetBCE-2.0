"""Format a completed scan with the same display rules as the web report."""
import argparse
import json
from pathlib import Path
from reference_bands import project, validate, RULE, MODEL


def results(source, keep_overlap=False):
    import hashlib
    blob = Path(__file__).with_name('references.json').read_bytes()
    if hashlib.sha256(blob).hexdigest() != 'a6d99e8d22fa3874e87f1531f37b3a63c06dee7c5c778460d43bbf90650c1ea6':
        raise ValueError('Unexpected training references')
    policy = json.loads(blob)
    refs = validate(policy['trainingReferences'])
    if source.get('mode') != 'scan':
        raise ValueError('Expected scan output')
    out = []
    for profile in source['position_summaries']:
        name = profile['id']
        rows = []
        for w in source['windows']:
            if w['id'] == name:
                rows.append(dict(start=w['start'], end=w['end'], sequence=w['sequence'],
                                 score=w['ensemble_score'], length=w['end']-w['start']+1))
        if not rows:
            raise ValueError('Missing scan windows')
        width = rows[0]['length']
        whole = len(rows) == 1 and len(profile['maximum']) == width
        part = dict(candidateRule=RULE, modelVersion=MODEL, mode='peptide' if whole else 'scan',
                    windows=rows, nonOverlappingOnly=not keep_overlap)
        project(part, refs)
        out.append(dict(id=name, windowLength=width, version=policy['version'],
                        nonOverlappingOnly=not keep_overlap, trainingReference=part['trainingReference'],
                        candidates=part['candidates'], wholePeptideScore=rows[0]['score'] if whole else None))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--keep-overlap', action='store_true')
    args = parser.parse_args()
    data = results(json.loads(args.scan.read_bytes()), args.keep_overlap)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
