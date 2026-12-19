"""Small, dependency-free projection shared by the web service and download."""
import math

RULE = 'base_ctx50_fixed_windows_v1'
MODEL = 'NetBCE_CTX50_base_20261106'


def validate(refs):
    if set(refs) != {str(i) for i in range(5, 24)}:
        raise ValueError('Missing or unexpected reference length')
    for k, ref in refs.items():
        if ref['length'] != int(k) or not 0 <= ref['mid'] < ref['high'] <= 1:
            raise ValueError('Invalid reference for length ' + k)
    return refs


def offsets(size, width, cap):
    last = size - width
    if last < 0 or cap < 2:
        raise ValueError('Invalid scan range or window limit.')
    if last < cap:
        return list(range(last + 1))
    n = cap - 1
    return [(i * last + n // 2) // n for i in range(cap)]


def project(part, refs):
    """Rebuild display fields on an expanded copy, never the stored job."""
    if part.get('candidateRule') != RULE or part.get('modelVersion', MODEL) != MODEL:
        return False
    rows = part.get('windows', [])
    if not rows:
        return False
    width = (part.get('windowLengths') or [rows[0]['end'] - rows[0]['start'] + 1])[0]
    ref = refs[str(width)]
    whole = (part.get('mode') == 'peptide' or part.get('positionScoreMethod') == 'whole_peptide_score'
             or (len(rows) == 1 and width == len(part.get('sequence', ''))))
    eligible = []
    for row in rows:
        if row['end'] - row['start'] + 1 != width or not math.isfinite(row['score']):
            raise ValueError('Invalid saved fixed-window result')
        row['passes'] = not whole and row['score'] >= ref['mid']
        if row['passes']:
            eligible.append(row)
    selected = []
    occupied = set()
    disjoint = 0
    for w in sorted(eligible, key=lambda x: (-x['score'], x['start'], x['end'])):
        interval = range(w['start'], w['end'] + 1)
        free = occupied.isdisjoint(interval)
        if free:
            occupied.update(interval)
            disjoint += 1
        elif part.get('nonOverlappingOnly', True):
            continue
        cid = f'BCE{len(selected)+1:03d}'
        tier = 'High' if w['score'] >= ref['high'] else 'Mid'
        selected.append(dict(w, id=cid, groupId=cid, tier=tier, supportBand=tier,
                             groupMembers=[], groupCount=1, highCores=[], bandApplicable=True,
                             candidateRule=RULE, scoreKind='ctx50_core_window_score', nonOverlapping=free))
    cutoff = None if whole else ref['mid']
    part.update(candidates=selected, regions=selected, representatives=selected,
                candidateLengths=[width] if selected else [], windowLengths=[width],
                regionSummary={'count': len(selected)}, qualifiedWindowCount=None if whole else len(eligible),
                nonOverlappingCount=disjoint, threshold=cutoff, mediumThreshold=cutoff,
                highThreshold=None if whole else ref['high'], thresholdsApplied=not whole,
                thresholdStatus='whole_peptide' if whole else 'training_reference',
                trainingReference=None if whole else ref, midBand='Mid')
    if 'allWindows' in part:
        part['allWindows'] = rows
    for k in ('previewLimit', 'candidateWindowIndices', 'presentation'):
        part.pop(k, None)
    return True
