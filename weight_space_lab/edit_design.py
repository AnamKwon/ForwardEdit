"""Measurements that help an LLM editor design an edit: WHAT failure mechanism to target, WHEN (at which token
positions) the model makes the decision that goes wrong, and whether a contrast direction is reliable.

All functions are CPU statistics over saved generations and saved observations. None of them selects, fits or
writes a weight; they never run the model.

- failure_anatomy: outcome broken down by caller-named failure features (ceilings, paired splits, resample null).
- probe_trace: per item, where the probability of a probed action token rose ("near misses") before it was taken.
- direction_stats: reliability of a mean-difference direction between two groups of states.
"""
from __future__ import annotations

import math
import re

import numpy as np

MAX_PATTERN = 300
MAX_SCAN_CHARS = 200_000


def repetitive(ids, n=16, k=3):
    """True when some n-token span occurs k or more times (degenerate looping)."""
    ids = list(ids or [])
    if len(ids) < n * k:
        return False
    seen = {}
    for i in range(0, len(ids) - n + 1):
        key = tuple(ids[i:i + n])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= k:
            return True
    return False


def _compile(pattern):
    if not isinstance(pattern, str) or not 0 < len(pattern) <= MAX_PATTERN:
        raise ValueError(f'regex: a string of 1..{MAX_PATTERN} characters')
    try:
        import regex as _regex  # optional; supports a timeout against catastrophic backtracking
        compiled = _regex.compile(pattern)
        return lambda t: compiled.finditer(t[:MAX_SCAN_CHARS], timeout=2.0)
    except ImportError:
        compiled = re.compile(pattern)
        return lambda t: compiled.finditer(t[:MAX_SCAN_CHARS])


BUILTINS = {
    '@cut': lambda r: r.get('finish_reason') == 'max_new_tokens',
    '@repetitive': lambda r: repetitive(r.get('continuation_ids') or []),
    '@unparsed': lambda r: r.get('grade') is None,
}


def feature_tests(features, tail_chars=3000):
    """features = {name: regex | {regex, where: anywhere|head|tail|answer, min_count} | '@cut' | '@repetitive' | '@unparsed'}."""
    if not isinstance(features, dict) or not 1 <= len(features) <= 16:
        raise ValueError('features: {name: regex | {regex, where, min_count} | "@cut"|"@repetitive"|"@unparsed"}, 1..16 entries')
    tail_chars = max(100, min(20000, int(tail_chars)))
    tests = {}
    for name, f in features.items():
        if isinstance(f, str) and f in BUILTINS:
            tests[name] = BUILTINS[f]
            continue
        if isinstance(f, str):
            f = {'regex': f}
        if not isinstance(f, dict) or not isinstance(f.get('regex'), str):
            raise ValueError(f'feature {name}: regex string or {{regex, where, min_count}}')
        where, k = f.get('where', 'anywhere'), int(f.get('min_count', 1))
        if where not in ('anywhere', 'head', 'tail', 'answer') or not 1 <= k <= 1000:
            raise ValueError(f'feature {name}: where anywhere|head|tail|answer, min_count 1..1000')
        finder = _compile(f['regex'])

        def part(t, where=where):
            if where == 'head':
                return t[:tail_chars]
            if where == 'tail':
                return t[-tail_chars:]
            if where == 'answer':
                return t.rsplit('</think>', 1)[1] if '</think>' in t else ''
            return t

        def test(r, finder=finder, part=part, k=k):
            hits = 0
            for _ in finder(part(r.get('text') or '')):
                hits += 1
                if hits >= k:
                    return True
            return False
        tests[name] = test
    return tests


def _ok(r):
    return r.get('grade') is True


def _paired(rows_a, rows_b, keys):
    if not keys:
        return None
    d = [int(_ok(rows_b[k])) - int(_ok(rows_a[k])) for k in keys]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1)) if len(d) > 1 else 0.
    return {'items': len(keys), 'paired_change_points': round(100 * m, 1), 'se': round(100 * sd / math.sqrt(len(keys)), 1),
            'fixed': sum(x > 0 for x in d), 'broken': sum(x < 0 for x in d)}


def failure_anatomy(sides, features, tail_chars=3000, null_rows=None):
    """sides: {'original': {key: row}} (one side) or {'original': ..., 'edited': ...} (paired). Rows carry text, grade,
    finish_reason and optionally continuation_ids. null_rows: rows of a repeat run of the UNEDITED model on the same keys."""
    tests = feature_tests(features, tail_chars)
    names = list(sides)
    keys = sorted(set.intersection(*[set(v) for v in sides.values()]))
    if not keys:
        raise ValueError('no items')
    n = len(keys)
    if len(names) == 1:
        g = sides[names[0]]
        wrong = [k for k in keys if not _ok(g[k])]
        F = {nm: {k for k in keys if t(g[k])} for nm, t in tests.items()}
        out = {}
        for nm, S in F.items():
            a = [_ok(g[k]) for k in keys if k in S]
            b = [_ok(g[k]) for k in keys if k not in S]
            pa = sum(a) / len(a) if a else None
            pb = sum(b) / len(b) if b else None
            se = math.sqrt(pa * (1 - pa) / len(a) + pb * (1 - pb) / len(b)) if a and b else None
            out[nm] = {'items_with': len(a), 'acc_with': round(pa, 3) if a else None, 'acc_without': round(pb, 3) if b else None,
                       'risk_difference': round(pb - pa, 3) if a and b else None, 'se': round(se, 3) if se is not None else None,
                       'share_of_wrong': round(sum(1 for k in wrong if k in S) / max(1, len(wrong)), 3),
                       'ceiling_points': round(100 * len(a) * max(0, pb - pa) / n, 1) if a and b else None}
        co = {f'{x}&{y}': sum(1 for k in wrong if k in F[x] and k in F[y]) for i, x in enumerate(F) for y in list(F)[i + 1:]}
        return {'which': names[0], 'items': n, 'accuracy': round(sum(_ok(g[k]) for k in keys) / n, 3), 'wrong': len(wrong),
                'features': out, 'wrong_cooccurrence': co,
                'wrong_with_no_feature': sum(1 for k in wrong if not any(k in S for S in F.values())),
                'note': 'ceiling_points is an upper bound, not a prediction: items with a feature may be harder for other reasons'}
    o, e = sides['original'], sides['edited']
    out = {}
    for nm, t in tests.items():
        fo = {k for k in keys if t(o[k])}
        fe = {k for k in keys if t(e[k])}
        out[nm] = {'prevalence_original': len(fo), 'prevalence_edited': len(fe), 'lost_feature': len(fo - fe), 'gained_feature': len(fe - fo),
                   'inside_items_with_feature_in_original': _paired(o, e, sorted(fo)),
                   'inside_items_without': _paired(o, e, sorted(set(keys) - fo)),
                   'broken_items_with_feature_in_edited': sum(1 for k in keys if _ok(o[k]) and not _ok(e[k]) and k in fe)}
        if null_rows is not None:
            nk = [k for k in keys if k in null_rows]
            w_, wo = [k for k in nk if k in fo], [k for k in nk if k not in fo]
            nw, nwo = _paired(o, null_rows, w_), _paired(o, null_rows, wo)
            ew, ewo = _paired(o, e, w_), _paired(o, e, wo)
            nprev = sum(1 for k in nk if t(null_rows[k]))
            out[nm]['null_resample'] = {'inside_with': nw, 'inside_without': nwo, 'null_prevalence': nprev}
            out[nm]['excess_over_null'] = {
                'inside_with': round(ew['paired_change_points'] - nw['paired_change_points'], 1) if ew and nw else None,
                'inside_without': round(ewo['paired_change_points'] - nwo['paired_change_points'], 1) if ewo and nwo else None,
                'prevalence': sum(1 for k in nk if k in fe) - nprev}
    d = [int(_ok(e[k])) - int(_ok(o[k])) for k in keys]
    return {'which': 'both', 'items': n, 'paired_change_points': round(100 * sum(d) / n, 1), 'features': out,
            'note': ('a mechanism edit should shrink its feature (lost >> gained) and gain inside the items that had it. Splits by a '
                     'feature tied to the original outcome (@cut implies wrong) are biased by regression to the mean: read '
                     'excess_over_null from a repeat run of the unedited model')}


def probe_trace(probes, tokens, token_id, threshold=0.1, peaks=3, decode=None, context_tokens=12, outcomes=None, limit=40):
    """probes: {id: log p(probe token) per position, shape [T]}; tokens: {id: full token ids, length >= T+1}.
    Position p is the state that predicts token p+1. For each item: the first position where the token was actually
    written (took_at), and before it the positions where its probability exceeded threshold (near misses)."""
    if not 0 < threshold < 1 or not 1 <= peaks <= 8 or not 2 <= context_tokens <= 64 or not 1 <= limit <= 200:
        raise ValueError('0<threshold<1, peaks 1..8, context_tokens 2..64, limit 1..200')
    lt = math.log(threshold)
    rows, classes, positions = [], {}, {}
    for i in sorted(probes):
        lp = np.asarray(probes[i], dtype=np.float64).reshape(-1)
        t = np.asarray(tokens[i], dtype=np.int64) if i in tokens else None
        took = None
        if t is not None:
            hit = np.nonzero(t[1:len(lp) + 1] == token_id)[0]
            took = int(hit[0]) if len(hit) else None
        region = lp[:took] if took is not None else lp
        near = np.nonzero(region > lt)[0]
        pk = []
        for p in np.argsort(-region, kind='stable'):
            if region[p] <= lt or len(pk) >= peaks:
                break
            if all(abs(int(p) - q) >= 32 for q in pk):
                pk.append(int(p))
        cls = ('took_clean' if len(near) == 0 else 'took_after_near_miss') if took is not None else \
              ('near_miss_never_took' if len(near) else 'never_close')
        group = (outcomes or {}).get(i, 'all')
        classes.setdefault(group, {}).setdefault(cls, 0)
        classes[group][cls] += 1
        if pk:
            positions[i] = pk
        if len(rows) < limit:
            ctx = []
            if t is not None and decode is not None:
                for p in pk[:2]:
                    ctx.append({'position': p, 'p': round(float(np.exp(lp[p])), 4),
                                'before': decode(t[max(0, p - context_tokens + 1):p + 1].tolist()),
                                'instead': decode(t[p + 1:p + 1 + context_tokens // 2].tolist())})
            rows.append({'id': i, 'class': cls, **({'outcome': outcomes[i]} if outcomes and i in outcomes else {}),
                         'length': int(len(lp)), 'took_at': took, 'near_misses': int(len(near)),
                         'first_near_miss': int(near[0]) if len(near) else None,
                         'peak_p': round(float(np.exp(region.max())), 4) if len(region) else None, 'peaks': pk, 'at_peaks': ctx})
    return {'threshold': threshold, 'items': len(probes), 'classes': classes, 'rows': rows, 'positions': dict(list(positions.items())[:200]),
            'note': ('near_miss_never_took: a decision exists and an edit can tip it at those positions; never_close: the decision '
                     'is never reached, so raising the action token cannot fix the item (the cause is upstream)')}


def direction_stats(A, B, seed=0):
    """Reliability of d = mean(A) - mean(B) for groups of states [items, features] (3-D inputs are averaged over axis 1)."""
    A, B = [(np.asarray(x).mean(axis=1) if np.asarray(x).ndim == 3 else np.asarray(x)).astype(np.float64) for x in (A, B)]
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError('direction_stats inputs must be [items, features] with equal feature width')
    if min(len(A), len(B)) < 8:
        raise ValueError('direction_stats needs at least 8 items per group')
    rng = np.random.default_rng(int(seed))
    d = A.mean(0) - B.mean(0)
    nd = float(np.linalg.norm(d))

    def cos(u, v):
        return float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    sh = []
    for _ in range(20):
        ia, ib = rng.permutation(len(A)), rng.permutation(len(B))
        ha, hb = len(A) // 2, len(B) // 2
        sh.append(cos(A[ia[:ha]].mean(0) - B[ib[:hb]].mean(0), A[ia[ha:]].mean(0) - B[ib[hb:]].mean(0)))
    X = np.concatenate([A, B])
    nul = []
    for _ in range(200):
        ix = rng.permutation(len(X))
        nul.append(float(np.linalg.norm(X[ix[:len(A)]].mean(0) - X[ix[len(A):]].mean(0))))
    null95 = float(np.quantile(nul, .95))
    ia, ib = rng.permutation(len(A)), rng.permutation(len(B))
    ha, hb = len(A) // 2, len(B) // 2
    dh = A[ia[:ha]].mean(0) - B[ib[:hb]].mean(0)
    u = dh / max(np.linalg.norm(dh), 1e-12)
    pa, pb = A[ia[ha:]] @ u, B[ib[hb:]] @ u
    dprime = float((pa.mean() - pb.mean()) / max(np.sqrt((pa.var(ddof=1) + pb.var(ddof=1)) / 2), 1e-12))
    share = d * d / max(nd * nd, 1e-24)
    top = np.argsort(-share)[:5]
    Xc = np.concatenate([A - A.mean(0), B - B.mean(0)])
    pc = np.linalg.svd(Xc[:min(len(Xc), 512)], full_matrices=False)[2][0]
    sh_m = float(np.mean(sh))
    warn = []
    if sh_m < 0.8:
        warn.append(f'split-half cosine {sh_m:.2f} < 0.8: the direction is noisy; more items or a narrower contrast')
    if nd < 1.5 * null95:
        warn.append(f'|d| {nd:.3g} < 1.5x the label-permutation 95th percentile {null95:.3g}: weak against chance')
    if float(share[top[0]]) > 0.25:
        warn.append(f'feature {int(top[0])} carries {float(share[top[0]]):.0%} of |d|^2: check for an outlier dimension')
    if abs(cos(d, pc)) > 0.5:
        warn.append(f'|cos(d, top within-group PC)| = {abs(cos(d, pc)):.2f}: d lies along the largest nuisance variation')
    if dprime < 0.5:
        warn.append(f'held-out projection effect size {dprime:.2f} < 0.5: the groups overlap heavily along d')
    return d, {'items': [int(len(A)), int(len(B))], 'norm_d': nd, 'split_half_cos_mean': sh_m, 'split_half_cos_min': float(np.min(sh)),
               'perm_null_norm_95': null95, 'norm_over_null95': nd / max(null95, 1e-12), 'heldout_dprime': dprime,
               'top_features': [[int(i), float(share[i])] for i in top], 'cos_with_top_within_pc': cos(d, pc),
               'cos_with_mean_state': cos(d, X.mean(0)), 'warnings': warn or ['none']}
