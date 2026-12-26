"""Edit-design measurements: WHAT fails (failure_anatomy), WHEN the decision is made (token_probe + probe_trace),
and whether a contrast direction is reliable (direction_stats). CPU statistics only; no fitting."""
import asyncio, hashlib, json
import numpy as np
import pytest
from weight_space_lab import edit_design as ed


def _call(app, name, args):
    r = asyncio.run(app.call_tool(name, args))
    if hasattr(r, 'content'):
        return getattr(r, 'structured_content', None) or json.loads(r.content[0].text)
    return json.loads(r[0].text)


def _row(text, grade, finish='stop'):
    return {'text': text, 'grade': grade, 'finish_reason': finish}


def test_failure_anatomy_ceiling_and_null_split():
    o = {('a', 0): _row('loop loop loop', False, 'max_new_tokens'), ('b', 0): _row('done', True),
         ('c', 0): _row('loop loop', False, 'max_new_tokens'), ('d', 0): _row('done', True)}
    one = ed.failure_anatomy({'original': o}, {'cut': '@cut', 'loops': {'regex': 'loop', 'min_count': 3}})
    assert one['features']['cut']['items_with'] == 2 and one['features']['cut']['ceiling_points'] == 50.0
    assert one['features']['loops']['items_with'] == 1 and one['wrong'] == 2
    e = {('a', 0): _row('done', True), ('b', 0): _row('done', True), ('c', 0): _row('loop', False, 'max_new_tokens'), ('d', 0): _row('x', False)}
    null = {('a', 0): _row('done', True), ('b', 0): _row('x', False), ('c', 0): _row('loop', False, 'max_new_tokens'), ('d', 0): _row('done', True)}
    both = ed.failure_anatomy({'original': o, 'edited': e}, {'cut': '@cut'}, null_rows=null)['features']['cut']
    assert both['lost_feature'] == 1 and both['inside_items_with_feature_in_original']['fixed'] == 1
    # resampling alone fixes 1 of 2 cut items and breaks 1 of 2 finished items: the edit's split equals the null here
    assert both['excess_over_null'] == {'inside_with': 0.0, 'inside_without': 0.0, 'prevalence': 0}
    with pytest.raises(ValueError):
        ed.failure_anatomy({'original': o}, {'bad': {'regex': 'x', 'where': 'middle'}})


def test_probe_trace_classes_and_positions():
    probes = {'took': np.log(np.array([.01, .5, .02, .9])), 'never': np.log(np.full(4, .001)), 'miss': np.log(np.array([.01, .3, .01, .01]))}
    tokens = {'took': [5, 1, 1, 1, 7], 'never': [5, 1, 1, 1, 1], 'miss': [5, 1, 1, 1, 1]}
    out = ed.probe_trace(probes, tokens, token_id=7, threshold=.1, decode=lambda ids: ' '.join(map(str, ids)))
    cls = {r['id']: r['class'] for r in out['rows']}
    assert cls == {'took': 'took_after_near_miss', 'never': 'never_close', 'miss': 'near_miss_never_took'}
    assert out['positions'] == {'took': [1], 'miss': [1]} and next(r for r in out['rows'] if r['id'] == 'took')['took_at'] == 3


def test_direction_stats_flags_noise_and_accepts_clear_contrast():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(40, 16)); B = rng.normal(size=(40, 16)); A[:, 3] += 3
    _, clear = ed.direction_stats(A, B)
    assert clear['warnings'] == ['none'] or all('carries' in w for w in clear['warnings'])
    _, noise = ed.direction_stats(rng.normal(size=(20, 16)), rng.normal(size=(20, 16)))
    assert any('split-half' in w or 'chance' in w for w in noise['warnings'])


def _probe_world(tmp_path, monkeypatch):
    from test_research import world
    c, models, tok = world(tmp_path, monkeypatch)
    class T(type(tok)):
        def encode(self, text, add_special_tokens=False):
            return {'X': [2]}.get(text, [1, 2, 1])
        def decode(self, tokens, **kw):
            return ' '.join(map(str, tokens))
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: T())


def test_token_probe_worker_and_probe_trace_tool(tmp_path, monkeypatch):
    from test_research import reserve, finish
    from weight_space_lab import research as r
    from weight_space_lab.standalone import Workspace, helpers
    _probe_world(tmp_path, monkeypatch)
    jid = reserve(tmp_path, monkeypatch, {'type': 'teacher_forced', 'model': 'original', 'split': 'discovery', 'ids': ['b'], 'n': 1, 'max_new_tokens': 4, 'observations': {'token_probe': ['X']}})
    res = finish(tmp_path, jid)
    a = next(a for a in res['artifacts'] if a['kind'] == 'token_probe')
    lp = np.load(tmp_path / a['path'])
    row0 = np.array([0., 0., 2., 0., 0.]); row1 = np.array([0., 2., 0., 0., 1.])
    np.testing.assert_allclose(lp[:, 0], [row0[2] - np.log(np.exp(row0).sum()), row1[2] - np.log(np.exp(row1).sum())], rtol=1e-5)
    out = _call(helpers(Workspace(tmp_path)), 'probe_trace', {'job_id': jid, 'threshold': 0.05})
    assert out['rows'][0]['took_at'] == 1 and out['positions'] == {'b': [0]}
    with pytest.raises(ValueError, match='token_probe'):
        r.validate_spec(tmp_path, r.config(tmp_path), {'type': 'generate', 'model': 'original', 'split': 'discovery', 'ids': ['b'], 'n': 1, 'max_new_tokens': 4, 'observations': {'token_probe': ['X']}})


def test_failure_anatomy_and_direction_stats_tools(tmp_path, monkeypatch):
    from test_research import world, reserve, finish, spec
    from weight_space_lab.standalone import Workspace, helpers
    world(tmp_path, monkeypatch)
    res = finish(tmp_path, reserve(tmp_path, monkeypatch, spec()))
    app = helpers(Workspace(tmp_path))
    out = _call(app, 'failure_anatomy', {'job_id': res['job_id'], 'features': {'boxed': r'\\boxed', 'cut': '@cut'}})
    assert out['items'] == 2 and out['features']['boxed']['items_with'] == 2
    d = tmp_path / 'exports'; d.mkdir()
    rng = np.random.default_rng(0); A = rng.normal(size=(12, 4)); A[:, 0] += 4
    np.save(d / 'a.npy', A); np.save(d / 'b.npy', rng.normal(size=(12, 4)))
    ref = lambda n: {'path': 'exports/' + n, 'sha256': hashlib.sha256((d / n).read_bytes()).hexdigest()}
    st = _call(app, 'direction_stats', {'group_a': ref('a.npy'), 'group_b': ref('b.npy'), 'output': 'analysis/d.npy'})
    assert st['items'] == [12, 12] and st['split_half_cos_mean'] > 0.8
