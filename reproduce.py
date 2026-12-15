#!/usr/bin/env python3
"""Inspect the released evidence, prepare pinned sources, and run one bounded job."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import statistics as st
import subprocess
import sys
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / '.build'


def read(name):
    p = ROOT / name
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == '.gz' else p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def equal(actual, expected, label='result'):
    """Compare the supplied expected subtree, including every numeric leaf."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            equal(actual[k], v, f'{label}/{k}')
    elif isinstance(expected, list):
        assert len(actual) == len(expected), label
        for i, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, f'{label}/{i}')
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8), (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def gm(xs):
    return math.exp(st.mean(math.log(x) for x in xs))


def cpu_token_cost(rows):
    out = {}
    eos = read('data/environment.json')['cpu']['eos']
    for arm in ['upstream_off', 'compatible_on']:
        selected = [r for r in rows if r['arm'] == arm]
        assert len(selected) == 240 and all(r['stopped_at_eos'] and r['token_ids'][-1] == eos for r in selected)
        counts = [len(r['token_ids']) for r in selected]
        assert all(n > 1 for n in counts)
        out[arm] = {
            'requests': len(selected), 'mask_calls': sum(counts), 'forward_calls': sum(n - 1 for n in counts),
            'median_mask_ms_per_generated_token_including_eos': st.median(r['mask_ns'] / n / 1e6 for r, n in zip(selected, counts)),
            'median_forward_ms_per_generated_token_including_eos': st.median(r['forward_ns'] / n / 1e6 for r, n in zip(selected, counts)),
            'median_forward_ms_per_forward_call': st.median(r['forward_ns'] / (n - 1) / 1e6 for r, n in zip(selected, counts)),
            'median_mask_share': st.median(r['mask_ns'] / r['total_ns'] for r in selected),
            'pooled_mask_share': sum(r['mask_ns'] for r in selected) / sum(r['total_ns'] for r in selected),
            'median_generated_tokens_including_eos': st.median(counts)}
    return out


def correctness_summary(measurements):
    component = measurements['checks']['components']
    tiny = measurements['checks']['small_vocabulary']
    assert len(component) == len({(r['engine'], r['tokenizer'], r['case']) for r in component}) == 144
    assert Counter((r['engine'], r['tokenizer']) for r in component) == {
        ('maskforge', 'qwen'): 36, ('maskforge', 'smollm2'): 36,
        ('oc', 'qwen'): 36, ('oc', 'smollm2'): 36}
    assert len(tiny) == 1 and all(r['status'] == 'PASS' for r in component + tiny)
    return {'component_instance_checks': len(component),
            'component_full_mask_comparisons': sum(r['full_mask_comparisons'] for r in component),
            'small_vocabulary_api_checks': sum(r['native_differential_checks'] for r in tiny),
            'small_vocabulary_cases': sum(r['cases'] for r in tiny)}


def interval(records, relation=False):
    """Stable cluster names and retained record order reproduce the stated estimators."""
    groups = defaultdict(list)
    for r in records:
        groups[r['cluster' if relation else 'repo']].append(math.log(r['speedup']))
    labels = sorted(groups)
    if relation:
        import numpy as np
        rng = np.random.default_rng(20271028)
        values = [math.exp(st.mean(x for i in rng.integers(0, len(labels), len(labels))
                                  for x in groups[labels[i]])) for _ in range(10000)]
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]
    rng = random.Random(20271027)
    values = sorted(math.exp(st.mean(x for key in rng.choices(labels, k=len(labels))
                                    for x in groups[key])) for _ in range(10000))
    return [values[249], values[9749]]


def paired(rows, mode_key='arm'):
    groups = defaultdict(dict)
    for r in rows:
        key = (r['case'], r['seed'])
        assert r[mode_key] not in groups[key], key
        groups[key][r[mode_key]] = r
    out = []
    for key, arms in groups.items():
        off, on = (0, 3) if mode_key == 'mode' else ('upstream_off', 'compatible_on')
        assert set(arms) == {off, on}, key
        a, b = arms[off], arms[on]
        tokens = 'tokens' if mode_key == 'mode' else 'token_ids'
        assert a[tokens] == b[tokens] and a['output'] == b['output'], key
        out.append((a, b))
    return out


def verify():
    manifest = read('MANIFEST.json')
    for name, digest in manifest['files'].items():
        assert sha(ROOT / name) == digest, name
    inputs = read('data/inputs.json.gz')
    vocabs = read('data/vocabularies.json.gz')
    m = read('data/measurements.json.gz')
    assert [len(inputs['components'][t]) for t in ['qwen', 'smollm2']] == [36, 36]
    for t, width in [('qwen', 151936), ('smollm2', 49152)]:
        assert vocabs[t]['width'] == width
        ids = [r[0] for r in vocabs[t]['tokens']]
        assert len(set(ids)) == len(ids) and all(0 <= i < width for i in ids)
    cpu = paired(m['generations']['cpu'])
    metal = []
    for config in ['metal_serial_B1', 'metal_overlap_B1', 'metal_overlap_B4']:
        rows = [r for c in m['generations']['metal'] if c['config'] == config for r in c['requests']]
        pp = paired(rows)
        assert len(pp) == 240
        metal.extend(pp)
    relations = paired(m['generations']['relations'], 'mode')
    assert (len(cpu), len(metal), len(relations)) == (240, 720, 65)
    # Re-score the serialized outputs, including incorrect task answers.
    tasks = {c['name']: c for c in inputs['requests']['cases']}
    rel = {c['name']: c for c in inputs['relation_cases']}
    for a, b in cpu + metal:
        value = json.loads(b['output'])
        assert isinstance(value, list) and len(value) == len(set(value))
        assert b['json_parse_ok'] and b['unique_items'] and b['stopped_at_eos']
        assert (value == tasks[b['case']]['expected_value_posthoc_only']) == b['expected_match']
        for key in ['json_parse_ok', 'unique_items', 'stopped_at_eos', 'expected_match']:
            assert a[key] == b[key]
    for a, b in relations:
        value = json.loads(b['output']); c = rel[b['case']]
        assert set(value) == set(c['value']) and b['eos'] and b['json_ok']
        valid = (isinstance(value['id'], str) and value['id'] == value['toolUseId']) if c['family'] == 'mcp_capture' else all(isinstance(v, str) and v in c['imports']['bom_refs'] for v in value.values())
        assert valid == b['semantic_valid'] and (value == c['value']) == b['expected_match']
        assert a['semantic_valid'] == b['semantic_valid'] and a['expected_match'] == b['expected_match']
    assert all(r['status'] == 'PASS' for rr in m['checks'].values() for r in rr)
    correctness = correctness_summary(m)
    equal(correctness, read('data/expected.json')['correctness'])
    return {'files': len(manifest['files']), 'paired_generations': 1025,
            'actual_generations': 2050, 'identical_token_ids_and_outputs': True,
            'correctness': correctness}


def results():
    m = read('data/measurements.json.gz'); expected = read('data/expected.json')
    out = {'component': {}, 'gpu_requests': {}, 'negative_controls': {'empty': {}, 'new': []}}
    for cell, records in m['components'].items():
        for r in records:
            arms = defaultdict(list)
            for sample in r['samples']:
                arms[sample['arm']].append(sample)
            assert all(len(v) == 10 and {s['round'] for s in v} == set(range(10)) for v in arms.values())
            med = {a: st.median(s['warm']['ns'] for s in rr) for a, rr in arms.items()}
            equal(med, r['median_ns'], cell + '/' + r['case'])
            controls = ['upstream_off', 'exact_trie'] if cell.endswith('/mf') else ['stock', 'cached_LCP', 'cached_branch_radix']
            native = controls[0]; best = min(controls, key=lambda a: med[a]); off, on = med[best], med['compatible_on']
            equal({'speedup': off / on, 'saving_ms': (off - on) / 1e6}, {k: r[k] for k in ['speedup', 'saving_ms']})
            if r['case'] == 'c08':
                out['negative_controls']['empty'][cell] = {'best_ordinary_arm': best, 'best_ordinary_ns': off,
                    'native_off_ns': med[native], 'on_ns': on, 'regression_pct_vs_best': (on / off - 1) * 100,
                    'regression_pct_vs_native': (on / med[native] - 1) * 100}
        primary = [r for r in records if not r['projection']]
        assert len(primary) == 24
        repos = defaultdict(lambda: [0, 0])
        for r in primary:
            repos[r['repo']][0] += r['median_ns'][r['best_ordinary_arm']]
            repos[r['repo']][1] += r['median_ns']['compatible_on']
        out['component'][cell] = {'geomean_speedup': gm(r['speedup'] for r in primary),
            'source_cluster_bootstrap_95ci': interval(primary), 'mean_saving_ms': st.mean(r['saving_ms'] for r in primary),
            'improved_repositories': sum(a > b for a, b in repos.values()), 'repositories': len(repos),
            'maximum_instance_latency_regression_pct': max((1 / r['speedup'] - 1) * 100 for r in primary)}
    def request_stats(rows):
        pairs = paired(rows); by_case = defaultdict(list)
        for a, b in pairs: by_case[a['case']].append((a, b))
        records = []
        for case, pp in sorted(by_case.items()):
            assert len(pp) == 10
            off, on = (st.median(r[i]['total_ns'] for r in pp) for i in [0, 1])
            records.append({'case': case, 'repo': pp[0][0]['repo'], 'speedup': off / on, 'saving_ms': (off - on) / 1e6})
        return records, pairs
    records, pairs = request_stats(m['generations']['cpu'])
    out['cpu_requests'] = {'geomean_speedup': gm(r['speedup'] for r in records), 'source_cluster_bootstrap_95ci': interval(records),
        'mean_saving_ms': st.mean(r['saving_ms'] for r in records), 'paired_generations': len(pairs), 'actual_generations': 2 * len(pairs),
        'eos_pairs': sum(b['stopped_at_eos'] for a, b in pairs), 'valid_unique_pairs': sum(b['json_parse_ok'] and b['unique_items'] for a, b in pairs),
        'strict_content_match_pairs': sum(b['expected_match'] for a, b in pairs),
        'full_mask_trace_comparisons': sum(r['full_mask_comparisons'] for r in m['checks']['cpu'])}
    for config in m['metal']:
        cohorts = [c for c in m['generations']['metal'] if c['config'] == config]
        records, pairs = request_stats([r for c in cohorts for r in c['requests']]); ci = interval(records)
        out['gpu_requests'][config] = {'geomean_request_speedup': gm(r['speedup'] for r in records), 'source_cluster_95ci': ci,
            'positive_latency_evidence': ci[0] > 1, 'mean_request_saving_ms': st.mean(r['saving_ms'] for r in records),
            'eos_pairs': sum(b['stopped_at_eos'] for a, b in pairs), 'valid_unique_pairs': sum(b['json_parse_ok'] and b['unique_items'] for a, b in pairs),
            'strict_content_pairs': sum(b['expected_match'] for a, b in pairs)}
        if config == 'metal_overlap_B4':
            groups = defaultdict(lambda: defaultdict(list))
            for c in cohorts: groups[c['selection']][c['arm']].append(c['cohort_total_ns'])
            ratios = [{'repo': k, 'speedup': st.median(v['upstream_off']) / st.median(v['compatible_on'])} for k, v in sorted(groups.items())]
            out['gpu_throughput'] = {'point': gm(r['speedup'] for r in ratios), 'ci': interval(ratios)}
    rel = m['relations']; component = []
    for r in rel['components']:
        rows = [s for s in rel['samples'] if (s['tokenizer'], s['case']) == (r['tokenizer'], r['case'])]
        warm = {a: st.median(s['warm']['ns'] for s in rows if s['arm'] == a) for a in ['stock', 'cached_LCP', 'cached_branch_radix', 'compatible_on']}
        first = {a: st.median(s['first']['ns'] for s in rows if s['arm'] == a) for a in warm}
        assert len(rows) == 40
        equal(warm, r['median_warm_ns']); equal(first, r['median_first_ns'])
        best = min(['stock', 'cached_LCP', 'cached_branch_radix'], key=warm.get)
        equal(warm[best] / warm['compatible_on'], r['speedup'])
        if r['case'] == 'control_numeric' and r['tokenizer'] == 'qwen': out['negative_controls']['new'].append(r)
    for tok in ['qwen', 'smollm2']:
        for family in ['mcp_capture', 'bom_import']:
            group = [r for r in rel['components'] if r['tokenizer'] == tok and r['family'] == family]
            component.append({'tokenizer': tok, 'family': family, 'records': len(group), 'geomean_speedup': gm(r['speedup'] for r in group),
                'geomean_vs_stock': gm(r['speedup_vs_stock'] for r in group), 'mean_saving_ms': st.mean(r['saving_ms'] for r in group),
                'improved_records': sum(r['speedup'] > 1 for r in group), 'max_latency_regression_pct': max((1 / r['speedup'] - 1) * 100 for r in group),
                'cluster_95ci': interval(group, True), 'clusters': len({r['cluster'] for r in group})})
    out['extension_component'] = component
    rp = paired(m['generations']['relations'], 'mode'); modeled = []
    for r in rel['model_cases']:
        pp = [(a, b) for a, b in rp if a['case'] == r['case']]; assert len(pp) == 5
        speed = gm(a['total_ns'] / b['total_ns'] for a, b in pp)
        equal(speed, r['speedup']); equal(st.mean((a['total_ns'] - b['total_ns']) / 1e6 for a, b in pp), r['mean_saving_ms'])
        modeled.append({**r, 'speedup': speed})
    out['extension_requests'] = []
    for family in ['mcp_capture', 'bom_import']:
        group = [r for r in modeled if r['family'] == family]; pp = [(a, b) for a, b in rp if a['family'] == family]
        out['extension_requests'].append({'family': family, 'cases': len(group), 'pairs': len(pp), 'actual_generations': len(pp) * 2,
            'geomean_request_speedup': gm(r['speedup'] for r in group), 'cluster_95ci': interval(group, True), 'clusters': len({r['cluster'] for r in group}),
            'mean_saving_ms': st.mean((a['total_ns'] - b['total_ns']) / 1e6 for a, b in pp), 'eos_pairs': sum(b['eos'] for a, b in pp),
            'semantic_valid_pairs': sum(b['semantic_valid'] for a, b in pp), 'strict_content_pairs': sum(b['expected_match'] for a, b in pp)})
    profiles = m['mechanism']['mechanism_cases']; out['mechanism'] = []
    for tok in ['qwen', 'smollm2']:
        for group in ['mcp_capture', 'bom_import', 'primary_uniqueItems']:
            rows = [r for r in profiles if r['tokenizer'] == tok and r['group'] == group]
            sums = {arm: sum((Counter(r['totals']) for r in rows if r['arm'] == arm), Counter()) for arm in ['cached_branch_radix', 'compatible_on']}
            on, radix = sums['compatible_on'], sums['cached_branch_radix']
            out['mechanism'].append({'tokenizer': tok, 'group': group, 'hit_masks': sum(r['certificate_hit_masks'] for r in rows if r['arm'] == 'compatible_on'),
                'mask_calls': sum(r['mask_calls'] for r in rows if r['arm'] == 'compatible_on'), 'value_certificate_fraction': on['value_certificate_hits'] / on['certificate_hits'],
                'value_write_reduction_vs_radix_pct': (1 - on['value_bytes_appended'] / radix['value_bytes_appended']) * 100,
                'pending_write_reduction_vs_radix_pct': (1 - on['pending_bytes_appended'] / radix['pending_bytes_appended']) * 100,
                'reserve_calls': on['reserve_calls'], 'reserve_capacity_growth_bytes': on['reserve_growth_bytes'], 'elided_value_candidate_bytes': on['value_elided_bytes']})
    grouped = defaultdict(dict)
    for r in profiles: grouped[(r['tokenizer'], r['case'])][r['arm']] = r['totals']['semantic_events']
    assert all(r['stock'] == r['compatible_on'] for r in grouped.values())
    out['semantic_event_equal_trajectories'] = len(grouped)
    out['specialization'] = []
    for family in ['mcp_capture', 'bom_import']:
        compile_ms, cross = [], []
        for r in m['specialization']:
            if r['family'] != family: continue
            rows = [s for s in rel['functional_samples'] if s['case'] == r['case']]; assert len(rows) == 10
            native, spec = r['native_medians_ns'], r['specialized_medians_ns']
            equal(spec, {'setup': st.median(s['compile_ns'] for s in rows), 'first': st.median(s['first']['ns'] for s in rows), 'warm': st.median(s['warm']['ns'] for s in rows)})
            def cost(d, n): return d['setup'] + d['first'] + (n - 1) * d['warm']
            crossover = next(n for n in range(1, 100001) if cost(spec, n) <= cost(native, n))
            equal(crossover, r['illustrative_reuse_crossover_requests'])
            for row in r['cost_estimates']:
                n = row['reuse_requests']; equal(cost(spec, n) / 1e6, row['specialized_component_ms']); equal(cost(native, n) / 1e6, row['compatible_component_ms'])
            compile_ms.append(spec['setup'] / 1e6); cross.append(crossover)
        out['specialization'].append({'family': family, 'specialized_compile_ms_range': [min(compile_ms), max(compile_ms)],
            'estimated_reuse_crossover_requests_range': [min(cross), max(cross)], 'scope': expected['specialization'][len(out['specialization'])]['scope']})
    out['capture_sdk'] = []
    for e in expected['capture_sdk']:
        group = [r for r in (rel['components'] if e['kind'] == 'component' else modeled) if r['family'] == 'mcp_capture'
                 and r['cluster'] == e['cluster'] and (e['kind'] != 'component' or r['tokenizer'] == e['tokenizer'])]
        out['capture_sdk'].append({**e, 'records': len(group), 'cases': [r['case'] for r in group], 'speedup': gm(r['speedup'] for r in group),
            'mean_saving_ms': st.mean(r['saving_ms' if e['kind'] == 'component' else 'mean_saving_ms'] for r in group)})
    shares = defaultdict(list); selections = None
    for round_ in range(5):
        arms = {r['mode']: r['states'] for r in m['state_cost'] if r['round'] == round_}
        assert set(arms) == {0, 2, 3} and all(len(a) == 298 for a in arms.values())
        sets = {mode: {s['step'] for s in rows if s['selected']} for mode, rows in arms.items()}
        assert [len(sets[k]) for k in [0, 2, 3]] == [0, 296, 222] and sets[3] < sets[2]
        if selections is None: selections = sets
        assert sets == selections
        for mode in [2, 3]: equal([(s['next_token'], s['mask_hash']) for s in arms[mode]], [(s['next_token'], s['mask_hash']) for s in arms[0]])
        extra = sets[2] - sets[3]; assert len(extra) == 74
        for mode, name in [(0, 'native_time_share'), (3, 'compatible_time_share')]:
            shares[name].append(sum(s['mask_ns'] for s in arms[mode] if s['step'] in extra) / sum(s['mask_ns'] for s in arms[mode]))
    out['state_cost'] = {k: {'median': st.median(v), 'min': min(v), 'max': max(v)} for k, v in shares.items()}
    model = read('data/environment.json')['model']
    out.update(all_pairs=1025, actual_generations=2050, model_sha256=model['model_sha256'], model_label=model['label'])
    out['cpu_token_cost'] = cpu_token_cost(m['generations']['cpu'])
    out['correctness'] = correctness_summary(m)
    equal(out, expected)
    print(json.dumps({'status': 'PASS', 'results': out}, indent=2))


def unpack_inputs():
    inputs, vocabs = read('data/inputs.json.gz'), read('data/vocabularies.json.gz')
    dest = BUILD / 'inputs'; dest.mkdir(parents=True, exist_ok=True)
    def write(name, value): (dest / name).write_text(json.dumps(value, separators=(',', ':')) + '\n')
    for tok, vocab in vocabs.items():
        write(f'vocab_{tok}.json', vocab)
        for family in ['components', 'relations']:
            write(f'{family}_{tok}.json', {**vocab, 'cases': inputs[family][tok]})
    write('requests.json', inputs['requests']); write('metal_requests.json', inputs['metal'])
    write('relations_corpus.json', {'cases': inputs['relation_cases']}); write('relations_prompts.json', inputs['relation_prompts'])


def prepare():
    verify(); unpack_inputs()
    for item in read('data/environment.json')['engines']:
        target = BUILD / 'engines' / item['name']
        if all((target / f).exists() and sha(target / f) == digest for f, digest in item['patched_files_sha256'].items()):
            continue
        archive = BUILD / 'archives' / (item['name'] + '.tar.gz'); archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            raw = urllib.request.urlopen(item['url'], timeout=35).read()
            assert hashlib.sha256(raw).hexdigest() == item['archive_sha256']
            archive.write_bytes(raw)
        assert sha(archive) == item['archive_sha256']
        if target.exists(): shutil.rmtree(target)
        target.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive.read_bytes()), mode='r:gz') as tar:
            for entry in tar:
                parts = Path(entry.name).parts[1:]
                if not parts or not entry.isfile(): continue
                assert '..' not in parts and not Path(*parts).is_absolute(), entry.name
                p = target.joinpath(*parts); p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(tar.extractfile(entry).read())
        subprocess.run(['patch', '--batch', '-p1', '-i', str(ROOT / 'code' / (item['name'] + '.patch'))], cwd=target, check=True, stdout=subprocess.DEVNULL)
        for f, digest in item['patched_files_sha256'].items(): assert sha(target / f) == digest, f
    print('Pinned sources and inputs prepared in .build/.')


def bounded(command, env=None, timeout=106):
    """One process group; terminate only this job on a declared resource boundary."""
    import psutil
    p = subprocess.Popen([str(x) for x in command], cwd=ROOT, env=env, start_new_session=True)
    start = time.monotonic()
    try:
        while p.poll() is None:
            if timeout is not None:
                assert time.monotonic() - start < timeout, f'{timeout}-second stage limit; split the job into smaller stages'
            try:
                process = psutil.Process(p.pid); own = [process] + process.children(recursive=True)
                rss = 0
                for child in own:
                    try: rss += child.memory_info().rss
                    except psutil.NoSuchProcess: pass
                assert rss < 12 * 1024 ** 3, '12-GiB own-process-tree RSS limit'
            except psutil.NoSuchProcess: pass
            if sys.platform == 'darwin':
                pressure = subprocess.run(['memory_pressure'], capture_output=True, text=True, timeout=5, check=True)
                line = next(s for s in pressure.stdout.splitlines() if 'System-wide memory free percentage:' in s)
                assert int(line.split(':')[1].strip().rstrip('%')) >= 30, '30% free-pressure boundary'
            time.sleep(0.5)
        assert p.returncode == 0, f'job exited with status {p.returncode}'
    except BaseException:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try: p.wait(timeout=3)
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    for name in ['verify', 'results', 'prepare']: sub.add_parser(name)
    sub.add_parser('api-checks')
    b = sub.add_parser('build'); b.add_argument('--features', choices=['paired', 'diagnostics']); b.add_argument('--offline', action='store_true')
    r = sub.add_parser('replay'); r.add_argument('engine', choices=['maskforge', 'oc', 'relations']); r.add_argument('tokenizer', choices=['qwen', 'smollm2'])
    r.add_argument('case'); r.add_argument('operation', choices=['check', 'audit', 'time', 'cold', 'budget', 'negative', 'functional', 'profile']); r.add_argument('--round', type=int, default=0)
    for name, code in [('requests', 'requests.py'), ('relations', 'relations_cpu.py'), ('metal', 'metal_requests.py')]:
        r = sub.add_parser(name); r.set_defaults(code=code); r.add_argument('arguments', nargs=argparse.REMAINDER)
    r = sub.add_parser('state-cost'); r.add_argument('round', type=int); r.add_argument('mode', type=int, choices=[0, 2, 3])
    a = p.parse_args()
    if a.action == 'verify': print(json.dumps(verify(), indent=2)); return
    if a.action == 'results': verify(); results(); return
    if a.action == 'prepare': prepare(); return
    if a.action == 'build':
        assert (BUILD / 'engines/maskforge').exists(), 'Run prepare first.'
        env = os.environ.copy(); env['CARGO_TARGET_DIR'] = str(BUILD / 'target')
        cmd = ['cargo', 'build', '--release', '--locked', '--jobs', '2']
        if a.features: cmd += ['--features', a.features]
        if a.offline: cmd += ['--offline']
        bounded(cmd, env, timeout=None); return
    if a.action == 'api-checks':
        bounded([BUILD / 'target/release/api-checks', '--tiny', '--adaptive', '--all-budgets', '--retained-boundary']); return
    if a.action == 'replay':
        family = 'relations' if a.engine == 'relations' else 'components'
        bounded([BUILD / f'target/release/{a.engine}-replay', BUILD / f'inputs/{family}_{a.tokenizer}.json', a.case, a.operation, str(a.round)]); return
    if a.action == 'state-cost':
        bounded([BUILD / 'target/release/state-cost', BUILD / 'inputs/components_qwen.json', str(a.round), str(a.mode)]); return
    env = os.environ.copy(); env['PYTHONDONTWRITEBYTECODE'] = '1'
    model = read('data/environment.json')['model']
    path = Path(env.get('ELISION_MODEL', str(ROOT / model['model_file']))).expanduser().resolve()
    assert path.is_file() and path.stat().st_size == model['model_bytes'], 'Set ELISION_MODEL to the specified GGUF file.'
    assert sha(path) == model['model_sha256'], 'GGUF SHA256 mismatch'
    env['ELISION_MODEL'] = str(path)
    bounded([sys.executable, ROOT / 'code' / a.code, *a.arguments], env)


if __name__ == '__main__':
    main()
