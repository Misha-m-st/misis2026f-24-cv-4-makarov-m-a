"""Read-only comparison of v2/v3 training splits on the same v3 validation."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
def read(p):
    return json.loads((ROOT / p).read_text())
def jsonl(p):
    return [json.loads(s) for s in (ROOT / p).open()]
def key(r):
    return r['dataset'] + '/' + r['video']
splits = {(v, part): {key(r): r for r in jsonl(f'data/split-v{v}/{part}.jsonl')}
          for v in (2, 3) for part in ('train', 'validation')}
allrows = splits[3, 'train'] | splits[3, 'validation']
auditpath = 'results/leakage-audit-v2-reviewed-complete/report-1/'
audit = read(auditpath + 'audit.json')
links = read(auditpath + 'links.json')['links']
parent = {v: v for v in allrows}
def find(v):
    while parent[v] != v:
        parent[v] = parent[parent[v]]
        v = parent[v]
    return v
def union(a, b):
    parent[find(a)] = find(b)
for field in ('document', 'group'):
    first = {}
    for v, r in allrows.items():
        if r.get(field):
            if r[field] in first:
                union(v, first[r[field]])
            else:
                first[r[field]] = v
for a, b in links:
    union(a, b)
components = defaultdict(list)
for v in allrows:
    components[find(v)].append(v)
assert all(not (set(vv) & splits[3, 'train'].keys() and set(vv) & splits[3, 'validation'].keys())
           for vv in components.values())
old_train_components = {find(v) for v in splits[2, 'train']}
modeldirs = {'baseline': 'v3-eval-baseline', 'old_v2': 'v3-eval-finetuned-v2', 'new_v3': 'v3-eval-new-finetuned'}
tables = {}
evals = {}
for m, d in modeldirs.items():
    tables[m] = {r['video']: r for r in csv.DictReader((ROOT / 'results' / d / 'videos.csv').open())}
    evals[m] = read(f'results/{d}/evaluation.json')
    assert set(tables[m]) == set(splits[3, 'validation'])
for m in ('old_v2', 'new_v3'):
    for field in ('manifest_sha256', 'inputs_sha256', 'initializations', 'inference'):
        assert evals[m]['run']['signature'][field] == evals['baseline']['run']['signature'][field]
    assert evals[m]['metric_protocol'] == evals['baseline']['metric_protocol']
metrics = ['J', 'F', 'JF', 'BIoU']
videos = sorted(tables['baseline'])
cohorts = {
    'all': videos,
    'seen_in_old_train': [v for v in videos if v in splits[2, 'train']],
    'common_validation': [v for v in videos if v in splits[2, 'validation']],
    'old_train_related': [v for v in videos if find(v) in old_train_components],
    'old_train_unrelated': [v for v in videos if find(v) not in old_train_components],
}
def summary(vv):
    datasets = sorted({tables['baseline'][v]['dataset'] for v in vv})
    result = {'videos': len(vv), 'frames': sum(int(tables['baseline'][v]['evaluated_frames']) for v in vv),
              'documents': len({tables['baseline'][v]['document'] for v in vv}),
              'components': len({find(v) for v in vv}), 'datasets': datasets}
    for model, table in tables.items():
        result[model] = {metric: float(np.mean([np.mean([float(table[v][metric]) for v in vv
                                      if table[v]['dataset'] == ds]) for ds in datasets])) for metric in metrics}
    result['new_minus_old_pp'] = {m: 100 * (result['new_v3'][m] - result['old_v2'][m]) for m in metrics}
    result['new_minus_baseline_pp'] = {m: 100 * (result['new_v3'][m] - result['baseline'][m]) for m in metrics}
    for metric in ('JF', 'BIoU'):
        delta = np.array([float(tables['new_v3'][v][metric]) - float(tables['old_v2'][v][metric]) for v in vv])
        result['wins_' + metric] = {'new': int((delta > 1e-10).sum()), 'old': int((delta < -1e-10).sum())}
    return result
summaries = {name: summary(vv) for name, vv in cohorts.items()}
by_dataset = {ds: summary([v for v in videos if tables['baseline'][v]['dataset'] == ds])
              for ds in sorted({r['dataset'] for r in tables['baseline'].values()})}
by_dataset_cohort = {ds: {name: summary([v for v in vv if tables['baseline'][v]['dataset'] == ds])
                               for name, vv in cohorts.items() if any(tables['baseline'][v]['dataset'] == ds for v in vv)}
                     for ds in by_dataset}

# Paired component bootstrap, stratified by the set of represented datasets.
# Cross-dataset components share one weight. Singleton strata are fixed; these
# exploratory intervals cannot quantify uncertainty for their population.
rng = np.random.default_rng(42)
def bootstrap(vv, a, b, n=10000):
    ds = sorted({tables[a][v]['dataset'] for v in vv})
    clusters = sorted({find(v) for v in vv})
    ci = {c: i for i, c in enumerate(clusters)}
    sums = np.zeros((len(clusters), len(ds), 2)); counts = np.zeros((len(clusters), len(ds)))
    for v in vv:
        i, j = ci[find(v)], ds.index(tables[a][v]['dataset'])
        sums[i,j] += [float(tables[a][v][m]) - float(tables[b][v][m]) for m in ('JF','BIoU')]
        counts[i,j] += 1
    strata = defaultdict(list)
    for i in range(len(clusters)):
        strata[tuple(np.flatnonzero(counts[i]))].append(i)
    weights = np.zeros((n, len(clusters)), dtype=int)
    for indices in strata.values():
        weights[:,indices] = rng.multinomial(len(indices), np.full(len(indices), 1/len(indices)), size=n)
    den = weights @ counts
    valid = np.all(den > 0, axis=1)
    boot = np.mean(np.einsum('bc,cdm->bdm', weights[valid], sums)/den[valid,:,None], axis=1)*100
    return {m: {'low_pp': float(np.quantile(boot[:,i], .025)), 'high_pp': float(np.quantile(boot[:,i], .975)),
                'valid_samples': int(valid.sum()), 'components': len(clusters),
                'strata_sizes': [len(ix) for ix in strata.values()]} for i,m in enumerate(('JF','BIoU'))}
cis = {name: {'new_minus_old': bootstrap(vv, 'new_v3', 'old_v2'),
              'new_minus_baseline': bootstrap(vv, 'new_v3', 'baseline')}
       for name, vv in cohorts.items() if vv}
confirmed_ids = set(audit['cross_split_confirmed'])
decisions = {d['pair_id']: d for d in read(auditpath + 'decisions.json')['decisions']}
confirmed = []
for p in jsonl(auditpath + 'pairs.jsonl'):
    if p['id'] in confirmed_ids:
        confirmed.append({k:p[k] for k in ('id','left','right','type','split','temporal')} |
                         {'decision':decisions[p['id']], 'v3_parts': [next(part for part in ('train','validation') if v in splits[3,part]) for v in (p['left'],p['right'])]})
cross_links = {str(ver): sum((a in splits[ver,'train'] and b in splits[ver,'validation']) or
                            (b in splits[ver,'train'] and a in splits[ver,'validation']) for a,b in links) for ver in (2,3)}
tails = {}
for model, table in tables.items():
    tails[model] = {m: {str(q):float(np.quantile([float(table[v][m]) for v in videos],q)) for q in (0,.05,.5,.95)} for m in ('JF','BIoU')}
    tails[model]['videos_JF_below_95'] = sum(float(table[v]['JF']) < .95 for v in videos)
    tails[model]['videos_BIoU_below_90'] = sum(float(table[v]['BIoU']) < .9 for v in videos)
newplan, oldplan = read('results/v3-training/checkpoints-1/plan.json'), read('results/training-v2/plan.json')
config_checks = {k: newplan['config'][k] == oldplan['config'][k] for k in ('main_training','pre_training','model','num_workers','seed')}
provenance = {}
for name,p in [('old_train','data/split-v2/train.jsonl'),('new_train','data/split-v3/train.jsonl'),('new_val','data/split-v3/validation.jsonl')]:
    provenance[name] = hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
assert provenance['old_train'] == oldplan['manifest_sha256']
assert provenance['new_train'] == newplan['manifest_sha256']
assert provenance['new_val'] == evals['baseline']['run']['signature']['manifest_sha256']
component_counts = {name: {ds: len({find(v) for v in vv if tables['baseline'][v]['dataset']==ds})
                          for ds in sorted({tables['baseline'][v]['dataset'] for v in vv})}
                    for name,vv in cohorts.items()}
result = {'cohorts':summaries,'by_dataset':by_dataset,'by_dataset_cohort':by_dataset_cohort,
          'component_counts_by_dataset':component_counts,
          'split_dataset_counts': {str(ver): {part:dict(Counter(r['dataset'] for r in splits[ver,part].values()))
                                             for part in ('train','validation')} for ver in (2,3)},
          'split_field_intersections': {str(ver): {field:len({r[field] for r in splits[ver,'train'].values() if r.get(field)} &
                                                            {r[field] for r in splits[ver,'validation'].values() if r.get(field)})
                                                 for field in ('document','template','group')} for ver in (2,3)},
          'bootstrap_95':cis,'tails':tails,'confirmed_old_cross_split':confirmed,'cross_links':cross_links,
          'training_recipe_matches':config_checks,'manifest_hashes':provenance,
          'primary':{m:e['summary']['primary_equal_datasets'] for m,e in evals.items()},
          'split_transition':{f'v2_{a}_v3_{b}':len(splits[2,a].keys() & splits[3,b].keys()) for a in ('train','validation') for b in ('train','validation')},
          'temporal':{m:e['temporal_curve'] for m,e in evals.items()}}
(OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
with (OUT/'paired_videos.csv').open('w') as f:
    cols=['video','dataset','document','component','old_split','old_train_related','evaluated_frames']+[f'{model}_{m}' for model in tables for m in metrics]+['new_minus_old_JF_pp','new_minus_old_BIoU_pp']
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
    for v in videos:
        row={'video':v,'dataset':tables['baseline'][v]['dataset'],'document':tables['baseline'][v]['document'],'component':find(v),'old_split':'train' if v in splits[2,'train'] else 'validation','old_train_related':find(v) in old_train_components,'evaluated_frames':tables['baseline'][v]['evaluated_frames']}
        row.update({f'{model}_{m}':table[v][m] for model,table in tables.items() for m in metrics})
        row.update({f'new_minus_old_{m}_pp':100*(float(tables['new_v3'][v][m])-float(tables['old_v2'][v][m])) for m in ('JF','BIoU')})
        w.writerow(row)

fig,axs=plt.subplots(1,2,figsize=(13,5))
colors={'baseline':'#888888','old_v2':'#dd8a22','new_v3':'#2878b5'}
labels={'baseline':'Baseline','old_v2':'Old split v2','new_v3':'New split v3'}
ds=list(by_dataset); x=np.arange(len(ds))
for i,model in enumerate(tables):
    axs[0].bar(x+(i-1)*.24,[100*by_dataset[d][model]['BIoU'] for d in ds],width=.24,label=labels[model],color=colors[model])
axs[0].set_xticks(x,ds,rotation=35,ha='right');axs[0].set_ylim(75,100);axs[0].set_ylabel('BIoU, %');axs[0].legend(fontsize=8)
names=['all','seen_in_old_train','common_validation','old_train_unrelated']
yy=np.arange(len(names))
for i,m in enumerate(('JF','BIoU')):
    vals=[summaries[n]['new_minus_old_pp'][m] for n in names]
    lows=[cis[n]['new_minus_old'][m]['low_pp'] for n in names]; highs=[cis[n]['new_minus_old'][m]['high_pp'] for n in names]
    axs[1].errorbar(vals,yy+(i-.5)*.17,xerr=[np.array(vals)-lows,np.array(highs)-vals],fmt='o',capsize=3,label=m)
axs[1].axvline(0,color='gray',lw=1);axs[1].set_yticks(yy,['All v3 validation','Seen in old train','Both validation','No old-train component']);axs[1].set_xlabel('New v3 minus old v2, percentage points');axs[1].legend();axs[1].invert_yaxis()
fig.suptitle('Same 712 videos; paired component bootstrap 95% intervals')
fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
print('Saved analysis.json, paired_videos.csv and comparison.png')
