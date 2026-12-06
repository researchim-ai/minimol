"""Train-only assay acquisition actor; calibration selection precedes validation."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from minimol.hub.acquisition import representatives
from minimol.hub.core import cache_destination, digest, read_json, write_json
from minimol.hub.panel_benchmark import STRATEGIES, load_pools, paired, replay
from minimol.hub.panel_data import ASSAYS, TRIAGE_ASSAYS, load
from minimol.hub.panel_env import PanelEnv, entropy
from minimol.hub.panel_group_runtime import verify_benchmark
from minimol.hub.panel_raw_ensemble import probabilities
from minimol.tracking import sha256_file

PROTOCOL = Path(__file__).resolve().parents[3]/'configs/hub/panel/acquisition_v1.json'
KEYS = ['accuracy', 'brier', 'certified_coverage', 'spent', 'queries', 'false_active', 'false_inactive']


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return 4*x[:, 1]+self.net(x).squeeze(1)


def features(observation):
    """Actor input contains public probabilities and already queried labels only."""
    if observation['assays'] != TRIAGE_ASSAYS:
        raise ValueError('fixed three stress-response assays required')
    p = np.asarray(observation['probabilities'])
    values, actions = [], []
    for action in observation['valid_actions']:
        i = observation['candidate_ids'].index(action['candidate_id'])
        j = TRIAGE_ASSAYS.index(action['assay'])
        seen = observation['observed'][action['candidate_id']]
        unknown = 3-len(seen)
        q = observation['profile_probability'][i]
        values.append([p[i, j], float(entropy(p[i, j])), q, float(entropy(q)), unknown/3,
                       sum(v == 0 for v in seen.values())/3, observation['remaining_budget']/12,
                       1/action['cost'], *[float(j == k) for k in range(3)], 1. if unknown == 1 else p[i, j]])
        actions.append({key: action[key] for key in ['candidate_id', 'assay']})
    return actions, torch.tensor(values, dtype=torch.float32).reshape(-1, 12)


def choose(observation, actor):
    actions, x = features(observation)
    if not actions:
        raise ValueError('no valid action')
    with torch.no_grad():
        index = int(actor(x).argmax())
    return copy.deepcopy(actions[index])


def episode(task, truth, actor, *, training=False):
    env = PanelEnv(task['candidate_ids'], task['assays'], task['probabilities'], truth, budget=task['budget'])
    obs = env.reset()
    curve, actions, logps, rewards, entropies = [env._host_metrics()], [], [], [], []
    while not obs['done']:
        if training:
            available, x = features(obs)
            distribution = torch.distributions.Categorical(logits=actor(x))
            index = distribution.sample()
            logps.append(distribution.log_prob(index))
            entropies.append(distribution.entropy())
            action = available[int(index)]
        else:
            action = choose(obs, actor)
        obs = env.step(action)
        point = env._host_metrics()  # trusted host reward; never put into actor observation
        before = curve[-1]
        rewards.append(before['brier']-point['brier']+.25*(point['accuracy']-before['accuracy'])
                       +.02*(point['certified_coverage']-before['certified_coverage']))
        curve.append(point)
        actions.append(action)
    curve.extend([curve[-1]]*(task['budget']+1-len(curve)))
    return dict(curve=curve, actions=actions), logps, rewards, entropies


def make_tasks(frame, p, split, budget=12):
    if split not in {'train', 'calibration'}:
        raise ValueError('training task builder accepts train/calibration only')
    if frame.entity_id.duplicated().any() or frame.group_id.duplicated().any():
        raise ValueError('one unique entity and scaffold per task source required')
    if not frame[TRIAGE_ASSAYS].notna().all().all():
        raise ValueError('only complete measured profiles accepted')
    if np.asarray(p).shape != (len(frame), 3):
        raise ValueError('aligned three-assay probabilities required')
    public, private = [], {}
    for start in range(0, len(frame)-7, 8):
        rows = frame.iloc[start:start+8]
        task_id = f'panel-actor-{split}-{start//8}'
        public.append(dict(task_id=task_id, split=split, candidate_ids=rows.entity_id.tolist(),
                           group_ids=rows.group_id.tolist(), smiles=rows.smiles.tolist(), assays=TRIAGE_ASSAYS,
                           probabilities=p[start:start+8].tolist(), budget=budget))
        private[task_id] = rows[TRIAGE_ASSAYS].astype(int).values.tolist()
    return public, private


def write_tasks(out, public, private, split):
    out.mkdir(parents=True)
    write_json(out/'public.json', public)
    write_json(out/'private.json', private)
    write_json(out/'manifest.json', dict(schema='minimol_panel_actor_pools_v1', split=split,
                                        files={n: sha256_file(out/n) for n in ['public.json', 'private.json']}))


def read_tasks(path, *, training=False):
    root = Path(path).resolve()
    manifest = read_json(root/'manifest.json')
    if manifest.get('schema') != 'minimol_panel_actor_pools_v1' or manifest['split'] not in {'train', 'calibration'}:
        raise ValueError('unsupported actor pool schema/split')
    if training and manifest['split'] != 'train':
        raise ValueError('training rejects calibration before private outcomes read')
    if set(manifest['files']) != {'public.json', 'private.json'}:
        raise ValueError('public/private files must both be pinned')
    for name, sha in manifest['files'].items():
        if sha256_file(root/name) != sha:
            raise ValueError('actor pool file changed')
    public, private = read_json(root/'public.json'), read_json(root/'private.json')
    if set(private) != {t['task_id'] for t in public} or any(t['split'] != manifest['split'] for t in public):
        raise ValueError('actor pool split/task mismatch')
    return public, private


def summary(rows):
    return dict(curve=[{key: float(np.mean([r['curve'][k][key] for r in rows])) for key in KEYS}
                       for k in range(len(rows[0]['curve']))])


def dependencies():
    names = ['panel_env.py', 'panel_benchmark.py', 'panel_raw_ensemble.py', 'panel_group_runtime.py', 'acquisition.py']
    return {name: sha256_file(Path(__file__).with_name(name)) for name in names}


def train(assembly, predictor, reference, out, *, episodes=600, seconds=60):
    if type(episodes) is not int or not 1 <= episodes <= 600 or not 0 < seconds <= 60:
        raise ValueError('bounded pilot:1..600episodes and0..60seconds')
    torch.set_num_threads(2)
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    out = cache_destination(out, 'artifacts')
    root, manifest = load(assembly)  # integrity checks do not parse validation labels
    pools, labels, audits = {}, {}, {}
    groups, entities = {}, {}
    for split in ['train', 'calibration']:
        frame = pd.read_parquet(root/f'{split}.parquet')
        groups[split], entities[split] = set(frame.group_id), set(frame.entity_id)
        complete = frame[TRIAGE_ASSAYS].notna().all(axis=1)
        selected = representatives(frame[complete], 11)
        if len(selected) < 80:
            raise ValueError('at least80 complete measured scaffolds per train/calibration split required')
        values, model = probabilities(predictor, selected[['smiles']])
        if model['assembly_identity'] != manifest['identity']:
            raise ValueError('predictor assembly mismatch')
        pools[split], labels[split] = make_tasks(selected, values[:, [ASSAYS.index(a) for a in TRIAGE_ASSAYS]], split)
        audits[split] = dict(rows=len(frame), complete_rows=int(complete.sum()), scaffolds=len(selected),
                             pools=len(pools[split]), remainder=len(selected) % 8)
    if groups['train'] & groups['calibration'] or entities['train'] & entities['calibration']:
        raise ValueError('train/calibration overlap')
    out.mkdir(parents=True)
    for split in pools:
        write_tasks(out/f'{split}_pools', pools[split], labels[split], split)
    actor = Actor()
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    history, checkpoints = [], []
    baseline = 0.
    start = time.monotonic()
    for i in range(episodes):
        if time.monotonic()-start >= seconds:
            break
        task = pools['train'][int(rng.integers(len(pools['train'])))]
        result, logps, rewards, entropies = episode(task, labels['train'][task['task_id']], actor, training=True)
        returns = np.cumsum(rewards[::-1])[::-1].copy()
        optimizer.zero_grad(set_to_none=True)
        advantage = torch.tensor(returns, dtype=torch.float32)-baseline
        loss = -(torch.stack(logps)*advantage).mean()-.01*torch.stack(entropies).mean()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite actor loss')
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        optimizer.step()
        baseline = .95*baseline+.05*float(returns.mean())
        history.append(dict(episode=i+1, reward=float(sum(rewards)), final_brier=result['curve'][-1]['brier']))
        if (i+1) in [200, 400, 600] or i+1 == episodes:
            state = copy.deepcopy(actor.state_dict())
            evaluation = summary([episode(t, labels['calibration'][t['task_id']], actor)[0] for t in pools['calibration']])
            checkpoints.append((i+1, state, evaluation))
    if not history:
        raise ValueError('no training episodes completed')
    # A time-limited run keeps its final completed state as an explicitly reported checkpoint.
    if not checkpoints or checkpoints[-1][0] != len(history):
        evaluation = summary([episode(t, labels['calibration'][t['task_id']], actor)[0] for t in pools['calibration']])
        checkpoints.append((len(history), copy.deepcopy(actor.state_dict()), evaluation))
    chosen = min(checkpoints, key=lambda c: (c[2]['curve'][-1]['brier'], -c[2]['curve'][-1]['accuracy'],
                                           -c[2]['curve'][-1]['certified_coverage'], c[0]))
    actor.load_state_dict(chosen[1])
    if all(torch.equal(before[k], v) for k, v in actor.state_dict().items()):
        raise ValueError('selected actor weights did not update')
    torch.save(actor.state_dict(), out/'actor.pt')
    write_json(out/'history.json', history)
    sealed = dict(schema='minimol_panel_actor_selection_v1', selected_episode=chosen[0],
                  calibration_checkpoints=[dict(episode=n, metrics=m) for n, _, m in checkpoints],
                  training_episodes=len(history), training_seconds=time.monotonic()-start,
                  validation_used_for_actor_fit_or_selection=False, base_checkpoint_selection_used_validation=True,
                  protocol_sha256=sha256_file(PROTOCOL), code_sha256=sha256_file(__file__),
                  dependency_hashes=dependencies(), actor_sha256=sha256_file(out/'actor.pt'),
                  predictor=str(Path(predictor).resolve()), predictor_report_sha256=sha256_file(Path(predictor)/'report.json'),
                  assembly_identity=manifest['identity'], partition_audit=audits,
                  actor_parameters=sum(p.numel() for p in actor.parameters()),
                  predictor_parameters=model['parameters_total'], train_predictor_predictions_are_in_sample=True)
    sealed['identity'] = digest(sealed)
    write_json(out/'selection.json', sealed)  # actor finalized before opening validation pools
    verify_benchmark(reference)
    ref = read_json(Path(reference)/'report.json')
    tasks, private, bundle = load_pools(Path(reference)/'validation_pools')
    if bundle['assembly_identity'] != manifest['identity'] or ref['predictor_report_sha256'] != sealed['predictor_report_sha256']:
        raise ValueError('reference must use exactly this frozen raw predictor and assembly')
    if ref['budget'] != 12 or any(t['budget'] != 12 or len(t['candidate_ids']) != 8 or t['assays'] != TRIAGE_ASSAYS for t in tasks):
        raise ValueError('fixed reference must use8candidates,3assays,budget12')
    vg = {g for t in tasks for g in t['group_ids']}
    vi = {e for t in tasks for e in t['candidate_ids']}
    if any(vg & groups[s] or vi & entities[s] for s in groups):
        raise ValueError('validation pools overlap actor train/calibration')
    # Freeze a local copy of the exact reference pools and original receipt.
    from minimol.hub.panel_benchmark import write_pools
    write_pools(out/'validation_pools', tasks, private, manifest['identity'], sealed['predictor_report_sha256'])
    actor.eval()
    results = {name: [] for name in [*STRATEGIES, 'learned']}
    for i, task in enumerate(tasks):
        for name in results:
            if name == 'learned':
                result = episode(task, private[task['task_id']], actor)[0]
                curves, actions = result['curve'], result['actions']
            else:
                runs = [replay(task, private[task['task_id']], name, ref['seed']+i*100+r)
                        for r in range(20 if name == 'random' else 1)]
                curves = [{key: float(np.mean([r['curve'][k][key] for r in runs])) for key in KEYS} for k in range(task['budget']+1)]
                actions = runs[0]['actions']
            results[name].append(dict(task_id=task['task_id'], curve=[{key: c[key] for key in KEYS} for c in curves], actions=actions))
    summaries = {name: summary(rows) for name, rows in results.items()}
    comparisons = {name: {metric: paired([r['curve'][-1][metric] for r in results['learned']],
                                         [r['curve'][-1][metric] for r in results[name]], 11)
                          for metric in ['accuracy', 'brier', 'certified_coverage']} for name in STRATEGIES}
    prior = float(pd.read_parquet(root/'train.parquet').dropna(subset=TRIAGE_ASSAYS)[TRIAGE_ASSAYS].max(axis=1).mean())
    truth = np.concatenate([np.max(private[t['task_id']], axis=1) for t in tasks])
    constant = dict(probability=prior, accuracy=float(np.mean((prior >= .5) == truth)), brier=float(np.mean((prior-truth)**2)))
    write_json(out/'episodes.json', results)
    report = dict(schema='minimol_panel_acquisition_v1', status='COMPLETED_BOUNDED_DEVELOPMENT_PILOT',
                  selection_identity=sealed['identity'], code_sha256=sha256_file(__file__), dependency_hashes=dependencies(),
                  protocol_sha256=sha256_file(PROTOCOL), metrics=summaries, paired_learned_against=comparisons,
                  constant_no_query=constant, pools=len(tasks), budget=12, learned_acquisition_policy=True,
                  actor_parameters=sealed['actor_parameters'], predictor_parameters=sealed['predictor_parameters'],
                  parameters_total=sealed['actor_parameters']+sealed['predictor_parameters'],
                  reference=str(Path(reference).resolve()), reference_report_sha256=sha256_file(Path(reference)/'report.json'),
                  test_labels_read=False, gpu_used=False, publication=False, automatic_promotion=False,
                  files={name: sha256_file(out/name) for name in ['actor.pt', 'selection.json', 'history.json', 'episodes.json',
                         'train_pools/manifest.json', 'calibration_pools/manifest.json', 'validation_pools/manifest.json']},
                  scope='one actor seed on previously viewed development; complete measured profiles, simulated costs, no clinical/test/SOTA claim')
    write_json(out/'report.json', report)
    return report


def runtime(run):
    root = Path(run).resolve()
    report = read_json(root/'report.json')
    if (report.get('schema') != 'minimol_panel_acquisition_v1' or report['code_sha256'] != sha256_file(__file__)
            or report['dependency_hashes'] != dependencies() or report['protocol_sha256'] != sha256_file(PROTOCOL)):
        raise ValueError('actor runtime/protocol changed')
    for name, expected in report['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != expected:
            raise ValueError('actor run files changed')
    seal = read_json(root/'selection.json')
    identity = seal.pop('identity')
    if digest(seal) != identity or identity != report['selection_identity'] or seal['actor_sha256'] != sha256_file(root/'actor.pt'):
        raise ValueError('actor selection changed')
    if sha256_file(Path(seal['predictor'])/'report.json') != seal['predictor_report_sha256']:
        raise ValueError('actor predictor report changed')
    probabilities(seal['predictor'], pd.DataFrame([dict(smiles='CCO')]))
    actor = Actor()
    actor.load_state_dict(torch.load(root/'actor.pt', map_location='cpu', weights_only=True))
    actor.eval()
    return actor, report


def verify(run):
    root = Path(run)
    actor, report = runtime(root)
    read_tasks(root/'train_pools', training=True)
    read_tasks(root/'calibration_pools')
    tasks, private, _ = load_pools(root/'validation_pools')
    stored = read_json(root/'episodes.json')
    reference = Path(report['reference'])
    if sha256_file(reference/'report.json') != report['reference_report_sha256']:
        raise ValueError('actor reference changed')
    ref = read_json(reference/'report.json')
    for name in [*STRATEGIES, 'learned']:
        for i, task in enumerate(tasks):
            if name == 'learned':
                result = episode(task, private[task['task_id']], actor)[0]
                runs = [result]
                if result['actions'] != stored[name][i]['actions']:
                    raise ValueError('actor action replay mismatch')
            else:
                runs = [replay(task, private[task['task_id']], name, ref['seed']+i*100+r)
                        for r in range(20 if name == 'random' else 1)]
            for k, point in enumerate(stored[name][i]['curve']):
                for key, value in point.items():
                    if not np.isclose(value, np.mean([r['curve'][k][key] for r in runs]), atol=1e-12, rtol=0):
                        raise ValueError('actor benchmark replay mismatch')
        for k, point in enumerate(report['metrics'][name]['curve']):
            for key, value in point.items():
                if not np.isclose(value, np.mean([r['curve'][k][key] for r in stored[name]]), atol=1e-12, rtol=0):
                    raise ValueError('actor benchmark summary mismatch')
    return dict(status='VERIFIED_ACTOR_AND_ALL_STRATEGY_CURVES', pools=len(tasks), strategies=7)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fit_parser = sub.add_parser('train')
    fit_parser.add_argument('assembly')
    fit_parser.add_argument('--predictor', required=True)
    fit_parser.add_argument('--reference', required=True)
    fit_parser.add_argument('--out', required=True)
    check = sub.add_parser('verify')
    check.add_argument('run')
    action = sub.add_parser('act')
    action.add_argument('run')
    action.add_argument('--observation', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'train':
            result = train(args.assembly, args.predictor, args.reference, args.out)
        elif args.command == 'verify':
            result = verify(args.run)
        else:
            actor, _ = runtime(args.run)
            result = choose(read_json(args.observation), actor)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'panel-acquisition: {error}\n')


if __name__ == '__main__':
    main()
