"""Factorial replay of old-support changes and newly added hard weak labels.

Hybrids intervene on cached supervision, not rules. All contrasts include the
declared weighting policy; none is a pure coverage effect or correction count.
"""
from __future__ import annotations

from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path
import hashlib
import json
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from project.classifier_stability import fit_model, source_targets
from project.run_experiments import environment_record, save_json
from project import run_repair_sensitivity as common
from project.summarize_budget_v2 import require

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name('repair_mechanism_protocol.json')
VERSION = '2026-11-03-weak-label-mechanism-v1'
ARMS = ('original', 'old_only', 'new_only', 'full')
WEIGHTINGS = ('class_balanced', 'uniform_weak')


def load_protocol():
    protocol = common.read_json(PROTOCOL_PATH)
    expected = {'protocol_version': VERSION, 'base_protocol_sha256': common.BASE_SHA,
        'datasets': ['sms', 'agnews'], 'budgets': [20, 50, 100, 150], 'seeds': [1, 2, 3],
        'arms': list(ARMS), 'weightings': list(WEIGHTINGS), 'model_rows': 192,
        'factorial_rows': 48, 'endpoint_parities': 48}
    for key, value in expected.items():
        require(protocol.get(key) == value, f'Unsupported mechanism protocol: {key}')
    require(protocol['analysis']['sign_zero_tolerance'] == 1e-12, 'Unsupported sign tolerance')
    return protocol


def validate_labels(labels, name):
    values = np.asarray(labels)
    require(values.ndim == 1 and np.isin(values, [-1, 0, 1]).all(), f'Invalid {name} labels')
    return values.astype(int, copy=True)


def validate_gold(gold, size):
    require(all(isinstance(p, (int, np.integer)) and not isinstance(p, bool) and 0 <= p < size
                and label in (0, 1) for p, label in gold.items()), 'Invalid paid gold')


def construct_arms(original, repaired):
    w, r = validate_labels(original, 'original'), validate_labels(repaired, 'repaired')
    require(w.shape == r.shape, 'Original/repaired shape mismatch')
    support = w != -1
    arms = {'original': w, 'old_only': np.where(support, r, -1),
            'new_only': np.where(support, w, r), 'full': r}
    for values in arms.values():
        values.setflags(write=False)
    support.setflags(write=False)
    return arms, support


def label_transitions(original, repaired, gold):
    w, r = validate_labels(original, 'original'), validate_labels(repaired, 'repaired')
    require(w.shape == r.shape, 'Original/repaired shape mismatch')
    validate_gold(gold, len(w))
    eligible = np.ones(len(w), dtype=bool)
    eligible[list(gold)] = False
    old = (w != -1) & eligible
    masks = {'old_same': old & (r == w), 'old_flip': old & (r != -1) & (r != w),
             'old_lost': old & (r == -1), 'new_added': eligible & (w == -1) & (r != -1),
             'still_uncovered': eligible & (w == -1) & (r == -1)}
    result = {'paid_excluded': len(gold), 'eligible_count': int(eligible.sum()),
              'original_support_count': int(old.sum()), 'flip_is_not_known_correction': True}
    result.update({name: int(mask.sum()) for name, mask in masks.items()})
    result['cohort_label_counts'] = {name: {
        'original': {str(label): int(np.sum(mask & (w == label))) for label in (-1, 0, 1)},
        'repaired': {str(label): int(np.sum(mask & (r == label))) for label in (-1, 0, 1)}}
        for name, mask in masks.items()}
    result['transition_counts'] = {str(a): {str(b): int(np.sum(eligible & (w == a) & (r == b)))
                                  for b in (-1, 0, 1)} for a in (-1, 0, 1)}
    require(sum(result[name] for name in masks) == result['eligible_count'], 'Transition cohorts overlap/missing')
    return result


def build_training_targets(weak, gold, original_support, weighting):
    """Gold replaces weak supervision; old/new cohorts exclude gold rows."""
    weak = validate_labels(weak, 'arm')
    support = np.asarray(original_support, dtype=bool)
    require(support.shape == weak.shape, 'Support shape mismatch')
    validate_gold(gold, len(weak))
    require(weighting in WEIGHTINGS, 'Unknown weighting')
    positions, targets, weights, detail = source_targets(weak, gold, 'Weak+Gold', balance=True)
    is_gold = np.isin(positions, list(gold))
    is_weak = ~is_gold
    if weighting == 'uniform_weak' and is_weak.any():
        # Preserve source masses and gold balancing; only weak-class weighting changes.
        weights = weights.copy()
        weights[is_weak] = detail['weight_weak'] / int(is_weak.sum())
    is_old = is_weak & support[positions]
    is_new = is_weak & ~support[positions]
    require(len(positions) == len(set(positions.tolist())), 'Duplicate gold/weak sample')
    require(len(gold) == int(is_gold.sum()), 'Gold was lost or duplicated')
    require(not len(weights) or np.isclose(weights.sum(), 1, atol=1e-12), 'Weights do not sum to one')
    detail['source_class_counts_and_weights'] = {}
    for name, mask in (('gold', is_gold), ('weak', is_weak)):
        detail['source_class_counts_and_weights'][name] = {
            'class_0': int(np.sum(mask & (targets == 0))), 'class_1': int(np.sum(mask & (targets == 1))),
            'present_classes': len(np.unique(targets[mask])), 'weight_total': float(weights[mask].sum()),
            'class_0_weight': float(weights[mask & (targets == 0)].sum()),
            'class_1_weight': float(weights[mask & (targets == 1)].sum())}
    detail.update(weight_gold=float(weights[is_gold].sum()), weight_weak=float(weights[is_weak].sum()),
        n_old_weak=int(is_old.sum()), n_new_weak=int(is_new.sum()),
        weight_old_weak=float(weights[is_old].sum()), weight_new_weak=float(weights[is_new].sum()),
        cohort_class_counts={name: {str(label): int(np.sum(mask & (targets == label))) for label in (0, 1)}
                             for name, mask in (('old_weak', is_old), ('new_weak', is_new))},
        weighting=weighting, gold_class_balanced=True, weak_class_balanced=weighting == 'class_balanced',
        total_training_weight=float(weights.sum()), additional_training_queries=0)
    arrays = {'positions': positions, 'targets': targets, 'weights': weights, 'is_gold': is_gold,
              'is_weak': is_weak, 'original_support': support[positions],
              'is_old_weak': is_old, 'is_new_weak': is_new}
    return arrays, detail


def weight_controls(targets, transitions):
    """Check fixed-support contrasts where losses do not change the support."""
    checks = {'old_lost': transitions['old_lost'], 'uniform_old_label_controls': [], 'gold_weight_controls': []}
    for left, right in (('original', 'old_only'), ('new_only', 'full')):
        a, b = targets[('uniform_weak', left)], targets[('uniform_weak', right)]
        identical = np.array_equal(a['positions'], b['positions']) and np.array_equal(a['weights'], b['weights'])
        applicable = transitions['old_lost'] == 0
        if applicable:
            require(identical, f'Uniform old-label control changed support/weights: {left}/{right}')
        checks['uniform_old_label_controls'].append({'left': left, 'right': right,
            'applicable_no_old_losses': applicable, 'identical_positions_and_weights': identical})
    both = [(key, array) for key, array in targets.items() if array['is_gold'].any() and array['is_weak'].any()]
    if both:
        ref_key, ref = both[0]
        for key, array in both[1:]:
            require(np.array_equal(ref['positions'][ref['is_gold']], array['positions'][array['is_gold']])
                    and np.array_equal(ref['weights'][ref['is_gold']], array['weights'][array['is_gold']]),
                    f'Gold weights changed among mixed-source arms: {ref_key}/{key}')
            checks['gold_weight_controls'].append({'reference': list(ref_key), 'comparison': list(key),
                                                  'identical_gold_positions_and_weights': True})
    checks['gold_control_scope'] = 'Only pairs with both gold and weak sources; source mass legitimately changes otherwise'
    return checks


def fit_targets(x_train, x_test, arrays, detail, gold, c_value):
    require(np.isfinite(c_value) and c_value > 0, 'Invalid C')
    started = time.perf_counter()
    positions, targets, weights = [arrays[key] for key in ('positions', 'targets', 'weights')]
    detail = dict(detail)
    classes = np.unique(targets)
    caught = []
    if len(classes) < 2:
        constant = int(classes[0]) if len(classes) else -1
        predicted = np.full(x_test.shape[0], constant, dtype=int)
        train_predicted = np.full(x_train.shape[0], constant, dtype=int)
        detail.update(classifier_status='one_class_constant' if len(classes) else 'no_training_labels_abstain',
                      classifier_iterations=0, coefficient_l2_norm=None, intercept=None)
    else:
        model, caught = fit_model(x_train[positions], targets, weights, c_value)
        predicted, train_predicted = model.predict(x_test).astype(int), model.predict(x_train).astype(int)
        detail.update(classifier_status='fitted_with_warnings' if caught else 'fitted',
            classifier_iterations=int(model.n_iter_.max()), coefficient_l2_norm=float(np.linalg.norm(model.coef_)),
            intercept=model.intercept_.tolist())
    recalls = {}
    for label in (0, 1):
        selected = [position for position, value in gold.items() if value == label]
        recalls[str(label)] = {'count': len(selected), 'training_recall':
                              float(np.mean(train_predicted[selected] == label)) if selected else None}
    detail.update(C=float(c_value), convergence_warnings=caught, queried_gold_training_recall=recalls,
        train_prediction_positive_rate=float(np.mean(train_predicted == 1)),
        train_prediction_abstain_rate=float(np.mean(train_predicted == -1)),
        classifier_seconds=time.perf_counter() - started)
    return predicted, detail


def fit_all(prepared, protocol, output):
    pending = []
    for dataset in protocol['datasets']:
        item = prepared[dataset]
        settings = item['config']['protocol']['features']
        vectorizer = TfidfVectorizer(ngram_range=tuple(settings['tfidf_ngrams']),
            min_df=settings['tfidf_min_df'], max_features=settings['tfidf_max_features'],
            lowercase=False, sublinear_tf=settings['tfidf_sublinear_tf'])
        x_train, x_test = vectorizer.fit_transform(item['train'].text), None
        x_test = vectorizer.transform(item['test'].text)
        dataset_dir = output / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        save_json(dataset_dir / 'features.json', {'fit_on_test': False, 'fitted_rows': x_train.shape[0],
            'test_rows': x_test.shape[0], 'vocabulary_size': len(vectorizer.vocabulary_),
            'train_csr_sha256': hashlib.sha256(x_train.data.tobytes() + x_train.indices.tobytes()
                                             + x_train.indptr.tobytes()).hexdigest()})
        train_ids = item['train'].id.to_numpy(dtype=str)
        for seed in protocol['seeds']:
            for budget in protocol['budgets']:
                cell = item['cells'][(seed, budget)]
                paid = cell['paid']
                gold = {entry['position']: entry['label'] for entry in paid}
                require(len(gold) == len(paid) == budget, 'Paid prefix count mismatch')
                folder = dataset_dir / f'seed_{seed}' / f'budget_{budget}'
                folder.mkdir(parents=True)
                arms, support = construct_arms(item['original'], cell['repaired'])
                transitions = label_transitions(item['original'], cell['repaired'], gold)
                np.savez_compressed(folder / 'arm_weak_labels.npz', ids=train_ids, original_support=support, **arms)
                save_json(folder / 'label_transition.json', transitions)
                save_json(folder / 'paid_prefix.json', {'query_count': budget, 'entries': paid})
                target_arrays, target_details = {}, {}
                for weighting in protocol['weightings']:
                    for arm in protocol['arms']:
                        target_arrays[(weighting, arm)], target_details[(weighting, arm)] = build_training_targets(
                            arms[arm], gold, support, weighting)
                save_json(folder / 'weight_control_checks.json', weight_controls(target_arrays, transitions))
                for weighting in protocol['weightings']:
                    for arm in protocol['arms']:
                        arrays, detail = target_arrays[(weighting, arm)], target_details[(weighting, arm)]
                        model_dir = folder / weighting / arm
                        model_dir.mkdir(parents=True)
                        np.savez_compressed(model_dir / 'training_targets.npz', ids=train_ids[arrays['positions']], **arrays)
                        prediction, training = fit_targets(x_train, x_test, arrays, detail, gold, cell['source_selected_C'])
                        require(training['n_gold'] == budget and training['additional_training_queries'] == 0,
                                'Training consumed extra/missing gold')
                        path = model_dir / 'test_predictions.csv'
                        pd.DataFrame({'id': item['test'].id, 'prediction': prediction}).to_csv(path, index=False)
                        save_json(model_dir / 'training.json', {**training, 'paid_ids': [entry['id'] for entry in paid],
                            'new_label_queries': 0, 'trained_utc': common.utc(), 'source_C_selection_status': cell['source_C_selection_status']})
                        pending.append({'protocol_version': protocol['protocol_version'], 'dataset': dataset,
                            'seed': seed, 'budget': budget, 'weighting': weighting, 'arm': arm, 'query_count': budget,
                            **training, 'repair_status': cell['repair_status'],
                            'source_C_selection_status': cell['source_C_selection_status'],
                            'prediction_file': repo_relative(path), 'prediction_sha256': common.sha(path),
                            'prediction_saved_utc': common.utc(),
                            'targets_file': repo_relative(model_dir / 'training_targets.npz'),
                            'targets_sha256': common.sha(model_dir / 'training_targets.npz')})
                print(f'{dataset} seed={seed} B={budget}: fitted 8 arms/tracks with C={cell["source_selected_C"]}', flush=True)
    require(len(pending) == protocol['model_rows'], 'Incomplete mechanism model grid')
    save_json(output / 'predictions_manifest.json', pending)
    return pending


def verify_parity(pending, prepared, protocol, output):
    checks = []
    for row in pending:
        if row['weighting'] != 'class_balanced' or row['arm'] not in ('original', 'full'):
            continue
        item = prepared[row['dataset']]
        source_dir = item['source'] / f"seed_{row['seed']}" / f"budget_{row['budget']}"
        source_method = 'Weak_Gold' if row['arm'] == 'original' else 'Repair_Gold'
        old = common.prediction_values(source_dir / f'{source_method}_test_predictions.csv', item['split']['test_ids'])
        new = common.prediction_values(artifact_path(row['prediction_file'], output), item['split']['test_ids'])
        require(np.array_equal(old, new), f'V2 endpoint prediction mismatch: {row["prediction_file"]}')
        checks.append({key: row[key] for key in ('dataset', 'seed', 'budget', 'C', 'weighting', 'arm')})
    require(len(checks) == protocol['endpoint_parities'], 'Missing endpoint parity checks')
    save_json(output / 'parity_verification.json', {'status': 'passed', 'checked_models': len(checks), 'checks': checks})
    return checks


def factorial(rows, protocol):
    expected = {(d, s, b, w, a) for d in protocol['datasets'] for s in protocol['seeds']
                for b in protocol['budgets'] for w in protocol['weightings'] for a in protocol['arms']}
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in ('dataset', 'seed', 'budget', 'weighting', 'arm'))
        require(key in expected and key not in indexed, f'Unexpected/duplicate model: {key}')
        require(np.isfinite(row['macro_f1']) and 0 <= row['macro_f1'] <= 1, 'Invalid macro-F1')
        indexed[key] = row
    require(set(indexed) == expected and len(rows) == protocol['model_rows'], 'Incomplete factorial grid')
    result = []
    for dataset in protocol['datasets']:
        for seed in protocol['seeds']:
            for budget in protocol['budgets']:
                cell_c = {indexed[(dataset, seed, budget, w, a)]['C'] for w in protocol['weightings'] for a in protocol['arms']}
                require(len(cell_c) == 1, 'C differs across arms/weightings')
                for weighting in protocol['weightings']:
                    f00, f10, f01, f11 = [indexed[(dataset, seed, budget, weighting, a)]['macro_f1'] for a in ARMS]
                    result.append({'dataset': dataset, 'seed': seed, 'budget': budget, 'C': next(iter(cell_c)),
                        'weighting': weighting, 'F00': f00, 'F10': f10, 'F01': f01, 'F11': f11,
                        'total': f11 - f00, 'old_without_new': f10 - f00, 'new_without_old': f01 - f00,
                        'old_with_new': f11 - f01, 'new_with_old': f11 - f10,
                        'interaction': f11 - f10 - f01 + f00})
    require(len(result) == protocol['factorial_rows'], 'Incorrect factorial block count')
    return result


def main(argv=None):
    parser = common.parser()
    parser.description = __doc__
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new/empty output directory; existing evidence is preserved')
    protocol = load_protocol()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_json(output / 'status.json', {'status': 'running', 'started_utc': common.utc()})
    try:
        prepared = {d: common.prepare_dataset(d, getattr(args, f'{d}_input'), getattr(args, f'{d}_data'), protocol)
                    for d in protocol['datasets']}
        require(prepared['sms']['config']['source_sha256'] == prepared['agnews']['config']['source_sha256'],
                'Source experiment implementations differ between datasets')
        paths = {path: digest for item in prepared.values() for path, digest in item['input_sha256'].items()}
        sources = {relative: common.sha(ROOT / relative) for relative in prepared['sms']['config']['source_sha256']}
        for path in (Path(__file__), PROTOCOL_PATH, Path(common.__file__), ROOT / 'project/summarize_budget_v2.py'):
            sources[path.relative_to(ROOT).as_posix()] = common.sha(path)
        save_json(output / 'config.json', {'protocol_version': VERSION, 'protocol': protocol, 'arguments': {k: repo_relative(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'source_sha256': sources, 'input_sha256': paths, 'environment': environment_record(),
            'new_label_queries': 0, 'rule_refits': 0, 'label_model_refits': 0, 'new_C_selections': 0,
            'started_utc': common.utc()})
        shutil.copyfile(PROTOCOL_PATH, output / 'protocol_snapshot.json')
        for dataset, item in prepared.items():
            destination = output / 'source_snapshots' / dataset
            destination.mkdir(parents=True)
            for name in ('config.json', 'protocol_snapshot.json', 'status.json', 'split.json'):
                shutil.copyfile(item['source'] / name, destination / name)
        pending = fit_all(prepared, protocol, output)
        verify_parity(pending, prepared, protocol, output)
        rows = common.evaluate(pending, prepared, protocol, output)
        contrasts = factorial(rows, protocol)
        for path, digest in paths.items():
            require(common.sha(path) == digest, f'Source input changed during replay: {path}')
        for relative, digest in sources.items():
            require(common.sha(ROOT / relative) == digest, f'Implementation changed during replay: {relative}')
        for name, values in (('results', rows), ('factorial', contrasts)):
            save_json(output / f'{name}.json', values)
            common.write_csv(output / f'{name}.csv', values)
        save_json(output / 'status.json', {'status': 'completed', 'result_rows': len(rows),
            'factorial_rows': len(contrasts), 'new_label_queries': 0, 'elapsed_seconds': time.perf_counter() - started,
            'completed_utc': common.utc(), 'all_source_inputs_unchanged': True})
        print(f'Saved {len(rows)} model results and {len(contrasts)} factorial blocks to {output}', flush=True)
        return rows
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
            'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
