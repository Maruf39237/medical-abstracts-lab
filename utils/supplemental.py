import json
import numpy as np
import pandas as pd
from utils.common import ROOT, inside, num

EDA = ROOT / 'Results/EDA'
BASE = ROOT / 'Results/Baseline_Results/tables'
LORA = ROOT / 'Results/LoRA_Results/tables'
IMP = ROOT / 'Results/Improvement_Results'
AUDIT = ROOT / 'Results/Reports/File04_Export_Audit'

ADVANCED = {
    'weighted_f1': 'Weighted F1', 'weighted_precision': 'Weighted precision',
    'weighted_recall': 'Weighted recall', 'micro_f1': 'Micro-F1',
    'macro_average_precision_ovr': 'Macro average precision (OvR)',
    'macro_specificity': 'Macro specificity', 'matthews_corrcoef': 'MCC',
    'cohen_kappa': "Cohen's Kappa", 'log_loss': 'Log loss',
    'validation_accuracy': 'Validation accuracy'
}
FRACTIONS = set(ADVANCED) - {'matthews_corrcoef', 'cohen_kappa', 'log_loss'}
TRAINING = {
    'num_train': 'Training samples', 'num_validation': 'Validation samples', 'num_test': 'Test samples',
    'max_length': 'Max tokens', 'epochs_configured': 'Epochs configured', 'epochs_completed': 'Epochs completed',
    'batch_size': 'Batch size', 'gradient_accumulation': 'Gradient accumulation',
    'effective_batch_size': 'Effective batch size (saved / configured)', 'total_parameters': 'Total parameters',
    'trainable_parameters': 'Trainable parameters', 'trainable_percent': 'Trainable (%)',
    'training_minutes': 'Training time (min)', 'elapsed_minutes_this_session': 'Elapsed time (min)',
    'peak_gpu_memory_mb': 'Peak GPU allocated (MiB)', 'model_files_mb': 'Saved model files (MiB)'
}


def csv_file(path):
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame()


def json_file(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return default


def experiment_dir(row):
    return IMP / 'experiments' / row['method'] / row['architecture']


def is_lora_baseline(row):
    return row['method'] == 'baseline' and row['architecture'] == 'BioMedBERT-LoRA'


def raw_metrics(row):
    # Only supplement valid catalog entries; do not restore rejected rankings.
    if not row.get('metrics'):
        return {}
    if is_lora_baseline(row):
        path = inside(row['metric_source'])
        raw = json_file(path, {})
    elif row['method'] == 'baseline':
        raw = json_file(inside(row['model_path']) / 'metrics.json', {})
        if not raw:
            raw = next((r for r in json_file(BASE / 'model_comparison.json', [])
                        if r.get('model_name') == row['architecture']), {})
    else:
        raw = json_file(experiment_dir(row) / 'metrics.json', {})
    if not isinstance(raw, dict) or raw.get('status', 'success') != 'success':
        return {}
    for key in ('accuracy', 'macro_f1'):
        a, b = num(raw.get(key)), num(row['metrics'].get(key))
        if a is not None and b is not None and abs(a-b) > 0.0002:
            return {}
    if raw.get('model_name', row['architecture']) != row['architecture']:
        return {}
    if row['method'] != 'baseline' and raw.get('method_id') != row['method']:
        return {}
    return raw


def prediction_path(row):
    if is_lora_baseline(row):
        if 'fp16' in row.get('metric_source', '').lower():
            return LORA / 'fp16_test_predictions.csv'
        return LORA / 'test_predictions.csv'
    if row['method'] == 'baseline':
        return BASE / 'test_predictions' / f"{row['architecture']}_test_predictions.csv"
    return experiment_dir(row) / 'test_predictions.csv'


def matrix_metrics(matrix):
    if matrix is None: return {}
    cm = np.asarray(matrix, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not cm.size or not cm.sum():
        return {}
    n = cm.sum(); tp = np.diag(cm); actual = cm.sum(axis=1); predicted = cm.sum(axis=0)
    tn = n - actual - predicted + tp
    negatives = n - actual
    denom = np.sqrt((n*n - np.dot(predicted, predicted)) * (n*n - np.dot(actual, actual)))
    expected = np.dot(actual, predicted) / (n*n)
    acc = tp.sum()/n
    return {
        'micro_f1': float(acc),
        'macro_specificity': float(np.mean(np.divide(tn, negatives, out=np.zeros_like(tn), where=negatives != 0))),
        'matthews_corrcoef': float((tp.sum()*n - np.dot(actual, predicted))/denom) if denom else None,
        'cohen_kappa': float((acc-expected)/(1-expected)) if expected != 1 else None
    }


def saved_log_loss(row):
    p = prediction_path(row)
    # Read only the label and probability columns needed for this metric.
    # Keep CSV column order and the original first-match rule below.
    label_columns = {'true_label_id', 'predicted_label_id'}
    prefixes = tuple(f'probability_{i}_' for i in range(len(row['label_map'])))
    exact_columns = {f'probability_{i}' for i in range(len(row['label_map']))}
    try:
        frame = pd.read_csv(p, usecols=lambda c: c in label_columns or c in exact_columns or c.startswith(prefixes))
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    cols = [next((c for c in frame.columns if c == f'probability_{i}' or c.startswith(f'probability_{i}_')), None) for i in range(len(row['label_map']))]
    if frame.empty or None in cols or not {'true_label_id','predicted_label_id'} <= set(frame.columns):
        return None
    try:
        actual = frame['true_label_id'].to_numpy(dtype=int)
        predicted = frame['predicted_label_id'].to_numpy(dtype=int)
        scores = frame[cols].to_numpy(dtype=float)
        n = len(cols)
        if ((actual < 0) | (actual >= n) | (predicted < 0) | (predicted >= n)).any():
            return None
        cm = np.zeros((n,n), dtype=int); np.add.at(cm, (actual,predicted), 1)
        if not np.array_equal(cm, row.get('confusion_matrix')) or not np.isfinite(scores).all() or (scores < 0).any() or not np.allclose(scores.sum(axis=1),1,atol=1e-5):
            return None
        return float(-np.log(np.clip(scores[np.arange(len(actual)),actual], np.finfo(float).eps,1)).mean())
    except (ValueError, TypeError, KeyError):
        return None


def baseline_recovery(row):
    if row.get('method') != 'baseline' or is_lora_baseline(row):
        return {}
    records = json_file(ROOT / 'config/supplemental_baseline_recovery.json', {})
    record = records.get(row['architecture'], {})
    best = num(row.get('metrics', {}).get('validation_macro_f1'))
    ref = num(record.get('baseline_validation_macro_f1'))
    if best is None or ref is None or abs(best-ref) > 1e-7:
        return {}
    return record


def verified_baseline_parameters(row):
    record = baseline_recovery(row)
    if not record:
        return {}
    path = inside(row['model_path']) / 'config.json'
    verified = json_file(ROOT / 'config/supplemental_verified_parameters.json', {}).get(row['id'], {})
    try:
        import hashlib
        if hashlib.sha256(path.read_bytes()).hexdigest() != verified.get('config_sha256'):
            return {}
    except OSError:
        return {}
    if verified.get('model_id') != record.get('model_id'):
        return {}
    if verified.get('total_parameters') != record.get('parameter_reference') or verified.get('trainable_parameters') != record.get('parameter_reference'):
        return {}
    return verified


def advanced_metrics(row):
    raw = raw_metrics(row)
    if not raw:
        return {}, []
    values = {k: num(raw.get(k)) for k in ADVANCED}
    derived = []
    if values['validation_accuracy'] is None:
        hist = training_history(row)
        best = num(row['metrics'].get('validation_macro_f1'))
        if best is not None and {'eval_macro_f1','eval_accuracy'} <= set(hist.columns):
            matches = hist.loc[pd.to_numeric(hist['eval_macro_f1'], errors='coerce').sub(best).abs() < 1e-7, 'eval_accuracy'].dropna()
            if not matches.empty:
                values['validation_accuracy'] = num(matches.iloc[0])
                derived.append('validation_accuracy')
        if values['validation_accuracy'] is None:
            recovered = num(baseline_recovery(row).get('validation_accuracy'))
            if recovered is not None:
                values['validation_accuracy'] = recovered
                derived.append('validation_accuracy')
    for k,v in matrix_metrics(row.get('confusion_matrix', [])).items():
        if values.get(k) is None and v is not None:
            values[k] = v; derived.append(k)
    if values['log_loss'] is None:
        v = saved_log_loss(row)
        if v is not None:
            values['log_loss'] = v; derived.append('log_loss')
    return values, derived


def original_training_history(row):
    if is_lora_baseline(row):
        p = LORA / 'training_history.json'
    elif row['method'] == 'baseline':
        p = inside(row['model_path']) / 'training_history.json'
    else:
        p = experiment_dir(row) / 'training_history.json'
    raw = json_file(p, [])
    if isinstance(raw, dict): raw = raw.get('log_history', [])
    return pd.DataFrame(raw) if isinstance(raw, list) else pd.DataFrame()


def training_history(row):
    original = original_training_history(row)
    if not original.empty:
        return original
    return pd.DataFrame(baseline_recovery(row).get('history', []))


def training_history_source(row):
    if not original_training_history(row).empty:
        return 'Original saved training history'
    if baseline_recovery(row).get('history'):
        return 'Recovered epoch summary from Notebook 02 (six-decimal display precision; not the full original log)'
    return 'Unavailable'


def training_metadata_source(row):
    if row.get('method') != 'baseline':
        return 'Saved Notebook 04 metrics'
    if is_lora_baseline(row):
        return 'Saved Notebook 03 metrics and console output; file size refers to merged FP16 model + tokenizer'
    source = training_history_source(row)
    if verified_baseline_parameters(row):
        source += '; parameter count reconstructed from verified local config'
    elif all(num(raw_metrics(row).get(k)) is not None for k in ('total_parameters', 'trainable_parameters')):
        source += '; saved parameter counts'
    else:
        source += '; local parameter verification pending'
    return source


def training_missing_label(row, key):
    if row.get('method') == 'baseline' and key in ('peak_gpu_memory_mb','elapsed_minutes_this_session'):
        return 'Not recorded'
    return 'Unavailable'


def training_values(row):
    raw = raw_metrics(row)
    if not raw:
        return {}
    out = {k: num(raw.get(k)) for k in TRAINING}
    out['training_minutes'] = num(raw.get('training_minutes_this_session', raw.get('training_minutes')))
    out['gradient_accumulation'] = num(raw.get('gradient_accumulation', raw.get('gradient_accumulation_steps')))
    out['max_length'] = num(raw.get('max_length', row.get('max_length')))
    if is_lora_baseline(row):
        # Notebook 03 saved console output and training history, including rounded merged FP16 size.
        baseline = json_file(ROOT / 'config/supplemental_lora_training.json', {})
        for k in TRAINING:
            if out[k] is None: out[k] = num(baseline.get(k))
    verified = verified_baseline_parameters(row)
    for k in ('total_parameters', 'trainable_parameters', 'trainable_percent'):
        if out[k] is None: out[k] = num(verified.get(k))
    hist = training_history(row)
    if row['method'] == 'baseline' and not is_lora_baseline(row) and out['effective_batch_size'] is None:
        # Notebook 02 records an effective batch of 16 for its standard baselines.
        if out['batch_size'] == 8 and out['gradient_accumulation'] == 2:
            out['effective_batch_size'] = 16.0
    if not hist.empty:
        if out['epochs_completed'] is None and 'epoch' in hist:
            out['epochs_completed'] = num(pd.to_numeric(hist['epoch'], errors='coerce').max())
        if out['training_minutes'] is None and 'train_runtime' in hist:
            runtimes = pd.to_numeric(hist['train_runtime'], errors='coerce').dropna()
            runtime = num(runtimes.iloc[-1]) if not runtimes.empty else None
            if runtime is not None: out['training_minutes'] = runtime/60
    return out


def token_audit(rows):
    records = []
    for row in rows:
        if row['method'] == '03_max_length':
            raw = json_file(experiment_dir(row) / 'token_length_audit.json', {})
            if raw: records.append({'Architecture': row['architecture'], **raw})
    return pd.DataFrame(records)
