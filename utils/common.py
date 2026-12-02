from pathlib import Path
import json
import math
import os

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'config' / 'catalog.json'
REMOTE = ROOT / 'config' / 'remote_models.json'
ARCHITECTURES = ['BERT-Tiny', 'TinyBERT', 'DistilBERT', 'MiniLM', 'MobileBERT', 'BioMedBERT-LoRA']
METHODS = {'baseline': 'Original baseline', '01_sqrt_weights': 'Square Root Class Weight', '02_unweighted': 'Unweighted Cross-Entropy', '03_max_length': 'Maximum Token Length (512)', '04_more_epochs': 'Increased Epochs', '05_oversampling': 'Random Oversampling', '06_augmentation': 'Text Data Augmentation'}
CLASSES = ['neoplasms', 'digestive system diseases', 'nervous system diseases', 'cardiovascular diseases', 'general pathological conditions']
TIERS = {'BERT-Tiny':'Ultra lightweight','TinyBERT':'Lightweight','MiniLM':'Medium','MobileBERT':'Lightweight','DistilBERT':'Medium','BioMedBERT-LoRA':'Heavy'}
SCORES = {'validation_macro_f1':'Validation Macro-F1','accuracy':'Test accuracy','macro_f1':'Test Macro-F1','balanced_accuracy':'Balanced accuracy','macro_recall':'Macro recall','macro_precision':'Macro precision','macro_roc_auc_ovr':'ROC-AUC (OvR)','correct_cases':'Correct test cases'}

def read_json(path, default=None):
    if not path.is_file(): return default
    with path.open(encoding='utf-8-sig') as f: return json.load(f)

def num(x):
    try:
        n = float(x)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError): return None

def pct(x):
    return f'{x:.2%}' if x is not None else '—'

def inside(rel):
    p = (ROOT / rel).resolve()
    if not p.is_relative_to(ROOT): raise ValueError('Path outside project')
    return p

def catalog():
    return read_json(CATALOG, {'models':[], 'figures':[], 'samples':[], 'warnings':['Run python -m scripts.prepare_app first.']})

def remote_spec(row):
    cfg = read_json(REMOTE, {}) or {}
    return cfg.get('models', {}).get(row['id'])

def local_model_ready(row):
    folder = inside(row['model_path'])
    required = ['tokenizer.json', 'tokenizer_config.json']
    if row['model_type'] == 'lora_adapter':
        required += ['adapter_config.json', 'adapter_model.safetensors']
    else:
        required += ['config.json', 'model.safetensors']
    return all((folder / name).is_file() and
               (folder / name).stat().st_size > 0
               for name in required)

def available(row):
    return bool(row.get('artifact_ok') and
                (local_model_ready(row) or remote_spec(row)))

def ranked(rows, metric):
    return sorted((r for r in rows if num(r.get('metrics',{}).get(metric)) is not None), key=lambda r: r['metrics'][metric], reverse=True)
