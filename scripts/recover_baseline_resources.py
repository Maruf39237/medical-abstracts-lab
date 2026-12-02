"""Verify baseline parameter counts locally, without training, inference or downloads."""
import hashlib
import json
from pathlib import Path
import sys
import os
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

from utils.common import ROOT, catalog, inside
from utils.supplemental import baseline_recovery, training_history_source, training_history, advanced_metrics, training_values


def main():
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForSequenceClassification
    output = ROOT / 'config/supplemental_verified_parameters.json'
    if output.is_file():
        try:
            verified = json.loads(output.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            verified = {}
    else:
        verified = {}
    if not isinstance(verified, dict):
        verified = {}
    rows = [r for r in catalog()['models'] if r['method']=='baseline' and r['architecture']!='BioMedBERT-LoRA']
    failures = []
    for row in rows:
        arch = row['architecture']
        verified.pop(row['id'], None)
        try:
            record = baseline_recovery(row)
            if not record:
                raise ValueError('No matching notebook recovery record')
            model_dir = inside(row['model_path'])
            config_path = model_dir / 'config.json'
            config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
            if config.num_labels != 5:
                raise ValueError('Expected five classification labels')
            with init_empty_weights():
                model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=False)
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            del model
            expected = record['parameter_reference']
            if total != expected or trainable != expected:
                raise ValueError(f'Local counts {total}/{trainable} do not match same-model reference {expected}; not imported')
            verified[row['id']] = {
                'model_id': record['model_id'],
                'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
                'total_parameters': total,
                'trainable_parameters': trainable,
                'trainable_percent': 100.0 * trainable / total,
                'source': 'Local saved baseline config, meta-device model construction, matched against all six Notebook 04 same-model runs. Baseline Notebook 02 uses full fine-tuning; not a historical measurement.'
            }
            print(f'{arch}: parameter counts verified ({total:,})')
        except Exception as exc:
            failures.append(arch)
            print(f'{arch}: parameter verification unavailable: {exc}')
    if rows:
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(verified, indent=2) + '\n', encoding='utf-8')
        tmp.replace(output)
    all_rows = catalog()['models']
    print('\nCoverage from current local project:')
    print('History:', sum(not training_history(r).empty for r in all_rows), '/', len(all_rows))
    print('Validation accuracy:', sum(advanced_metrics(r)[0].get('validation_accuracy') is not None for r in all_rows), '/', len(all_rows))
    for key in ('total_parameters','trainable_parameters','epochs_completed','peak_gpu_memory_mb','elapsed_minutes_this_session','model_files_mb'):
        print(key + ':', sum(training_values(r).get(key) is not None for r in all_rows), '/', len(all_rows))
    for row in rows:
        print(row['architecture'] + ': ' + training_history_source(row))
    if failures:
        print('Unverified counts remain Unavailable; no estimates were written.')
        return 1
    return 0 if len(rows) == 5 else 1


if __name__ == '__main__':
    sys.exit(main())
