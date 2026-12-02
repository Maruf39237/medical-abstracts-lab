import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]


def main():
    from datasets import load_dataset

    catalog = json.loads((ROOT / 'config/catalog.json').read_text(encoding='utf-8-sig'))
    paths = [ROOT / 'Results' / group / 'tables/label_map.json' for group in ('Improvement_Results', 'Baseline_Results')]
    maps = [json.loads(p.read_text(encoding='utf-8-sig')) for p in paths if p.is_file()]
    if not maps:
        raise ValueError('Exported label_map.json not found.')
    mappings = []
    for m in maps:
        original = m.get('original_to_id') or m.get('original_label_to_model_id')
        if not original:
            raise ValueError('Original label mapping missing.')
        mappings.append({int(k): str(m['id2label'][str(v)]).strip().casefold() for k, v in original.items()})
    mapping = mappings[0]
    if any(m != mapping for m in mappings) or set(mapping.values()) != {str(x).strip().casefold() for x in catalog['labels']}:
        raise ValueError('Saved label maps disagree with catalog.')
    ds = load_dataset('TimSchopf/medical_abstracts', split='test', streaming=True)
    rows = []
    for source_index, item in enumerate(ds):
        label = mapping[int(item['condition_label'])]
        text = str(item['medical_abstract'] or '').strip()
        if text:
            rows.append({'index': len(rows), 'source_index': source_index, 'text': text, 'label': label})
    if not rows:
        raise ValueError('No usable test rows.')
    counts = Counter(r['label'] for r in rows)
    for model in catalog['models']:
        expected = model.get('metrics', {}).get('test_cases')
        if expected is not None and int(expected) != len(rows):
            raise ValueError(f"Test count mismatch: {model['id']}: {expected} vs {len(rows)}")
        for cls in model.get('classes', []):
            if counts[str(cls['class']).strip().casefold()] != int(cls['support']):
                raise ValueError(f"Test class support mismatch: {model['id']}")
    out = ROOT / 'Results/EDA/tables/test_abstracts.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['index', 'source_index', 'text', 'label'])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)
    print(f'Exported {len(rows)} official test abstracts: {out}')
    print(dict(counts))


if __name__ == '__main__':
    main()
