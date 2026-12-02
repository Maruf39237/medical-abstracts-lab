"""Run from the project root. Dry run by default; never deletes local files."""
import argparse
import json
from pathlib import Path

ARTIFACT_NAMES = {
    'model.safetensors', 'adapter_model.safetensors', 'config.json',
    'adapter_config.json', 'tokenizer.json', 'tokenizer_config.json',
    'special_tokens_map.json', 'vocab.txt', 'README.md',
    'tokenizer.model', 'spiece.model', 'merges.txt',
}


def plan(root):
    root = root.resolve()
    models = (root / 'Models').resolve()
    rows = json.loads((root / 'config/catalog.json').read_text(encoding='utf-8-sig'))['models']
    if len(rows) != 42 or len({r['id'] for r in rows}) != 42:
        raise ValueError('Expected 42 unique catalog variants.')
    folders = [(r['id'], (root / r['model_path']).resolve(), r['model_type'] == 'lora_adapter') for r in rows]
    if len({p for _, p, _ in folders}) != 42:
        raise ValueError('Expected 42 distinct catalog model folders.')
    original = models / 'Medical_Abstracts_LoRA' / 'biomedbert_lora_adapter'
    if original.is_dir() and original.resolve() not in {p for _, p, _ in folders}:
        folders.append(('Original LoRA adapter (archive)', original.resolve(), True))
    selected = {}
    errors = []
    for label, folder, adapter in folders:
        if not folder.is_relative_to(models) or not folder.is_dir():
            errors.append(f'{label}: invalid or missing model folder {folder}')
            continue
        required = {'adapter_config.json', 'adapter_model.safetensors'} if adapter else {'config.json', 'model.safetensors'}
        required |= {'tokenizer.json', 'tokenizer_config.json'}
        missing = [name for name in sorted(required) if not (folder / name).is_file() or (folder / name).stat().st_size == 0]
        if missing:
            errors.append(f'{label}: missing/empty {missing}')
            continue
        files = [p for p in folder.iterdir() if p.is_file() and p.name in ARTIFACT_NAMES]
        for file in files:
            if not file.resolve().is_relative_to(models):
                raise ValueError(f'Artifact outside Models: {file}')
            selected[file.relative_to(models).as_posix()] = file.stat().st_size
        print(f'[READY] {label}: {len(files)} files; {sum(p.stat().st_size for p in files)/2**20:.2f} MiB')
    if errors:
        raise RuntimeError('\n'.join(errors))
    print(f'\nModel variants: 42/42; archive adapters: {len(folders)-42}')
    print(f'Upload files: {len(selected)}; total: {sum(selected.values())/2**30:.3f} GiB')
    print('Excluded: training histories, evaluation metrics, training_args.bin, ZIP backups, environment and caches.')
    return models, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upload', action='store_true', help='Actually upload to a private Hub model repository.')
    parser.add_argument('--repo', help='Optional owner/repository; default is your username/medical-abstracts-lab-models.')
    args = parser.parse_args()
    models, selected = plan(Path.cwd())
    if not args.upload:
        print('DRY RUN PASS. No upload and no local files changed.')
        return
    from huggingface_hub import HfApi
    api = HfApi()
    repo = args.repo or api.whoami()['name'] + '/medical-abstracts-lab-models'
    api.create_repo(repo_id=repo, repo_type='model', private=True, exist_ok=True)
    if not api.repo_info(repo_id=repo, repo_type='model').private:
        raise RuntimeError('Refusing to upload to a public repository. Use a private repository first.')
    print(f'Uploading to private model repo: {repo}', flush=True)
    commit = api.upload_folder(repo_id=repo, repo_type='model', folder_path=str(models),
                               path_in_repo='Models', allow_patterns=sorted(selected),
                               commit_message='Upload Medical Abstracts Lab trained model artifacts')
    revision = commit.oid
    remote_sizes = {f.path: f.size for f in api.list_repo_tree(repo_id=repo, repo_type='model',
                                                            revision=revision, recursive=True)
                    if hasattr(f, 'size')}
    issues = [p for p, size in selected.items() if remote_sizes.get('Models/' + p) != size]
    print(f'REMOTE SIZE MATCH: {len(selected)-len(issues)}/{len(selected)}')
    print(f'REPO: https://huggingface.co/{repo}')
    print(f'REVISION: {revision}')
    if issues:
        raise RuntimeError('Missing or size-mismatched remote files:\n' + '\n'.join(issues))
    print('UPLOAD AND REMOTE FILE SIZE CHECK PASSED. Keep local files; download/inference verification is still required.')


if __name__ == '__main__':
    main()
