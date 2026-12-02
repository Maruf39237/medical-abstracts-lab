"""Read-only verification of the uploaded model revision against local artifacts."""
import hashlib
from pathlib import Path
from huggingface_hub import HfApi
from scripts.upload_models_hf import plan

REPO = 'Maruf39237/medical-abstracts-lab-models'
REVISION = 'c1c930dd5cadc656c90140f40124b166f4eaac3f'


def digest(path, algorithm, git_blob=False):
    h = hashlib.new(algorithm)
    if git_blob:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    models, selected = plan(Path.cwd())
    api = HfApi()
    info = api.repo_info(REPO, repo_type='model')
    remote = {f.path: f for f in api.list_repo_tree(REPO, repo_type='model', revision=REVISION, recursive=True) if hasattr(f, 'size')}
    expected = {'Models/' + p for p in selected}
    extras = sorted(p for p in remote if p.startswith('Models/') and p not in expected)
    issues = []
    size_matches = hash_matches = lfs_matches = git_matches = 0
    for p, size in sorted(selected.items()):
        entry = remote.get('Models/' + p)
        if entry is None or entry.size != size:
            issues.append(f'MISSING OR SIZE MISMATCH: {p}')
            continue
        size_matches += 1
        lfs = getattr(entry, 'lfs', None)
        if lfs is not None:
            sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
            actual = digest(models / p, 'sha256')
            is_lfs = True
        else:
            sha = getattr(entry, 'blob_id', None)
            actual = digest(models / p, 'sha1', git_blob=True)
            is_lfs = False
        if not sha or actual.lower() != sha.lower():
            issues.append(f'HASH MISSING OR MISMATCH: {p}')
            continue
        hash_matches += 1
        lfs_matches += int(is_lfs)
        git_matches += int(not is_lfs)
    print('\n=== HUGGING FACE VERIFICATION ===')
    print(f'Repository: {REPO}; private: {info.private}')
    print(f'Checked revision: {REVISION}')
    print(f'Current HEAD: {info.sha}')
    print(f'Expected artifacts: {len(expected)}; remote model files: {sum(p.startswith("Models/") for p in remote)}')
    print(f'Size match: {size_matches}/{len(expected)}')
    print(f'Hash match: {hash_matches}/{len(expected)} (LFS SHA-256: {lfs_matches}; Git blob SHA-1: {git_matches})')
    print(f'Local bytes: {sum(selected.values()):,}')
    print(f'Remote expected bytes: {sum(remote[p].size for p in expected if p in remote):,}')
    print(f'Unexpected model files: {len(extras)}')
    for p in extras:
        print('EXTRA:', p)
    if info.sha != REVISION:
        issues.append('Current HEAD differs from checked revision.')
    if not info.private:
        issues.append('Repository is not private.')
    if extras:
        issues.append('Unexpected files under Models/.')
    for issue in issues:
        print(issue)
    if issues:
        raise SystemExit('VERIFICATION FAILED: review issues above.')
    print('REMOTE METADATA HASH VERIFICATION PASSED. Fresh download and inference still need testing.')


if __name__ == '__main__':
    main()
