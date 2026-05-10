# GitHub Publication Guide

This repository can be public, but only if publication happens through Git so
ignored directories are excluded.

## Safe Publication Checklist

Run before the first public push:

```bash
python -m pytest -q
python scripts/check_artifacts.py
git status --short --ignored
```

Expected ignored paths include:

- `references/repos/`
- `outputs/`
- `.pytest_cache/`
- `__pycache__/`
- `src/*.egg-info/`

Do not zip the whole working directory for publication. That would include
ignored scratch references and caches.

## Recommended Public Repo Settings

- Visibility: public
- Default branch: `main`
- Issues: enabled
- Pull requests: enabled
- Wiki: disabled unless needed
- Discussions: optional
- Secret scanning: enabled if available
- Branch protection: require PR review once collaborators join

## Initial Publication Commands

Use the directory name as the default repo name unless a different name is
chosen.

```bash
git add .
git commit -m "Scaffold AF-PT experiment pipeline"
gh repo create LLM_Agency --public --source=. --remote=origin --push
```

If the repository already exists:

```bash
gh repo edit Suke-go/LLM_Agency --visibility public
git remote add origin git@github.com:Suke-go/LLM_Agency.git
git push -u origin main
```

## Issue Workflow

Use labels:

- `data`
- `study1`
- `gpu`
- `intervention`
- `study2`
- `study3`
- `analysis`
- `qa`
- `docs`

Each issue should name the gate it supports: preflight, Study 1 pilot, Study 2
main, Study 3 evaluation, or strict artifact acceptance.
