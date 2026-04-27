# Contributing to MultiModal Assistant

Thank you for your interest in contributing! This document explains how to get started.

## Development Setup

```bash
git clone https://github.com/your-org/multimodal-assistant.git
cd multimodal-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Coding Standards

- Python 3.10+ with full type annotations
- `ruff` for linting and formatting (`ruff check src/ && ruff format src/`)
- `mypy` for type checking (`mypy src/`)
- All public functions must have docstrings
- Line length: 100 characters

## Adding a New Backend

1. Create `src/models/your_backend.py` implementing `BaseMultiModalModel`
2. Register it in `src/core/router.py` inside `build_router_from_config`
3. Add an entry to `configs/config.example.yaml`
4. Document it in `docs/BACKENDS.md`
5. Add unit tests in `tests/unit/test_your_backend.py`

## Pull Request Process

1. Fork the repo and create a branch: `git checkout -b feat/your-feature`
2. Make your changes with tests
3. Ensure all checks pass: `pytest tests/unit && ruff check src/`
4. Write a clear PR description explaining what and why
5. Reference any related issues

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation only
- `test:` adding tests
- `refactor:` code change that neither fixes a bug nor adds a feature
