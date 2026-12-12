# Contributing to StrataCog

Thank you for your interest in contributing to **StrataCog**!

## Development Setup

```bash
git clone https://github.com/<your-username>/stratacog.git
cd stratacog
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests & Verification

```bash
# Run full unit & end-to-end test suite
pytest -q

# Validate every bundled config
for cfg in configs/*.yaml configs/*.toml; do
  stratacog validate "$cfg"
done

# Run all bundled examples
stratacog examples --run-all --output-root ./stratacog_examples_out
```

## Coding Standards

- **Zero unsafe dynamic evaluation:** All config expressions must pass through `stratacog.safe_expr.SafeExpression`. Never introduce `eval()`, `exec()`, or unsafe `yaml.load()`.
- **Preserve core invariants:**
  - Stage 1: 1-signifier-per-cell-body on `RelationNode`.
  - Stage 2: `cliff_violations == 0` (safety cliffs are never dropped in mini-batches).
  - Stage 3: Read-only `C1Snapshot` isolation (`c1_activation.setflags(write=False)`) and identity coherence `>= 0.85`.
  - Stage 4: Strict `max_iterations` timeout bound and white-noise rejection.
- Add tests under `tests/` for every new feature or bug fix and ensure `pytest -q` passes cleanly before opening a Pull Request.
