## Summary
Describe what this PR changes and why.

## Checklist
- [ ] All existing and new tests pass (`pytest -q`).
- [ ] All bundled configs validate (`stratacog validate`).
- [ ] No `eval()`, `exec()`, or unsafe YAML loading was introduced.
- [ ] Core stage invariants remain intact (`1-signifier/cell`, `cliff_violations == 0`, `C1Snapshot` read-only, bounded Stage 4 timeout).
