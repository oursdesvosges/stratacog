# Publishing StrataCog to GitHub

Your local repository is initialized on branch `main`, verified (`44/44` tests passing), configured with remote `origin` pointing to `https://github.com/oursdesvosges/stratacog.git`, and tagged `v0.1.0`.

## 1. Create the Empty GitHub Repository

1. Open [https://github.com/new](https://github.com/new) while signed into **`oursdesvosges`**.
2. Set **Repository name** to **`stratacog`**.
3. Leave **"Add a README"**, **".gitignore"**, and **"Choose a license"** **unchecked** (they are already committed locally).
4. Click **Create repository**.

## 2. Push `main` and Tag `v0.1.0`

```bash
git push -u origin main
git push origin v0.1.0
```

Pushing `main` and `v0.1.0` automatically triggers all three GitHub Actions workflows:
1. **`CI`** (`.github/workflows/ci.yml`) — runs `pytest` on Python `3.11` and `3.12`, validates all 6 configs, and runs CLI smoke tests.
2. **`Benchmarks`** (`.github/workflows/benchmarks.yml`) — runs all 6 configurations, writes a Markdown benchmark summary table to the workflow summary, and uploads all generated PNGs, `report.md`, `results.json`, and `provenance.jsonl` as downloadable artifacts.
3. **`Release`** (`.github/workflows/release.yml`) — builds the Python wheel & sdist and publishes the **`StrataCog v0.1.0`** GitHub Release automatically when tag `v0.1.0` is pushed.
