# Publishing StrataCog to GitHub

Your local repository at `stratacog_repo/` is already initialized on branch `main`, verified (`44/44` tests passing), clean of host-specific paths or caches, and tagged `v0.1.0`.

## 1. Create an Empty GitHub Repository

1. Sign in to GitHub and create a new repository named **`stratacog`** (under your user or organization).
2. Leave **"Add a README"**, **".gitignore"**, and **"Choose a license"** **unchecked** (they are already committed locally).

## 2. Update Placeholder URLs (Optional)

Before or after pushing, replace `<your-username>` with your actual GitHub handle in:
- `pyproject.toml`
- `CITATION.cff`
- `CONTRIBUTING.md`
- `README.md`

If you edit them, commit the update:
```bash
git add pyproject.toml CITATION.cff CONTRIBUTING.md README.md
git commit -m "chore: set GitHub repository URLs"
```

## 3. Attach Remote & Push `main` + Tag `v0.1.0`

Using SSH (recommended):
```bash
git remote add origin git@github.com:<your-username>/stratacog.git
git push -u origin main
git push origin v0.1.0
```

Or using HTTPS:
```bash
git remote add origin https://github.com/<your-username>/stratacog.git
git push -u origin main
git push origin v0.1.0
```

## 4. Verify CI & Publish GitHub Release

1. Open the **Actions** tab on GitHub and confirm the `CI` workflow passes on Python `3.11` and `3.12`.
2. Open **Releases → Draft a new release**, select tag `v0.1.0`, set title `StrataCog v0.1.0`, paste the notes from `CHANGELOG.md`, and click **Publish release**.
