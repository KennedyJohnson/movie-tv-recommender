# Movie Recommender

Rate movies → ranked recs. EASE model runs fully in the browser; no backend. Python 3.14 (`.venv`; CI 3.15) for training/export, vanilla JS site in `docs/`. GitHub Pages serves `main` `/docs`: push to main = deploy.

## Commands
- Setup: `cd ~/Documents/Github/movie-tv-recommender && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Tests: `.venv/bin/python -m unittest discover -s tests` (stdlib `unittest`, pytest not installed). Add new tests there, or add `pytest` to `requirements.txt` in the same change.
- Quick check: `.venv/bin/python -m py_compile scripts/*.py recsys/*.py`
- Preview: `cd ~/Documents/Github/movie-tv-recommender && python3 -m http.server 8000 -d docs` → rate a few movies, open For you.
- Visual check: `mobile-check ~/Documents/Github/movie-tv-recommender/docs`

## Rules
- MovieLens license forbids redistribution: never commit raw ratings. `data/` and `artifacts/` are gitignored and usually absent.
- Heavy steps (leave to CI unless asked): `download_data.py` (~1 GB), `evaluate.py`, `tune.py`, `export_model.py` (lots of RAM, minutes-hours). Never run them for a UI change.
- Committed by bots: everything under `docs/data/` (monthly `.github/workflows/refresh.yml`). `git pull --rebase` first; regenerate with the scripts, never hand-edit.
- Secrets: `TMDB_API_KEY` (env var locally, repo secret in CI) for `fetch_posters.py`. If unset, skip that step and say so.

## Edit together
- Any change to a `docs/*.js` or `docs/style.css` → bump its `?v=N` in `docs/index.html`.
- Model params live in `scripts/evaluate.py` `MODELS`; README results table ← `results/results.json` (`python scripts/check_docs.py` fails on drift; CI runs it).

## Site files
- `docs/recommender.js` EASE model plus the movie catalog helpers (popular, search, similar, genres), `docs/app.js` UI.
- Ratings live in localStorage key `ratings` (`{movieId: stars}`).

Done when: page loads, recs appear after rating, `mobile-check` passes at 375px.
