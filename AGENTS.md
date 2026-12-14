# Movie & TV Recommender

Rate movies/TV → ranked recs. EASE model runs fully in the browser; no backend. Python 3.14 (`.venv`; CI 3.15) for training/export, vanilla JS site in `docs/`. GitHub Pages serves `main` `/docs`: push to main = deploy.

## Commands
- Setup: `cd ~/Documents/Github/movie-tv-recommender && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Tests: `.venv/bin/python -m unittest discover -s tests` (stdlib `unittest`, pytest not installed). Add new tests there, or add `pytest` to `requirements.txt` in the same change.
- Quick check: `.venv/bin/python -m py_compile scripts/*.py recsys/*.py`
- Preview: `cd ~/Documents/Github/movie-tv-recommender && python3 -m http.server 8000 -d docs` → rate a few movies + shows, try All/Movies/TV.
- Visual check: `mobile-check ~/Documents/Github/movie-tv-recommender/docs`

## Rules
- MovieLens license forbids redistribution: never commit raw ratings. `data/` and `artifacts/` are gitignored and usually absent.
- Heavy steps (leave to CI unless asked): `download_data.py` (~1 GB), `evaluate.py`, `tune.py`, `export_model.py` (lots of RAM, minutes-hours). Never run them for a UI change.
- Committed by bots: everything under `docs/data/` (monthly `.github/workflows/refresh.yml`). `git pull --rebase` first; regenerate with the scripts, never hand-edit.
- Secrets: `TMDB_API_KEY` (env var locally, repo secret in CI) for `fetch_posters.py`, `fetch_tv.py`, `build_bridge.py`. If unset, skip those steps and say so.

## Edit together
- `docs/data/movies.json` or `docs/data/tv.json` changes → rebuild `docs/data/bridge.bin` (`scripts/build_bridge.py`; its header has catalog checksums, a mismatched bridge is ignored by the site).
- `POP_GAMMA` in `docs/hybrid.js` ↔ `scripts/build_bridge.py`.
- Any change to a `docs/*.js` or `docs/style.css` → bump its `?v=N` in `docs/index.html`.
- Model params live in `scripts/evaluate.py` `MODELS`; README results table ← `results/results.json` (`python scripts/check_docs.py` fails on drift; CI runs it).

## Site files
- `docs/recommender.js` EASE (movies), `docs/tv.js` TV via TMDB rec links, `docs/hybrid.js` blends both + bridge (movie-only ratings ⇒ exactly the EASE ranking), `docs/app.js` UI.
- Ratings in localStorage keys `ratings` / `tvRatings`; both always count, the All/Movies/TV switch only filters.

Done when: page loads, recs appear after rating, `mobile-check` passes at 375px.
