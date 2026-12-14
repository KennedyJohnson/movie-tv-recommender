# Movie & TV Recommender

Rate movies and TV shows → ranked recs. The movie EASE model runs fully in the browser; no backend. TV picks use content similarity over TVmaze metadata. Python 3.14 (`.venv`; CI 3.15) for training/export, vanilla JS site in `docs/`. GitHub Pages serves `main` `/docs`: push to main = deploy.

## Commands
- Setup: `cd ~/Documents/Github/movie-tv-recommender && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
- Tests: `.venv/bin/python -m unittest discover -s tests` (stdlib `unittest`, pytest not installed; includes the schema checks with good + corrupt fixtures). Check a committed export without data: `.venv/bin/python -m recsys.validate docs/data` (CI runs it; the input checks need `data/` and run in the refresh).
- Quick check: `.venv/bin/python -m py_compile scripts/*.py recsys/*.py`
- Preview: `cd ~/Documents/Github/movie-tv-recommender && python3 -m http.server 8000 -d docs` → rate a few movies or shows, open For you.
- Visual check: `mobile-check ~/Documents/Github/movie-tv-recommender/docs`

## Rules
- MovieLens license forbids redistribution: never commit raw ratings. `data/` and `artifacts/` are gitignored and usually absent.
- Heavy steps (leave to CI unless asked): `download_data.py` (~1 GB), `evaluate.py`, `tune.py`, `export_model.py` (lots of RAM, minutes-hours). Never run them for a UI change.
- Committed by bots: everything under `docs/data/` (monthly `.github/workflows/refresh.yml`). `git pull --rebase` first; regenerate with the scripts, never hand-edit.
- Secrets: `TMDB_API_KEY` (env var locally, repo secret in CI) for `fetch_posters.py`. If unset, skip that step and say so.
- TV data comes from the TVmaze API (no key), Wikipedia lead extracts (CC BY-SA 4.0) and Wikidata facts (CC0): keep the TVmaze/Wikipedia credits and links, keep derived TV data under CC BY-SA 4.0, and never mix TMDB metadata into `tv.json`, `tv_similar.bin` or `bridge.bin`. TMDB is only for movie poster paths hotlinked from its image CDN.
- `scripts/download_data.py` also exports the MovieLens tag genome (`genome-tags.parquet`, `genome-scores.parquet`) for `build_bridge.py` when present in the dataset; raw files stay in gitignored `data/`.

## Edit together
- Any change to a `docs/*.js` or `docs/style.css` → bump its `?v=N` in `docs/index.html`.
- Model params live in `scripts/evaluate.py` `MODELS`; README results table ← `results/results.json` (`python scripts/check_docs.py` fails on drift; CI runs it).

## Site files
- `docs/recommender.js` EASE model plus the movie catalog helpers, `docs/tv.js` TV content-similarity scoring, `docs/hybrid.js` blends and mixes movies + TV, `docs/app.js` UI.
- `scripts/fetch_tv.py` builds `docs/data/tv.json` and `data/tv_meta.json` from the TVmaze show index plus cached cast/crew credits (`data/tvmaze_credits.json`); `scripts/fetch_wiki.py` builds `data/wiki_meta.json` from Wikidata/Wikipedia (cache `data/wiki_cache.json`); `scripts/build_bridge.py` writes `docs/data/tv_similar.bin` (show↔show) and `docs/data/bridge.bin` (movie↔TV) from MovieLens (incl. tag genome) + TVmaze + Wikipedia/Wikidata metadata.
- Ratings live in localStorage keys `ratings` and `tvRatings` (`{id: stars}` each).

Done when: page loads, the All / Movies / TV switch works, recs appear after rating movies or shows, `mobile-check` passes at 375px.

## When a check fails (source schema change, broken export)
- **Nothing half-updated is live.** `scripts/export_static.py` writes `docs/data.new/`, runs `recsys.validate.check_static()` and only then swaps entries into `docs/data/`. A failed export leaves the last published catalog and shards serving; `export_model.py` validates `artifacts/` before it is used.
- **Check order:** (1) `recsys/data.py` → `validate.check_inputs()` — a MovieLens field rename/empty parquet fails as `ratings.parquet: missing column(s) [...]`, a rating outside 0.5–5 as `rating range`; (2) `scripts/export_model.py` → `check_artifacts()` — wrong `kind`, `B_indptr` that disagrees with the indices/values, a column index past the catalog; (3) `scripts/export_static.py` → `check_static()` — `meta.json` keys, unique movie ids, plausible years/ratings, the expected number of shards where `size == 8 + 4*(rows+1) + 8*nnz` (a truncated download), sorted in-range column indices; (4) optional TV files — `tv.json` fields, and `tv_similar.bin` / `bridge.bin` header checksums, sizes and in-range indices vs the two catalogs.
- **Fix the mapping:** expected fields live in `recsys/data.py` and `recsys/validate.py` (`RATING_COLUMNS`, `MOVIE_COLUMNS`, `LINK_COLUMNS`, `MOVIE_KEYS`, `TV_KEYS`, `ARTIFACT_KEYS`). Update both plus `docs/recommender.js` / `docs/tv.js` if the site reads a new field. `build_bridge.py` treats the tag genome and `data/wiki_meta.json` as optional inputs and falls back to the other metadata when they are absent.
- **Rollback:** `git revert <data commit>` (refresh commits touch only `docs/data/`), or re-run the last green "Monthly model refresh" from Actions. Never hand-edit `docs/data/`.
- **Dependency drift:** CI installs `requirements.lock.txt` and runs weekly (Mondays). Dependabot is monthly with semver-major ignored; a major bump is a reviewed change.

