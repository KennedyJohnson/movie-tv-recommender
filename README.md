# Movie & TV Recommender

Rate a few movies or TV shows and get a ranked list of what to watch next.

**Live demo:** https://kennedyjohnson.github.io/movie-tv-recommender/

This project builds on my senior capstone, DSCI 4093 ([code and notebooks](capstone/), [presentation slides](https://kennedyjohnson.github.io/DSCI%204093%20Presentation.pdf)), which compared eight recommender algorithms on MovieLens.

## Results

Latest MovieLens release: 33.8M ratings, filtered to 204,263 users and 23,426 movies with 20+ ratings each. 20% of each user's ratings are held out; a test movie rated 4★ or more counts as a hit.

| Model | RMSE ↓ | MAE ↓ | Precision@10 | Recall@10 | nDCG@10 | Catalog coverage |
|---|---|---|---|---|---|---|
| Popularity | – | – | 0.122 | 0.100 | 0.157 | 0.3% |
| Bias baseline (μ + b_u + b_i) | 0.856 | 0.651 | 0.001 | 0.000 | 0.002 | 0.1% |
| **SVDF (Funk SVD)** | **0.767** | **0.578** | 0.043 | 0.031 | 0.055 | 12.9% |
| PMF | 0.796 | 0.605 | 0.036 | 0.028 | 0.045 | 19.8% |
| Implicit ALS (defaults) | – | – | 0.227 | 0.225 | 0.302 | 11.5% |
| **Implicit ALS (tuned)** | – | – | 0.271 | 0.255 | 0.363 | 9.9% |
| **EASE** | – | – | **0.306** | **0.276** | **0.408** | 9.4% |
| BPR | – | – | 0.172 | 0.160 | 0.220 | 16.8% |

Raw numbers: [results/results.json](results/results.json).

- **SVDF predicts single ratings best** (lowest RMSE), matching the capstone.
- **Implicit-feedback models build far better ranked lists.** EASE ([Steck, 2019](https://arxiv.org/abs/1905.03375)) is the best, and it's what the site serves.

## How it works

- **Training** ([recsys/models.py](recsys/models.py)): every model in the table is implemented from scratch in numpy/numba. Settings were tuned on a validation split, never the test set ([scripts/tune.py](scripts/tune.py)).
- **In the browser:** EASE is pruned to 200 weights per movie and split into small static shards. A visitor's scores are the sum of the weight rows for movies they liked, so there's no retraining and no backend ([docs/recommender.js](docs/recommender.js)). How those weights are trimmed (per rated movie or per target movie, and how much popularity debias) is chosen on held-out ratings during the export ([scripts/export_model.py](scripts/export_model.py)). Each movie's score is also scaled by a popularity penalty (Park et al., 2025); the Recommendation style menu selects Crowd pleasers (none), Balanced, or Deep cuts. Each pick says "Because you liked X", and that attribution is exact.
- **TV:** MovieLens has no TV ratings, so TV picks and movie↔TV links come from TF-IDF content similarity over TVmaze show metadata (genres, summary, language, network, type, decade, cast/crew), Wikipedia lead extracts and Wikidata facts (genres, cast, crew, country, language, broadcaster), plus MovieLens tag-genome words for movies (`scripts/fetch_tv.py`, `scripts/fetch_wiki.py`, `scripts/build_bridge.py` → `docs/data/tv.json`, `tv_similar.bin`, `bridge.bin`). TVmaze and Wikipedia data are CC BY-SA 4.0; Wikidata facts are CC0.
- **Refresh:** a monthly GitHub Action retrains when GroupLens publishes new data and rebuilds the TV catalog and content bridge on every run.

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py                       # ml-latest from GroupLens (~1 GB unzipped)
python scripts/evaluate.py                            # model comparison -> results/
TMDB_API_KEY=... python scripts/fetch_posters.py      # poster paths from TMDB (free key)
python scripts/export_model.py ease                   # train + export -> artifacts/
python scripts/export_static.py                       # artifacts -> docs/data/
python scripts/fetch_tv.py                            # TVmaze TV catalog -> docs/data/tv.json
python scripts/fetch_wiki.py                          # Wikipedia/Wikidata metadata -> data/wiki_meta.json
python scripts/build_bridge.py                        # TV similarity + movie<->TV links -> docs/data/

python -m http.server 5500 -d docs                    # site at http://localhost:5500
```

## Checks

```bash
.venv/bin/python -m unittest discover -s tests        # pruning and EASE export format
.venv/bin/python -m py_compile scripts/*.py recsys/*.py
python3 scripts/check_docs.py                         # README table matches results/results.json
node --check docs/*.js
mobile-check docs                                     # 375px screenshots, no sideways scroll
```

## Methods and sources

Every model in the results table is written from scratch in numpy/numba ([recsys/models.py](recsys/models.py)); no recommender library is used.

- **EASE** (served on the site): Steck, *Embarrassingly Shallow Autoencoders for Sparse Data*, RecSys 2019 ([arXiv:1905.03375](https://arxiv.org/abs/1905.03375)).
- **Popularity debiasing:** Park et al., *Why is Normalization Necessary for Linear Recommenders?*, SIGIR 2025 ([arXiv:2504.05805](https://arxiv.org/abs/2504.05805)).
- **SVDF (Funk SVD)**: biased matrix factorization trained with SGD — Koren, Bell & Volinsky, *Matrix Factorization Techniques for Recommender Systems*, IEEE Computer 42(8), 2009 ([doi](https://doi.org/10.1109/MC.2009.263)).
- **PMF**: Mnih & Salakhutdinov, *Probabilistic Matrix Factorization*, NIPS 2007 ([paper](https://papers.nips.cc/paper_files/paper/2007/hash/d7322ed717dedf1eb4e6e52a37ea7bcd-Abstract.html)).
- **Implicit ALS**: Hu, Koren & Volinsky, *Collaborative Filtering for Implicit Feedback Datasets*, ICDM 2008 ([doi](https://doi.org/10.1109/ICDM.2008.22)); the weighted least-squares steps are solved with conjugate gradients as in Takács et al., RecSys 2011.
- **BPR**: Rendle et al., *BPR: Bayesian Personalized Ranking from Implicit Feedback*, UAI 2009 ([arXiv:1205.2618](https://arxiv.org/abs/1205.2618)).
- **TV metadata:** [TVmaze](https://www.tvmaze.com/) API, Wikipedia lead extracts (CC BY-SA 4.0), and Wikidata facts (CC0); movie tag-genome words from the MovieLens tag genome.
- **Libraries:** numpy, scipy, numba, pandas (training and export); plain JavaScript in the browser.

**Similar tools:** [MovieLens](https://movielens.org/) (GroupLens' own recommender over the same ratings) and [Letterboxd](https://letterboxd.com/) (community recommendations from ratings and watchlists). Both run a full catalog server-side; this ships one pruned model to the browser.

## Data and attribution

Uses the [MovieLens](https://grouplens.org/datasets/movielens/) dataset from GroupLens Research at the University of Minnesota. The raw data is not redistributed here. This is a non-commercial project and is not endorsed by the University of Minnesota or GroupLens Research.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4, Article 19 (December 2015), 19 pages. https://doi.org/10.1145/2827872

TV show data and images are from [TVmaze](https://www.tvmaze.com/) and licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Plot summaries are from [Wikipedia](https://en.wikipedia.org/) (CC BY-SA 4.0) and structured facts from [Wikidata](https://www.wikidata.org/) (CC0). The published TV catalog, similarity table and movie-show links (`docs/data/tv.json`, `tv_similar.bin`, `bridge.bin`) are shared under CC BY-SA 4.0.

## About and credits

Movie posters are hotlinked from [TMDB](https://www.themoviedb.org/). This website uses TMDB and the TMDB APIs but is not endorsed, certified, or otherwise approved by TMDB.

<img src="docs/tmdb-logo.svg" alt="TMDB logo" height="14">
