// In-browser TV recommender. MovieLens has no TV ratings, so instead of a trained model this
// uses content similarity over TVmaze metadata (docs/data/tv.json and docs/data/tv_similar.bin,
// from scripts/fetch_tv.py and scripts/build_bridge.py). Same interface as Rec in recommender.js.
// TV show data is from TVmaze (https://www.tvmaze.com/) and licensed CC BY-SA 4.0.
const TV = (() => {
  const MIN_RATING = 4; // a liked show must be in the ratings before we can recommend
  const NEUTRAL = 3;
  let shows, index, similar, loading, similarLoading;

  function checksum(items) {
    let s = 0;
    items.forEach((x, i) => { s = (s + x.id * (i + 1)) % 2147483647; });
    return s;
  }

  async function loadSimilar() {
    const r = await fetch("data/tv_similar.bin");
    if (!r.ok) return null;
    const buf = await r.arrayBuffer();
    const [version, n, k, sum] = new Int32Array(buf, 0, 4);
    // a similarity table built for a different catalog would link the wrong shows; skip it
    if (version !== 1 || n !== shows.length || sum !== checksum(shows)) {
      console.warn("tv_similar.bin does not match the catalog; TV recommendations are popularity-only");
      return null;
    }
    const idx = new Uint16Array(buf, 16, n * k);
    const sims = new Uint8Array(buf, 16 + 2 * n * k, n * k);
    // Similarity is symmetric, so merge both directions into one adjacency map per show.
    const adj = shows.map(() => new Map());
    for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) {
      const t = idx[i * k + j];
      if (t === 65535) continue;
      const s = sims[i * k + j] / 255;
      if (s > (adj[i].get(t) || 0)) adj[i].set(t, s);
      if (s > (adj[t].get(i) || 0)) adj[t].set(i, s);
    }
    return adj;
  }

  function ensureSimilar() {
    similarLoading ??= init().then(() => loadSimilar().catch(() => null))
      .then((a) => { similar = a; });
    return similarLoading;
  }

  function init() {
    loading ??= fetch("data/tv.json").then((r) => {
      if (!r.ok) throw new Error(`data/tv.json: HTTP ${r.status}`);
      return r.json();
    }).then((data) => {
      index = new Map(data.map((s, i) => [s.id, i]));
      shows = data;
    }).catch((err) => { loading = null; throw err; }); // retry on the next call
    return loading;
  }

  // Score = sum over the given shows of weight x content similarity, in both link directions.
  // Tracks the two given shows that pushed each target up the most, for "Because you rated X and Y".
  function scoreRows(rows, weights) {
    const n = shows.length;
    // a tiny popularity term orders shows with no links, so the tail isn't random
    const scores = Float64Array.from(shows, (s) => 1e-9 * Math.log1p(s.n));
    const v1 = new Float64Array(n), v2 = new Float64Array(n);
    const id1 = new Int32Array(n).fill(-1), id2 = new Int32Array(n).fill(-1);
    rows.forEach((i, k) => {
      const w = weights[k];
      if (!similar) return;
      const push = new Map();
      for (const [t, sim] of similar[i]) push.set(t, sim);
      push.forEach((p, t) => {
        const x = w * p;
        scores[t] += x;
        if (x <= 0) return;
        if (x > v1[t]) { v2[t] = v1[t]; id2[t] = id1[t]; v1[t] = x; id1[t] = i; }
        else if (x > v2[t]) { v2[t] = x; id2[t] = i; }
      });
    });
    scores.because = [id1, id2];
    return scores;
  }

  return {
    // Raw content-similarity scores over the whole catalog (aligned with catalog()), for blending with movies.
    async scores(rated) {
      await init();
      const used = Object.entries(rated).map(([id, r]) => [index.get(+id), r])
        .filter(([i, r]) => i !== undefined && r !== NEUTRAL);
      if (!used.length) return null;
      await ensureSimilar();
      return scoreRows(used.map(([i]) => i), used.map(([, r]) => (r - NEUTRAL) ** 3));
    },
    minRating: MIN_RATING,
    async catalog() { await init(); return shows; },
  };
})();
