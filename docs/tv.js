// In-browser TV recommender. MovieLens has no TV ratings, so instead of a trained model this
// uses TMDB's "recommendations" list for each show (docs/data/tv.json, from scripts/fetch_tv.py).
// Same interface as Rec in recommender.js.
const TV = (() => {
  let shows, index, reverse, loading;
  const MIN_RATING = 4; // a liked show must be in the ratings before we can recommend
  const NEUTRAL = 3;
  const REVERSE = 0.5; // "B lists A" is weaker evidence than "A lists B"
  const decay = (pos) => 1 / Math.sqrt(pos + 1); // TMDB's first recommendation counts most

  function init() {
    loading ??= fetch("data/tv.json").then((r) => {
      if (!r.ok) throw new Error(`data/tv.json: HTTP ${r.status}`);
      return r.json();
    }).then((data) => {
      index = new Map(data.map((s, i) => [s.id, i]));
      reverse = data.map(() => []);
      data.forEach((s, i) => s.recs.forEach((j, pos) => reverse[j].push([i, pos])));
      shows = data;
    }).catch((err) => { loading = null; throw err; }); // retry on the next call
    return loading;
  }

  // Score = sum over the given shows of weight × link strength, in both link directions.
  // Tracks the two given shows that pushed each target up the most, for "Because you rated X and Y".
  function scoreRows(rows, weights) {
    const n = shows.length;
    // a tiny popularity term orders shows with no links, so the tail isn't random
    const scores = Float64Array.from(shows, (s) => 1e-6 * Math.log1p(s.n));
    const v1 = new Float64Array(n), v2 = new Float64Array(n);
    const id1 = new Int32Array(n).fill(-1), id2 = new Int32Array(n).fill(-1);
    const add = (t, push, i) => {
      scores[t] += push;
      if (push <= 0) return;
      if (push > v1[t]) { v2[t] = v1[t]; id2[t] = id1[t]; v1[t] = push; id1[t] = i; }
      else if (push > v2[t]) { v2[t] = push; id2[t] = i; }
    };
    rows.forEach((i, k) => {
      const w = weights[k];
      const push = new Map(); // combine both directions first so one show is one "because" entry
      shows[i].recs.forEach((t, pos) => push.set(t, (push.get(t) || 0) + decay(pos)));
      reverse[i].forEach(([t, pos]) => push.set(t, (push.get(t) || 0) + REVERSE * decay(pos)));
      push.forEach((p, t) => add(t, w * p, i));
    });
    scores.because = [id1, id2];
    return scores;
  }

  return {
    // Raw link scores over the whole catalog (aligned with catalog()), for blending with movies.
    async scores(rated) {
      await init();
      const used = Object.entries(rated).map(([id, r]) => [index.get(+id), r])
        .filter(([i, r]) => i !== undefined && r !== NEUTRAL);
      if (!used.length) return null;
      return scoreRows(used.map(([i]) => i), used.map(([, r]) => (r - NEUTRAL) ** 3));
    },
    minRating: MIN_RATING,
    async catalog() { await init(); return shows; },
  };
})();
