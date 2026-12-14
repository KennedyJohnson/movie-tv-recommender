// In-browser EASE recommender and movie catalog. Data comes from scripts/export_static.py.
const Rec = (() => {
  const shards = new Map();
  let movies, index, meta;

  async function init() {
    if (movies) return;
    const [m, mt] = await Promise.all(["data/movies.json", "data/meta.json"].map((u) => fetch(u).then((r) => {
      if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
      return r.json();
    })));
    [movies, meta] = [m, mt]; // only set once both loaded, so a failed load is retried
    index = new Map(movies.map((m, i) => [m.id, i]));
  }

  function shard(s) {
    if (!shards.has(s)) {
      shards.set(s, fetch(`data/ease/${s}.bin`).then((r) => {
        if (!r.ok) throw new Error(`shard ${s}: HTTP ${r.status}`);
        return r.arrayBuffer();
      }).then((buf) => {
        const [rows, nnz] = new Int32Array(buf, 0, 2);
        const indptr = new Int32Array(buf, 8, rows + 1);
        const indices = new Int32Array(buf, 8 + 4 * (rows + 1), nnz);
        const data = new Float32Array(buf, 8 + 4 * (rows + 1 + nnz), nnz);
        return { indptr, indices, data };
      }).catch((err) => {
        shards.delete(s); // don't keep a failed download; the next request retries it
        throw err;
      }));
    }
    return shards.get(s);
  }

  const NEUTRAL = 3; // star rating that neither pulls similar movies up nor pushes them down

  // EASE score = weighted sum of the given movies' weight rows.
  // Also tracks the two given movies that pushed each target up the most (positive pushes only),
  // for "Because you rated X and Y" labels. scores.because = [firstIds, secondIds], -1 when unset.
  async function scoreRows(rows, weights) {
    const n = movies.length;
    const scores = new Float64Array(n);
    const v1 = new Float64Array(n), v2 = new Float64Array(n);
    const id1 = new Int32Array(n).fill(-1), id2 = new Int32Array(n).fill(-1);
    await Promise.all(rows.map(async (i, j) => {
      const w = weights[j];
      const sh = await shard(Math.floor(i / meta.shard));
      const r = i % meta.shard;
      for (let k = sh.indptr[r]; k < sh.indptr[r + 1]; k++) {
        const t = sh.indices[k], push = w * sh.data[k];
        scores[t] += push;
        if (push > 0) {
          if (push > v1[t]) { v2[t] = v1[t]; id2[t] = id1[t]; v1[t] = push; id1[t] = i; }
          else if (push > v2[t]) { v2[t] = push; id2[t] = i; }
        }
      }
    }));
    scores.because = [id1, id2];
    return scores;
  }

  const MIN_RATING = 4; // meta.min_rating is 3.5; with whole stars a "like" is 4+
  const liked = (rated) => Object.values(rated).some((r) => r >= MIN_RATING);

  return {
    // Raw EASE scores over the whole catalog (aligned with catalog()), for blending with TV.
    // null when no rating moves the scores. scores.because = [firstIds, secondIds], -1 when unset.
    async scores(rated) {
      await init();
      const used = Object.entries(rated).map(([id, r]) => [index.get(+id), r])
        .filter(([i, r]) => i !== undefined && r !== NEUTRAL);
      if (!used.length) return null;
      return scoreRows(used.map(([i]) => i), used.map(([, r]) => (r - NEUTRAL) ** 3));
    },
    minRating: MIN_RATING,
    // Every movie, best first, with `score` (the top match is 1) and `because` (the two rated
    // movies that pushed it up most). Empty when nothing was rated 4+.
    async recommend(rated) {
      await init();
      if (!liked(rated)) return [];
      const used = Object.entries(rated).map(([id, r]) => [index.get(+id), r])
        .filter(([i, r]) => i !== undefined && r !== NEUTRAL);
      if (!used.length) return [];
      const s = await scoreRows(used.map(([i]) => i), used.map(([, r]) => (r - NEUTRAL) ** 3));
      let max = 0;
      for (const v of s) if (v > max) max = v;
      const [id1, id2] = s.because;
      return movies.map((m, i) => ({ ...m, score: max > 0 ? s[i] / max : 0,
        because: [id1[i], id2[i]].filter((x) => x >= 0).map((x) => movies[x].title) }));
    },
    // Movies closest to one movie, by pretending it was rated 4 stars.
    async similar(item, n) {
      const ranked = (await this.recommend({ [item.id]: 4 })).filter((m) => m.id !== item.id);
      return ranked.slice(0, n);
    },
    // Most-rated first; `Infinity` returns the whole catalog (optionally one genre).
    async popular(n, genre) {
      await init();
      return movies.filter((m) => !genre || m.genres.includes(genre)).slice(0, n);
    },
    async search(q, n) {
      await init();
      q = q.toLowerCase().trim();
      return movies.filter((m) => m.title.toLowerCase().includes(q))
        .sort((a, b) => (!a.title.toLowerCase().startsWith(q)) - (!b.title.toLowerCase().startsWith(q))
          || index.get(a.id) - index.get(b.id))
        .slice(0, n);
    },
    async genres() {
      await init();
      return [...new Set(movies.flatMap((m) => m.genres))].sort();
    },
    async catalog() { await init(); return movies; },
  };
})();
