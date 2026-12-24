// Blends movies and TV into one ranking.
//   movie -> movie: EASE (recommender.js), trained on MovieLens ratings
//   TV    -> TV:    content similarity over TVmaze metadata (tv.js)
//   movie <-> TV:   content similarity from MovieLens + TVmaze metadata (docs/data/bridge.bin, scripts/build_bridge.py)
// Each source is scaled so its best title scores 1, then mixed by how much of the user's
// liking came from each side. Content links are discounted (BRIDGE) since they're
// "similar content", not "people who liked X also liked Y".
const Hybrid = (() => {
  const BRIDGE = 0.6;
  // Content similarity alone favours obscure titles. Cross links are scaled by
  // popularity percentile ^ POP_GAMMA; 4 keeps well-known titles ahead of obscure matches.
  const POP_GAMMA = 4;
  // In the All view each kind gets 30-70% of results, wherever you are in the list, leaning
  // toward the kind you've rated more. Pure score order would bury TV for movie-only raters
  // (and vice versa), since cross links are discounted.
  const MIX_MIN = 0.3, MIX_MAX = 0.7;
  const NEUTRAL = 3;
  let movies, shows, bridge, loading, bridgeLoading;

  function checksum(items) {
    let s = 0;
    items.forEach((x, i) => { s = (s + x.id * (i + 1)) % 2147483647; });
    return s;
  }

  async function loadBridge() {
    const r = await fetch("data/bridge.bin");
    if (!r.ok) return null;
    const buf = await r.arrayBuffer();
    const [, nM, nT, K, sumM, sumT] = new Int32Array(buf, 0, 6);
    // a bridge built for a different catalog would link the wrong titles; skip it
    if (nM !== movies.length || nT !== shows.length || sumM !== checksum(movies) || sumT !== checksum(shows)) {
      console.warn("bridge.bin does not match the catalogs; movie<->TV links are off");
      return null;
    }
    let off = 24;
    const m2tIdx = new Uint16Array(buf, off, nM * K); off += nM * K * 2;
    const t2mIdx = new Uint16Array(buf, off, nT * K); off += nT * K * 2;
    const m2tSim = new Uint8Array(buf, off, nM * K); off += nM * K;
    const t2mSim = new Uint8Array(buf, off, nT * K);
    // Similarity is symmetric, so merge both directions into one adjacency list per title.
    const adjM = movies.map(() => new Map()), adjT = shows.map(() => new Map());
    const link = (m, t, q) => { const s = q / 255; adjM[m].set(t, s); adjT[t].set(m, s); };
    for (let m = 0; m < nM; m++) for (let k = 0; k < K; k++) {
      const t = m2tIdx[m * K + k]; if (t !== 65535) link(m, t, m2tSim[m * K + k]);
    }
    for (let t = 0; t < nT; t++) for (let k = 0; k < K; k++) {
      const m = t2mIdx[t * K + k]; if (m !== 65535) link(m, t, t2mSim[t * K + k]);
    }
    return { adjM, adjT };
  }

  function init() {
    loading ??= (async () => {
      const m = await Rec.catalog();
      const t = await TV.catalog().catch(() => []); // TV is optional: the site works movies-only
      m.forEach((x) => { x.type = "movie"; });
      t.forEach((x) => { x.type = "tv"; });
      [movies, shows] = [m, t];
    })().catch((err) => { loading = null; throw err; });
    return loading;
  }

  // data/bridge.bin is small and turning it into the two adjacency lists below is a quick
  // task, but nothing needs it until recommendations are actually computed: popular,
  // search, genres and the rating grid all work from the catalogs alone. The first rating starts
  // the download (warm), so by the time a visitor has picked five titles it is in hand.
  function ensureBridge() {
    bridgeLoading ??= init().then(() => (shows.length ? loadBridge().catch(() => null) : null))
      .then((b) => (bridge = b));
    return bridgeLoading;
  }

  const ofKind = (kind) => (kind === "movie" ? movies : kind === "tv" ? shows : [...movies, ...shows]);

  // Content-bridge scores on the `to` side from ratings on the other side.
  function bridgeScores(rated, from) {
    const src = ofKind(from), dst = ofKind(from === "movie" ? "tv" : "movie");
    const adj = from === "movie" ? bridge.adjM : bridge.adjT;
    const index = new Map(src.map((x, i) => [x.id, i]));
    const scores = new Float64Array(dst.length);
    const v1 = new Float64Array(dst.length), v2 = new Float64Array(dst.length);
    const id1 = new Int32Array(dst.length).fill(-1), id2 = new Int32Array(dst.length).fill(-1);
    let any = false;
    for (const [id, r] of Object.entries(rated)) {
      const i = index.get(+id);
      if (i === undefined || r === NEUTRAL) continue;
      const w = (r - NEUTRAL) ** 3;
      for (const [t, sim] of adj[i]) {
        // catalogs are most-popular first, so 1 - t/len is the title's popularity percentile
        const push = w * sim * (1 - t / dst.length) ** POP_GAMMA;
        scores[t] += push;
        any = true;
        if (push > v1[t]) { v2[t] = v1[t]; id2[t] = id1[t]; v1[t] = push; id1[t] = i; }
        else if (push > v2[t]) { v2[t] = push; id2[t] = i; }
      }
    }
    if (!any) return null;
    scores.because = [id1, id2];
    return scores;
  }

  const scaleOf = (s) => { let m = 0; if (s) for (const v of s) if (v > m) m = v; return m; };
  const likedWeight = (rated) => Object.values(rated).reduce((a, r) => a + (r > NEUTRAL ? (r - NEUTRAL) ** 3 : 0), 0);

  // Final scores for one side: its own model plus the content bridge from the other side.
  // `because` comes from whichever source pushed the title up more.
  function blend(items, own, ownShare, cross, crossShare, ownSrc, crossSrc) {
    const so = scaleOf(own), sc = scaleOf(cross);
    return items.map((item, i) => {
      const a = own && so > 0 ? ownShare * own[i] / so : 0;
      const b = cross && sc > 0 ? BRIDGE * crossShare * cross[i] / sc : 0;
      const [src, scores] = a >= b ? [ownSrc, own] : [crossSrc, cross];
      const because = scores ? scores.because.map((ix) => ix[i]).filter((x) => x >= 0).map((x) => src[x].title) : [];
      return { ...item, score: a + b, because: (a > 0 || b > 0) ? because : [] };
    });
  }

  return {
    // Most-popular first. For "all", the two lists are interleaved by rank percentile, so the
    // top of each catalog comes first and the mix follows the catalog sizes.
    async popular(n, genre, kind) {
      await init();
      const pick = (list) => list.filter((x) => !genre || x.genres.includes(genre));
      if (kind !== "all") return pick(ofKind(kind)).slice(0, n);
      const pm = pick(movies), pt = pick(shows);
      const tagged = [...pm.map((x, i) => [x, i / pm.length]), ...pt.map((x, i) => [x, i / pt.length])];
      return tagged.sort((a, b) => a[1] - b[1]).slice(0, n).map(([x]) => x);
    },
    async search(q, n, kind, exclude = null) {
      await init();
      q = q.toLowerCase().trim();
      const pct = new Map();
      for (const list of [movies, shows]) list.forEach((x, i) => pct.set(x, i / list.length));
      return ofKind(kind).filter((x) => x.title.toLowerCase().includes(q) && (!exclude || !exclude(x)))
        .sort((a, b) => (!a.title.toLowerCase().startsWith(q)) - (!b.title.toLowerCase().startsWith(q)) || pct.get(a) - pct.get(b))
        .slice(0, n);
    },
    // ratings = { movie: {id: stars}, tv: {id: stars} }. Returns every title of both kinds,
    // best first, with `score` and `because`; the caller filters by kind and hides rated ones.
    // discovery > 0 is the movie popularity penalty (see Rec.scores).
    async recommend(ratings, discovery = 0) {
      await init();
      const rm = ratings.movie || {}, rt = ratings.tv || {};
      const liked = Object.values(rm).some((r) => r >= Rec.minRating) || Object.values(rt).some((r) => r >= TV.minRating);
      if (!liked) return [];
      const wm = likedWeight(rm), wt = likedWeight(rt);
      const shareM = wm / (wm + wt), shareT = wt / (wm + wt);
      const bridgeLoad = ensureBridge();
      const [em, et] = await Promise.all([Rec.scores(rm, discovery), shows.length ? TV.scores(rt) : null]);
      await bridgeLoad;
      const bt = bridge ? bridgeScores(rm, "movie") : null; // movie ratings -> TV
      const bm = bridge ? bridgeScores(rt, "tv") : null;    // TV ratings -> movies
      const all = [
        ...blend(movies, em, shareM, bm, shareT, movies, shows),
        ...blend(shows, et, shareT, bt, shareM, shows, movies),
      ];
      // Zero-score rows are just the catalog fallback (e.g. ratings whose id vanished from a TV refresh).
      return all.filter((x) => x.score > 0).sort((a, b) => b.score - a.score);
    },
    // Target TV share for the All view: your share of liked weight on TV, clamped to 30-70%.
    tvShare(ratings) {
      const wm = likedWeight(ratings.movie || {}), wt = likedWeight(ratings.tv || {});
      const s = wm + wt > 0 ? wt / (wm + wt) : 0.5;
      return Math.min(MIX_MAX, Math.max(MIX_MIN, s));
    },
    // Interleaves an already score-sorted list so that, at every position, the TV count stays as
    // close as possible to `share` of the titles shown so far. Order within each kind is kept.
    // When one kind runs out, the rest of the other follows.
    mix(list, share) {
      const tv = list.filter((x) => x.type === "tv"), mv = list.filter((x) => x.type !== "tv");
      const out = [];
      let i = 0, j = 0;
      while (i < tv.length || j < mv.length) {
        // the kind furthest below its target share goes next; a tie goes to the higher score
        const n = out.length + 1, needTV = n * share - i, needMV = n * (1 - share) - j;
        const takeTV = j >= mv.length || (i < tv.length
          && (needTV > needMV + 1e-9 || (Math.abs(needTV - needMV) <= 1e-9 && tv[i].score >= mv[j].score)));
        out.push(takeTV ? tv[i++] : mv[j++]);
      }
      return out;
    },
    async similar(item, n, kind, discovery = 0, exclude = null) {
      const rated = { [item.type]: { [item.id]: 4 } };
      const ranked = (await this.recommend(rated, discovery)).filter((x) => !(x.type === item.type && x.id === item.id)
        && (kind === "all" || x.type === kind) && (!exclude || !exclude(x)));
      return (kind === "all" ? this.mix(ranked, this.tvShare(rated)) : ranked).slice(0, n);
    },
    // Drop stored ratings whose titles disappeared from a catalog refresh; returns how many were removed.
    async prune(store) {
      await init();
      // Never prune against an empty catalog: a failed fetch returns [] and must not erase ratings.
      const ids = {
        movie: movies.length ? new Set(movies.map((x) => String(x.id))) : null,
        tv: shows.length ? new Set(shows.map((x) => String(x.id))) : null,
      };
      let removed = 0;
      for (const type of ["movie", "tv"]) {
        if (!ids[type]) continue;
        for (const id of Object.keys(store[type] || {})) {
          if (!ids[type].has(id)) { delete store[type][id]; removed++; }
        }
      }
      return removed;
    },
    async genres(kind) {
      await init();
      return [...new Set(ofKind(kind).flatMap((x) => x.genres))].sort();
    },
    async hasTV() { await init(); return shows.length > 0; },
    async hasBridge() { await init(); await ensureBridge(); return bridge != null; },
    // Start the bridge download early, on the first rating, instead of at page load.
    warm() { ensureBridge().catch(() => {}); },
  };
})();
