const POSTER = "https://image.tmdb.org/t/p/w342";
const MIN_RATINGS = 5;

const $ = (id) => document.getElementById(id);

// One combined list of ratings drives every recommendation (see hybrid.js). Movie and TV ids
// come from different catalogs, so each kind is stored under its own key.
const KEYS = { movie: "ratings", tv: "tvRatings" };
const KINDS = {
  all: { noun: "title", nouns: "titles", search: "a movie or show",
    lede: "Rate at least <strong>5 movies or TV shows</strong> you've seen. Your ratings on either side shape recommendations for both." },
  movie: { noun: "movie", nouns: "movies", search: "a movie",
    lede: "Rate at least <strong>5 movies</strong> you've seen. The model solves for your taste profile on the fly and ranks over 12,000 movies for you." },
  tv: { noun: "show", nouns: "shows", search: "a show",
    lede: "Rate at least <strong>5 TV shows</strong> you've watched. Your movie ratings count too, so you can mix both." },
};
// Popularity penalty (gamma) for movie scores; 0.35 pushes picks toward the long tail.
// See docs/recommender.js.
const DISCOVERY_GAMMA = 0.35;
let kind = ["all", "movie", "tv"].includes(localStorage.getItem("kind")) ? localStorage.getItem("kind") : "all";
const K = () => KINDS[kind];
const plural = (n) => (n === 1 ? K().noun : K().nouns);

const store = {
  load() {
    const get = (key) => { try { return JSON.parse(localStorage.getItem(key)) || {}; } catch { return {}; } };
    return { movie: get(KEYS.movie), tv: get(KEYS.tv) };
  },
  save() { try { for (const t in KEYS) localStorage.setItem(KEYS[t], JSON.stringify(ratings[t])); } catch {} },
};
let ratings = store.load(); // { movie: {id: stars}, tv: {id: stars} }
const ratingOf = (item) => ratings[item.type][item.id];
const isRated = (item) => item.id in ratings[item.type];
const ratedCount = () => Object.keys(ratings.movie).length + Object.keys(ratings.tv).length;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v != null) node.setAttribute(k, v);
  }
  node.append(...children.filter((c) => c != null));
  return node;
}

// Poster with a FILM / TV badge in the corner, so the two kinds are easy to tell apart.
// Movie posters are hotlinked from TMDB's image CDN; TV posters from TVmaze's.
function poster(item) {
  const src = item.type === "tv" ? item.poster : POSTER + item.poster;
  return el("div", { class: "poster-wrap" },
    el("img", { class: "poster", src, alt: `${item.title} poster`, loading: "lazy" }),
    el("span", { class: `kind-badge ${item.type}` }, item.type === "tv" ? "TV" : "Film"));
}

function starRow(item, card, onRate) {
  const row = el("div", { class: "stars", role: "group", "aria-label": `Rate ${item.title}` });
  let hover = 0;
  const paint = () => {
    const current = ratingOf(item) || 0, shown = hover || current;
    [...row.children].forEach((b, i) => {
      b.classList.toggle("on", i < shown);
      b.setAttribute("aria-pressed", String(current === i + 1));
    });
    row.setAttribute("aria-label", current ? `${item.title}: rated ${current} of 5 stars` : `Rate ${item.title}`);
  };
  for (let s = 1; s <= 5; s++) {
    const button = el("button", {
      type: "button",
      "aria-label": `${s} star${s > 1 ? "s" : ""}`,
      "aria-pressed": "false",
      onclick: () => {
        if (ratingOf(item) === s) delete ratings[item.type][item.id]; else ratings[item.type][item.id] = s;
        store.save();
        card.classList.toggle("rated", isRated(item));
        paint();
        updateBar();
        Hybrid.warm(); // rating is the first sign recommendations are wanted
        if (onRate) onRate();
      },
    }, "★");
    button.addEventListener("mouseenter", () => { hover = s; paint(); });
    button.addEventListener("mouseleave", () => { hover = 0; paint(); });
    button.addEventListener("focus", () => { hover = s; paint(); });
    button.addEventListener("blur", () => { hover = 0; paint(); });
    row.append(button);
  }
  paint();
  return row;
}

function titleLink(item) {
  if (item.type === "tv") {
    return el("a", { href: `https://www.tvmaze.com/shows/${item.id}`, target: "_blank", rel: "noopener noreferrer", title: "Open on TVmaze" }, item.title);
  }
  if (!item.imdb) return item.title;
  return el("a", { href: `https://www.imdb.com/title/${item.imdb}/`, target: "_blank", rel: "noopener noreferrer", title: "Open on IMDb" }, item.title);
}

const subLine = (item) => {
  const text = [item.year, item.genres.slice(0, 2).join(", ")].filter(Boolean).join(" · ");
  return el("div", { class: "sub", title: text }, text);
};

function rateCard(item, onRate) {
  const card = el("article", { class: "card" + (isRated(item) ? " rated" : "") });
  card.append(poster(item), el("div", { class: "meta" },
    el("div", { class: "title" }, titleLink(item)), subLine(item), starRow(item, card, onRate)));
  return card;
}

// "Because you rated X and Y", using the titles that pushed this one up the most.
function becauseLine(titles) {
  const parts = [];
  titles.forEach((t, k) => {
    if (k) parts.push(k === titles.length - 1 ? " and " : ", ");
    parts.push(el("em", {}, t));
  });
  return el("div", { class: "sub because" }, "Because you rated ", ...parts);
}

let recsTimer;
function recCard(item, i) {
  const card = el("li", { class: "card" });
  // Rating a recommendation removes it and re-ranks after a short pause (lets the user adjust the stars).
  const stars = starRow(item, card, () => { clearTimeout(recsTimer); recsTimer = setTimeout(() => loadRecs().catch(fail), 900); });
  stars.hidden = true;
  const seen = el("button", { type: "button", class: "link", onclick: () => { stars.hidden = false; seen.hidden = true; } }, "Seen it? Rate it");
  const actions = el("div", { class: "actions" },
    seen, stars,
    el("button", { type: "button", class: "link", onclick: () => showSimilar(item) }, "More like this →"));
  card.append(el("span", { class: "rank", "aria-hidden": "true" }, i + 1), poster(item), el("div", { class: "meta" },
    el("div", { class: "title" }, titleLink(item)), subLine(item),
    item.because?.length ? becauseLine(item.because) : null,
    actions));
  return card;
}

// Random mode shuffles the 3,000 most-rated titles of a kind, so the picks are varied but still
// ones people have seen. "All" shuffles 2,000 of each, so movies and shows are evenly mixed.
const RANDOM_POOL = 3000, RANDOM_EACH = 2000;
let pool, cursor = 0;
async function loadRateGrid(reset, want = 40) {
  if (reset) { cursor = 0; pool = null; $("rate-grid").replaceChildren(); }
  if (!pool) {
    const random = $("sort").value === "random", genre = $("genre-filter").value;
    pool = !random ? await Hybrid.popular(Infinity, genre, kind)
      : kind !== "all" ? await Hybrid.popular(RANDOM_POOL, genre, kind)
      : [...await Hybrid.popular(RANDOM_EACH, genre, "movie"), ...await Hybrid.popular(RANDOM_EACH, genre, "tv")];
    if (random) for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
  }
  let added = 0;
  while (cursor < pool.length && added < want) {
    const item = pool[cursor++];
    if (isRated(item)) continue;
    let card;
    card = rateCard(item, () => {
      card.remove();
      if (!$("view-ratings").hidden) loadRated().catch(console.error);
      loadRateGrid(false, 1).catch(console.error);
    });
    $("rate-grid").append(card);
    added++;
  }
  $("more").hidden = cursor >= pool.length;
}

let searchTimer;
function onSearch() {
  clearTimeout(searchTimer);
  const q = $("search").value.trim();
  searchTimer = setTimeout(async () => {
    try {
      if (q.length < 2) return await loadRateGrid(true);
      const found = await Hybrid.search(q, 48, kind);
      const items = found.filter((m) => !isRated(m)).slice(0, 24);
      if ($("search").value.trim() !== q) return; // the user kept typing
      const cards = items.map((item) => {
        let card;
        card = rateCard(item, () => {
          card.remove();
          if (!$("view-ratings").hidden) loadRated().catch(console.error);
          if (!$("rate-grid").children.length) onSearch();
        });
        return card;
      });
      $("rate-grid").replaceChildren(...(cards.length ? cards
        : [el("p", { class: "empty" }, `No unrated ${K().nouns} match “${q}”. Try another title.`)]));
      $("more").hidden = true;
    } catch (err) {
      console.error(err);
    }
  }, 250);
}

function updateBar() {
  const n = ratedCount();
  $("rated-count").textContent = n;
  $("bar").hidden = n === 0;
  $("go").disabled = n < MIN_RATINGS;
  $("bar-text").textContent = n < MIN_RATINGS
    ? `Rated ${n} of ${MIN_RATINGS}: keep going`
    : `Rated ${n} ${n === 1 ? "title" : "titles"}`;
}

let recsRequest = 0;
let ranking = []; // full ranked list (both kinds) for the current ratings; filters are applied on top of it
let recsLimit = 40;

async function loadRecs() {
  const request = ++recsRequest; // a slower, older request must not overwrite a newer one
  const n = ratedCount();
  if (n < MIN_RATINGS) {
    const need = MIN_RATINGS - n;
    $("recs-status").textContent = "";
    $("recs-status").hidden = true;
    $("recs-empty").hidden = false;
    $("recs-empty-title").textContent = `Rate ${need} more ${need === 1 ? "title" : "titles"} to unlock recommendations.`;
    $("rec-grid").replaceChildren();
    $("recs-more").hidden = true;
    ranking = [];
    return;
  }
  $("recs-empty").hidden = true;
  $("recs-status").hidden = false;
  $("recs-status").textContent = `Finding ${K().nouns} for you…`;
  const all = await Hybrid.recommend(ratings, DISCOVERY_GAMMA);
  if (request !== recsRequest) return;
  ranking = all;
  recsLimit = 40;
  renderRecs();
}

function yearInput(id) {
  const v = parseInt($(id).value, 10);
  return Number.isFinite(v) ? v : null;
}

// Applies the kind, genre and year range filters to the ranked list, always hides rated titles,
// then shows the top of what is left.
function renderRecs() {
  const n = ratedCount();
  if (n < MIN_RATINGS) return;
  $("recs-empty").hidden = true;
  $("recs-status").hidden = false;
  const genre = $("rec-genre").value, from = yearInput("year-min"), to = yearInput("year-max");
  const yearBounded = from != null || to != null;
  const filtered = ranking.filter((m) => (kind === "all" || m.type === kind)
    && !isRated(m)
    && (!genre || m.genres.includes(genre))
    && (!yearBounded || (m.year != null && (from == null || m.year >= from) && (to == null || m.year <= to))));
  // "All" keeps a steady mix of movies and shows instead of letting one kind crowd out the other
  const matches = kind === "all" ? Hybrid.mix(filtered, Hybrid.tvShare(ratings)) : filtered;
  if (!matches.length) {
    $("recs-status").textContent = ranking.length
      ? `No ${K().nouns} match these filters. Try widening them.`
      : "Rate a few titles you liked (4 or 5 stars) so the model knows your taste.";
    $("rec-grid").replaceChildren();
    $("recs-more").hidden = true;
    return;
  }
  const shown = matches.slice(0, recsLimit);
  $("recs-status").textContent = `Ranked for you, best match first, based on your ${n} ${n === 1 ? "rating" : "ratings"}. ${matches.length.toLocaleString("en-US")} ${matches.length === 1 ? K().noun + " matches" : K().nouns + " match"} your filters.`;
  $("rec-grid").replaceChildren(...shown.map(recCard));
  $("recs-more").hidden = shown.length >= matches.length;
}

let ratedLoad = 0;
async function loadRated() {
  const request = ++ratedLoad;
  const all = await Hybrid.popular(Infinity, "", "all");
  if (request !== ratedLoad) return;
  const items = all.filter((m) => isRated(m) && (kind === "all" || m.type === kind));
  items.sort((a, b) => ratingOf(b) - ratingOf(a) || a.title.localeCompare(b.title));
  const n = items.length, total = ratedCount();
  $("ratings-lede").textContent = n
    ? `${n} rated ${n === 1 ? K().noun : K().nouns}. Pick a different star to change a rating, or the same star to clear it.`
    : total ? `No rated ${K().nouns} in this view.` : "No ratings yet. Rate titles on the Rate tab and they will show up here.";
  $("ratings-grid").replaceChildren(...items.map((item) => rateCard(item, () => loadRated().catch(console.error))));
}

// --- Ratings import from IMDb or Letterboxd (all parsing happens in the browser) ---

// RFC 4180 CSV parser: quoted fields may contain commas, doubled quotes and line breaks.
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); rows.push(row); row = []; field = "";
    } else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows;
}

// Titles compare case, accent and punctuation insensitively; "Matrix, The" matches "The Matrix".
function normTitle(s) {
  return s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase()
    .replace(/^(.*), (the|a|an)$/, "$2 $1")
    .replace(/[^a-z0-9]/g, "");
}

// Letterboxd ratings.csv: Name, Year, Rating (0.5 to 5). Films only, matched by title and year.
async function letterboxdMatcher() {
  const byKey = new Map(), byTitle = new Map();
  for (const m of await Rec.catalog()) {
    const t = normTitle(m.title), key = `${t}|${m.year}`;
    if (!byKey.has(key) || byKey.get(key).n < m.n) byKey.set(key, m); // keep the most-rated copy on a collision
    byTitle.set(t, [...(byTitle.get(t) || []), m]);
  }
  return (title, year) => {
    const t = normTitle(title);
    let movie = byKey.get(`${t}|${year}`);
    if (!movie && !year && (byTitle.get(t) || []).length === 1) movie = byTitle.get(t)[0]; // no year: accept a unique title
    return movie && { type: "movie", item: movie };
  };
}

// IMDb ratings export: Const (tt id), Your Rating (1 to 10), Title Type. Movies and shows, matched exactly by IMDb id.
async function imdbMatcher() {
  const byId = new Map();
  for (const m of await Rec.catalog()) if (m.imdb) byId.set(m.imdb, { type: "movie", item: m });
  for (const s of await TV.catalog().catch(() => [])) if (s.imdb && !byId.has(s.imdb)) byId.set(s.imdb, { type: "tv", item: s });
  return (id) => byId.get(id.trim());
}

const FORMATS = {
  imdb: { noun: "titles", toStars: (r) => r / 2 }, // 1 to 10 becomes 0.5 to 5, so 7/10 rounds to 4 stars (a like)
  letterboxd: { noun: "films", toStars: (r) => r }, // already 0.5 to 5 in half steps
};

async function importRatings(file) {
  const status = $("import-status");
  status.textContent = "Reading the file…";
  const rows = parseCSV((await file.text()).replace(/^\uFEFF/, "")).filter((r) => r.some((c) => c.trim()));
  const [header = [], ...body] = rows;
  const col = (h) => header.indexOf(h);

  let format, match;
  if (col("Const") >= 0) {
    if (col("Your Rating") < 0) throw new Error("This looks like an IMDb list or watchlist. Export your Ratings page instead (it has a “Your Rating” column).");
    format = "imdb";
    const m = await imdbMatcher(), typeCol = col("Title Type");
    match = (row) => (/episode/i.test(row[typeCol] || "") ? "episode" : m(row[col("Const")] || ""));
  } else if (col("Name") >= 0 && col("Rating") >= 0) {
    format = "letterboxd";
    const m = await letterboxdMatcher();
    match = (row) => m(row[col("Name")] || "", (row[col("Year")] || "").trim());
  } else {
    throw new Error("This doesn't look like an IMDb ratings export or a Letterboxd ratings.csv file.");
  }
  const ratingCol = col(format === "imdb" ? "Your Rating" : "Rating");
  const titleOf = (row) => {
    const title = row[col(format === "imdb" ? "Title" : "Name")] || row[col("Const")] || "", year = (row[col("Year")] || "").trim();
    return year ? `${title} (${year})` : title;
  };

  let added = 0, updated = 0, same = 0, unrated = 0, episodes = 0;
  const kinds = { movie: 0, tv: 0 }, unmatched = [];
  for (const row of body) {
    const stars = FORMATS[format].toStars(parseFloat(row[ratingCol]));
    if (!(stars >= 0.5)) { unrated++; continue; } // logged or watched without a rating
    const hit = match(row);
    if (hit === "episode") { episodes++; continue; } // ratings are per show here, not per episode
    if (!hit) { unmatched.push(titleOf(row)); continue; }
    const value = Math.min(5, Math.max(1, Math.round(stars))); // whole stars, 1 to 5
    const stored = ratings[hit.type];
    if (!(hit.item.id in stored)) added++;
    else if (stored[hit.item.id] !== value) updated++;
    else same++;
    stored[hit.item.id] = value; // the imported rating replaces any rating already set here
    kinds[hit.type]++;
  }
  store.save();
  updateBar();
  loadRateGrid(true).catch(console.error);

  const matched = added + updated + same;
  const split = format === "imdb" ? ` (${kinds.movie} ${kinds.movie === 1 ? "movie" : "movies"}, ${kinds.tv} ${kinds.tv === 1 ? "show" : "shows"})` : "";
  const sample = unmatched.slice(0, 8).join("; ");
  status.textContent = `${format === "imdb" ? "IMDb" : "Letterboxd"}: matched ${matched} of ${matched + unmatched.length} rated ${FORMATS[format].noun}${split}; `
    + `${added} new, ${updated} updated, ${same} unchanged. `
    + `Not in this catalog: ${unmatched.length}${unmatched.length ? ` (${sample}${unmatched.length > 8 ? "; …" : ""})` : ""}.`
    + (episodes ? ` ${episodes} episode ${episodes === 1 ? "rating was" : "ratings were"} skipped.` : "")
    + (unrated ? ` ${unrated} ${unrated === 1 ? "entry" : "entries"} without a rating ${unrated === 1 ? "was" : "were"} skipped.` : "");
}

let similarRated = false;
async function showSimilar(item) {
  $("similar-title").textContent = `Because you're looking at ${item.title}`;
  $("similar-grid").replaceChildren();
  similarRated = false;
  $("similar").showModal();
  try {
    const items = (await Hybrid.similar(item, 48, kind, DISCOVERY_GAMMA))
      .filter((m) => !isRated(m)).slice(0, 12);
    $("similar-grid").replaceChildren(...items.map((m) => rateCard(m, () => { similarRated = true; })));
  } catch (err) {
    console.error(err);
    $("similar-grid").replaceChildren(el("p", { class: "lede" }, `Couldn't load similar ${K().nouns}. Try again.`));
  }
}

function show(view) {
  document.querySelectorAll(".tab").forEach((t) => {
    const active = t.dataset.view === view;
    t.classList.toggle("active", active);
    if (active) t.setAttribute("aria-current", "page"); else t.removeAttribute("aria-current");
  });
  $("view-rate").hidden = view !== "rate";
  $("view-recs").hidden = view !== "recs";
  $("view-ratings").hidden = view !== "ratings";
  $("view-methods").hidden = view !== "methods";
  $("bar").classList.toggle("off", view !== "rate");
  if (view === "recs") loadRecs().catch(fail);
  else if (view === "ratings") loadRated().catch(console.error);
  else if (view === "rate") loadRateGrid(true).catch(console.error);
  history.replaceState(null, "", view === "rate" ? location.pathname : `#${view}`);
  window.scrollTo(0, 0);
}

function fail(err) {
  console.error(err);
  $("recs-empty").hidden = true;
  $("recs-status").hidden = false;
  $("recs-status").textContent = "Something went wrong loading recommendations. Try refreshing the page.";
}

async function fillGenres() {
  const genres = await Hybrid.genres(kind);
  for (const select of [$("genre-filter"), $("rec-genre")]) {
    const keep = select.value;
    select.replaceChildren(el("option", { value: "" }, "All genres"), ...genres.map((g) => el("option", { value: g }, g)));
    select.value = genres.includes(keep) ? keep : "";
  }
}

// Copy that names what's shown ("title", "movie", "show") follows the All / Movies / TV switch.
function applyKindText() {
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.kind === kind);
    b.setAttribute("aria-pressed", b.dataset.kind === kind);
  });
  $("rate-lede").innerHTML = K().lede;
  $("search").placeholder = `Search for ${K().search}…`;
  $("sort").setAttribute("aria-label", `${K().nouns} order`);
}

// The switch filters what you browse and what gets recommended; ratings always count across both.
async function setKind(next) {
  if (next === kind) return;
  kind = next;
  try { localStorage.setItem("kind", kind); } catch {}
  $("search").value = "";
  applyKindText();
  await fillGenres();
  if (!$("view-recs").hidden) { recsLimit = 40; renderRecs(); }
  else if (!$("view-ratings").hidden) await loadRated();
  await loadRateGrid(true);
}

document.querySelectorAll(".mode-btn").forEach((b) => b.addEventListener("click", () => setKind(b.dataset.kind).catch(console.error)));
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => show(t.dataset.view)));
$("go").addEventListener("click", () => show("recs"));
$("recs-empty-go").addEventListener("click", () => show("rate"));
$("more").addEventListener("click", () => loadRateGrid(false).catch(console.error));
$("search").addEventListener("input", onSearch);
for (const id of ["genre-filter", "sort"]) $(id).addEventListener("change", () => { $("search").value = ""; loadRateGrid(true).catch(console.error); });
for (const id of ["rec-genre", "year-min", "year-max"]) {
  $(id).addEventListener("input", () => { recsLimit = 40; renderRecs(); });
  $(id).addEventListener("change", () => { recsLimit = 40; renderRecs(); });
}
$("recs-more").addEventListener("click", () => { recsLimit += 40; renderRecs(); });
$("import-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  importRatings(file).catch((err) => {
    console.error(err);
    $("import-status").textContent = err.message || "Could not read that file.";
  }).finally(() => { e.target.value = ""; }); // lets the same file be chosen again
});
$("reset").addEventListener("click", () => {
  ratings = { movie: {}, tv: {} };
  store.save();
  updateBar();
  show("rate");
});
$("close-similar").addEventListener("click", () => $("similar").close());
// A rating made inside the dialog changes the ranking, so refresh the list behind it once the
// dialog closes (its close event also covers Escape and a backdrop click).
$("similar").addEventListener("close", () => {
  if (!similarRated) return;
  similarRated = false;
  loadRecs().catch(fail);
});

// The monthly refresh should keep meta.updated recent; past ~4 months it has likely stopped. A
// missing, truncated or old-format meta.json says so instead of leaving the footer blank.
async function checkFreshness() {
  try {
    const r = await fetch("data/meta.json");
    if (!r.ok) throw new Error(`data/meta.json: HTTP ${r.status}`);
    const meta = await r.json();
    if (!meta.updated) throw new Error("data/meta.json: no updated field (old format)");
    $("updated").textContent = `Model data last updated ${meta.updated.slice(0, 10)}.`;
    if ((Date.now() - new Date(meta.updated)) / 864e5 > 120) {
      const b = document.createElement("div");
      b.className = "stale-banner";
      b.textContent = `Heads up: the model data was last updated ${meta.updated.slice(0, 10)} and may be out of date.`;
      document.body.prepend(b);
    }
  } catch (err) {
    console.error(err);
    $("updated").textContent = "Couldn't check when the model data was last updated. Reload to retry.";
  }
}

(async () => {
  // Without a published TV catalog the site is movies-only and the switch is hidden.
  const tvReady = await Hybrid.hasTV();
  $("mode-switch").hidden = !tvReady;
  if (!tvReady) kind = "movie";
  applyKindText();
  updateBar();
  await checkFreshness();
  await fillGenres();
  if (["recs", "ratings", "methods"].includes(location.hash.slice(1))) show(location.hash.slice(1));
  await loadRateGrid(true);
})().catch((err) => {
  console.error(err);
  $("rate-grid").replaceChildren(el("p", { class: "lede" }, "Couldn't load the list. Try refreshing the page."));
});
