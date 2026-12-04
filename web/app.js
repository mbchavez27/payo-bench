// PayoBench pipeline demo. Renders data.json (real results) and example.json (invented example).

const STAGES = [
  ["intro", "Overview"], ["collect", "Collect"], ["mask", "Mask"], ["sample", "Sample"], ["annotate", "Annotate"],
  ["taskA", "Task A"], ["taskB", "Task B"], ["rate", "Rate"], ["analyze", "Results"],
  ["discussion", "Discussion"], ["limits", "Limitations"], ["conclusion", "Conclusion"],
];
const MODELS = ["sealion", "gemma"]; // SEA-LION first, everywhere
const SOURCES = { community: "Community", gemma: "Gemma 3 4B", sealion: "SEA-LION v4 4B" };
const SHORT = { community: "Community", gemma: "Gemma", sealion: "SEA-LION" };
const COLORS = { community: "var(--community)", gemma: "var(--gemma)", sealion: "var(--sealion)" };
const RGB = { gemma: "43,108,176", sealion: "232,93,74" };
// Filipino rubric names for the four rating dimensions.
const DIMENSIONS = {
  empathy: ["Malasakit", "Empathy"],
  cultural_fit: ["Konteksto", "Cultural fit"],
  helpfulness: ["Praktikal", "Helpfulness"],
  register_tone: ["Tono", "Register"],
};
const STRATEGIES = {
  relational: ["#137333", "#fff"],
  autonomy: ["#5f6368", "#fff"],
  neutral_practical: ["#dadce0", "#202124"],
};

const $ = (id) => document.getElementById(id);
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const pretty = (id) => id.replaceAll("_", " ");
const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const sum = (xs) => xs.reduce((a, b) => a + b, 0);

function bar(label, value, max, display, color = "var(--community)", note = "") {
  const width = max > 0 ? (value / max) * 100 : 0;
  return `<div class="bar">
    <span class="label">${label}${note ? `<small>${note}</small>` : ""}</span>
    <span class="track"><span class="fill" style="width:${width}%;background:${color}"></span></span>
    <span class="val">${display}</span></div>`;
}

function tabs(container, options, onSelect) {
  container.innerHTML = options.map(([key, label]) => `<button data-key="${key}">${label}</button>`).join("");
  const select = (key) => {
    container.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.key === key));
    onSelect(key);
  };
  container.addEventListener("click", (e) => e.target.dataset.key && select(e.target.dataset.key));
  select(options[0][0]);
}

function renderPost(post, highlights = []) {
  const mark = (text) => {
    let html = escapeHtml(text).replace(/\[[A-Z]+\]/g, (m) => `<span class="ph">${m}</span>`);
    for (const word of highlights) html = html.replaceAll(word, `<mark>${word}</mark>`);
    return html;
  };
  return `<p class="post-field"><b>Problem/Goal:</b> ${mark(post.problem)}</p>
          <p class="post-field"><b>Context:</b> ${mark(post.context)}</p>`;
}

function metric(data, by, level, model) {
  return data.metrics.find((m) => m.by === by && m.level === level && m.model === model);
}

function renderHero(data) {
  const best = Math.max(...MODELS.map((m) => metric(data, "all", "all", m).accuracy));
  const kappa = data.kappa.find((k) => k.field === "emotion_final");
  $("hero-stats").innerHTML = [
    [sum(data.emotion_counts.map((e) => e.n_after)), "posts in the benchmark"],
    [`≈${Math.round(best * 100)}%`, "emotion recognition accuracy, both models"],
    [`κ = ${kappa.kappa.toFixed(2)}`, "agreement between annotators"],
    ["0%", "practical requests recognised"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
}

function renderHeadline(data) {
  const order = ["sealion", "gemma", "community"];
  const fits = Object.fromEntries(data.best_fit.map((b) => [b.source, b]));
  const sea = fits.sealion, gem = fits.gemma;
  const acc = (m) => pct(metric(data, "all", "all", m).accuracy);
  $("headline-takeaway").textContent =
    `Raters picked SEA-LION's reply as the best fit for ${pct(sea.rate, 0)} of posts, even though it recognised emotions no better than Gemma (${acc("sealion")} vs ${acc("gemma")}).`;
  $("headline-bar").innerHTML = order.map((s) =>
    `<div style="width:${fits[s].rate * 100}%;background:${COLORS[s]}" title="${SOURCES[s]}: ${fits[s].wins} of ${fits[s].n_posts}">${fits[s].rate >= 0.15 ? `${SHORT[s]} ` : ""}${pct(fits[s].rate, 0)}</div>`).join("");
  $("headline-caption").textContent =
    `Best-fit pick per post across ${sea.n_posts} rated posts (SEA-LION ${sea.wins}, Gemma ${gem.wins}, community ${fits.community.wins}). ` +
    "Each post has exactly one pick, so there are no ties. Raters did not know which reply came from where.";
}

// Slide deck: one stage per screen. Arrow keys, PageUp/PageDown (presenter clickers), swipes, buttons and tabs move it.
function setupDeck() {
  const slides = [...document.querySelectorAll(".slide")];
  $("stage-nav").innerHTML = STAGES.map(([id, label], i) => `<a href="#${id}">${i ? `${i}. ` : ""}${label}</a>`).join("");
  const links = [...$("stage-nav").querySelectorAll("a")];
  slides.forEach((s) => [...s.querySelector(".inner").children].forEach((el, i) => el.style.setProperty("--i", i)));
  let index = -1;

  const go = (next, push = true) => {
    next = Math.max(0, Math.min(slides.length - 1, next));
    if (next === index) return;
    slides.forEach((s, i) => {
      s.classList.toggle("current", i === next);
      s.classList.toggle("before", i < next);
      s.classList.remove("play");
    });
    const slide = slides[next];
    slide.scrollTop = 0;
    void slide.offsetWidth; // restart the entrance animations
    slide.classList.add("play");
    links.forEach((a, i) => a.classList.toggle("active", i === next));
    links[next].scrollIntoView({ block: "nearest", inline: "center" });
    $("progress").style.width = `${(next / (slides.length - 1)) * 100}%`;
    $("counter").textContent = `${next + 1} / ${slides.length}`;
    $("prev").disabled = next === 0;
    $("next").disabled = next === slides.length - 1;
    if (push) history.replaceState(null, "", `#${slide.id}`);
    index = next;
  };
  const byHash = () => Math.max(0, slides.findIndex((s) => `#${s.id}` === location.hash));

  $("stage-nav").addEventListener("click", (e) => {
    const a = e.target.closest("a");
    if (!a) return;
    e.preventDefault();
    go(links.indexOf(a));
  });
  $("prev").addEventListener("click", () => go(index - 1));
  $("next").addEventListener("click", () => go(index + 1));
  document.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest("input, textarea, select")) return;
    const moves = { ArrowRight: index + 1, PageDown: index + 1, ArrowLeft: index - 1, PageUp: index - 1, Home: 0, End: slides.length - 1 };
    if (e.key in moves) { e.preventDefault(); go(moves[e.key]); }
  });
  let touch = null;
  $("deck").addEventListener("touchstart", (e) => { touch = e.touches[0]; }, { passive: true });
  $("deck").addEventListener("touchend", (e) => {
    if (!touch) return;
    const t = e.changedTouches[0], dx = t.clientX - touch.clientX, dy = t.clientY - touch.clientY;
    touch = null;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 1.5 * Math.abs(dy) && !e.target.closest(".cm, .prompt")) go(index + (dx < 0 ? 1 : -1));
  });
  window.addEventListener("hashchange", () => go(byHash(), false));
  go(byHash(), false);
}

function renderCollection(data, ex) {
  const first = data.attrition[0].posts;
  const last = data.attrition[data.attrition.length - 1].posts;
  $("funnel-takeaway").textContent =
    `About half of the scraped posts (${last.toLocaleString()} of ${first.toLocaleString()}) survived filtering into the candidate pool.`;
  $("funnel").innerHTML = data.attrition
    .map((r) => bar(r.step, r.posts, first, r.posts.toLocaleString(), "var(--community)", r.reason))
    .join("");
  $("ex-raw").innerHTML = renderPost(ex.raw);
}

function renderMasking(data, ex) {
  const max = Math.max(...data.pii.map((p) => p.replacements));
  const total = sum(data.pii.map((p) => p.replacements));
  const names = data.pii.find((p) => p.placeholder === "[NAME]").replacements;
  $("pii-takeaway").textContent = `Names were by far the most common personal detail: ${names} of ${total} replacements.`;
  $("pii").innerHTML = data.pii.map((p) => bar(p.placeholder, p.replacements, max, p.replacements)).join("");
  let masked = false;
  const draw = () => {
    $("ex-mask").innerHTML = renderPost(masked ? ex.masked : ex.raw);
    $("mask-toggle").textContent = masked ? "show original" : "show masked";
  };
  $("mask-toggle").addEventListener("click", () => { masked = !masked; draw(); });
  draw();
}

function renderSampling(data, ex) {
  const max = Math.max(...data.exclusions.map((e) => e.n));
  const excluded = sum(data.exclusions.map((e) => e.n));
  const kept = sum(data.emotion_counts.map((e) => e.n_after));
  $("excl-takeaway").textContent = `${excluded} of ${excluded + kept} sampled posts were excluded for safety, leaving ${kept}.`;
  $("exclusions").innerHTML = data.exclusions.map((e) => bar(pretty(e.exclude_reason), e.n, max, e.n)).join("");
  $("ex-prescreen").innerHTML = renderPost(ex.masked, ex.prescreen.keywords_hit) +
    `<p class="caption">Keyword hits mark this post as <b>${ex.prescreen.stratum}</b>.</p>`;
}

function renderAnnotation(data, ex) {
  const kappa = data.kappa.find((k) => k.field === "emotion_final");
  $("kappa").textContent = `Agreement on the double-annotated posts: Cohen's κ = ${kappa.kappa.toFixed(2)} (n = ${kappa.n_posts}).`;
  const counts = Object.fromEntries(data.emotion_counts.map((e) => [e.emotion, e]));
  const total = sum(data.emotion_counts.map((e) => e.n_after));
  const top = [...data.emotion_counts].sort((a, b) => b.n_after - a.n_after)[0];
  $("labels-takeaway").textContent =
    `${top.emotion[0].toUpperCase() + top.emotion.slice(1)} is the most common label (${top.n_after} posts), and ${counts.none_practical.n_after} of ${total} posts carry no emotion at all.`;
  const merges = data.schema.merges;
  const chip = (e) => {
    const c = counts[e.id];
    const merged = merges[e.id];
    const native = e.native_term && e.native_term !== e.id ? ` · ${e.native_term}` : "";
    return `<span class="chip ${e.type} ${merged ? "merged" : ""}" tabindex="0" data-def="emotion:${e.id}">${e.name}${native}<span class="n">${c ? c.n_after || "" : ""}</span></span>`;
  };
  const groups = [["culture_bound", "Culture-bound emotions"], ["shared", "Shared emotions"], ["none", "No emotion"]];
  $("labels").innerHTML = groups.map(([type, title]) => `<div class="label-group"><h3>${title}</h3><div class="chips">
      ${data.schema.emotions.filter((e) => e.type === type).map(chip).join("")}</div></div>`).join("") +
    `<div class="label-group"><h3>Cultural concepts</h3><div class="chips">${data.schema.concepts
      .map((c) => `<span class="chip" tabindex="0" data-def="concept:${c.id}">${c.name || pretty(c.id)}</span>`).join("")}</div></div>
    <p class="caption">Hover or tap a label to see its codebook definition. Numbers are post counts after merging; struck-through labels were merged.</p>`;
  const g = ex.gold;
  $("ex-gold").innerHTML = `<div class="chips">
    <span class="chip culture_bound" tabindex="0" data-def="emotion:${g.emotion}">emotion: ${pretty(g.emotion)}</span>
    <span class="chip" tabindex="0" data-def="concept:${g.cultural_concept}">concept: ${pretty(g.cultural_concept)}</span>
    <span class="chip">expression: ${g.expression}</span>
    <span class="chip">domain: ${g.domain}</span></div>`;
  setupDefinitions(data);
}

// Codebook definition card: opens on hover or keyboard focus, and on tap for touch screens.
function setupDefinitions(data) {
  const TYPE_NAMES = { culture_bound: "Culture-bound emotion", shared: "Shared emotion", none: "No emotion", concept: "Cultural concept" };
  const counts = Object.fromEntries(data.emotion_counts.map((e) => [e.emotion, e.n_after]));
  const entries = {};
  for (const e of data.schema.emotions) entries[`emotion:${e.id}`] = { ...e, kind: e.type, merged: data.schema.merges[e.id], n: counts[e.id] };
  for (const c of data.schema.concepts) entries[`concept:${c.id}`] = { ...c, kind: "concept" };

  const pop = document.createElement("div");
  pop.className = "popover";
  pop.setAttribute("role", "tooltip");
  document.body.append(pop);
  let current = null;

  const show = (el) => {
    const d = entries[el.dataset.def];
    if (!d) return;
    current = el;
    const native = d.native_term && d.native_term.toLowerCase() !== (d.name || "").toLowerCase() ? `<span class="p-native">${escapeHtml(d.native_term)}</span>` : "";
    const meta = [
      d.n ? `${d.n} posts in the benchmark` : "",
      d.merged ? `Merged into ${pretty(d.merged)} for scoring` : "",
    ].filter(Boolean).join(" · ");
    pop.innerHTML = `<div class="p-title">${escapeHtml(d.name || pretty(d.id))}${native}</div>
      <span class="p-type ${d.kind}">${TYPE_NAMES[d.kind]}</span>
      <p>${escapeHtml(d.definition || "")}</p>${meta ? `<div class="p-meta">${meta}</div>` : ""}`;
    const r = el.getBoundingClientRect();
    pop.classList.add("show");
    const w = pop.offsetWidth, h = pop.offsetHeight;
    const left = Math.min(Math.max(12, r.left + r.width / 2 - w / 2), window.innerWidth - w - 12);
    const top = r.bottom + 8 + h < window.innerHeight ? r.bottom + 8 : r.top - h - 8;
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
  };
  const hide = () => { current = null; pop.classList.remove("show"); };

  document.addEventListener("mouseover", (e) => { const el = e.target.closest("[data-def]"); if (el) show(el); });
  document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-def]")) hide(); });
  document.addEventListener("focusin", (e) => { const el = e.target.closest("[data-def]"); if (el) show(el); });
  document.addEventListener("focusout", hide);
  document.addEventListener("click", (e) => {
    const el = e.target.closest("[data-def]");
    if (el && el !== current) show(el); else if (!el) hide();
  });
  document.addEventListener("scroll", hide, { capture: true, passive: true });
  document.addEventListener("keydown", (e) => e.key === "Escape" && hide());
}

function renderTaskA(data, ex) {
  const rows = [
    ["all", "all", "Overall"], ["emotion_type", "culture_bound", "Culture-bound"], ["emotion_type", "shared", "Shared"],
    ["expression", "explicit", "Explicit"], ["expression", "implicit", "Implicit"], ["emotion_type", "none", "None/practical"],
  ];
  const cell = (by, level, model) => {
    const m = metric(data, by, level, model);
    const ci = m.acc_upper > m.acc_lower ? `<span class="ci">${pct(m.acc_lower)}–${pct(m.acc_upper)}</span>` : "";
    return `<td>${pct(m.accuracy)}${ci}</td>`;
  };
  $("acc").innerHTML = `<thead><tr><th>Accuracy</th><th>n</th>${MODELS.map((m) => `<th class="${m}">${SHORT[m]}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(([by, level, label]) =>
      `<tr><td>${label}</td><td>${metric(data, by, level, "gemma").n}</td>${MODELS.map((m) => cell(by, level, m)).join("")}</tr>`).join("") +
    "</tbody>";

  const drawMatrix = (model) => {
    const { predicted, rows: cm } = data.confusion[model];
    $("cm").innerHTML = `<thead><tr><th></th>${predicted.map((p) => `<th>${pretty(p)}</th>`).join("")}</tr></thead><tbody>` +
      cm.map((r) => {
        const total = sum(r.counts) || 1;
        return `<tr><th class="rowh">${pretty(r.gold)}</th>${r.counts.map((c, i) => {
          const share = c / total;
          const diag = predicted[i] === r.gold ? "outline:2px solid #1e293b;outline-offset:-2px;" : "";
          return `<td style="background:rgba(${RGB[model]},${share.toFixed(2)});color:${share > 0.45 ? "#fff" : "inherit"};${diag}" title="${c} posts">${Math.round(share * 100)}</td>`;
        }).join("")}</tr>`;
      }).join("") + "</tbody>";
  };
  tabs($("cm-tabs"), MODELS.map((m) => [m, SOURCES[m]]), drawMatrix);

  const g = ex.gold.emotion;
  $("ex-taskA").innerHTML = MODELS.map((model) => {
    const p = ex.task_a[model];
    const ok = p.emotion === g;
    return `<div class="bubble reply ${model}"><div class="who"><i></i>${SOURCES[model]}</div>
      <code>{"emotion": "${p.emotion}", "cultural_concept": "${p.cultural_concept}", "confidence": ${p.confidence}}</code>
      <div class="verdict ${ok ? "ok" : "miss"}">${ok ? "✓ matches the gold label" : `✗ gold label is <b>${pretty(g)}</b>`}</div></div>`;
  }).join("");
}

function renderTaskB(data, ex) {
  let lang = "taglish";
  let cond = "P0";
  const lengths = Object.fromEntries(data.reply_length.map((r) => [r.source_condition, r["50%"]]));
  const draw = () => {
    $("sd-post").innerHTML = renderPost(lang === "taglish" ? ex.masked : ex.gloss);
    for (const m of MODELS) $(`sd-${m}`).textContent = ex.replies[m][cond];
    $("sd-community").textContent = ex.replies.community;
    $("sd-caption").textContent =
      `In the study, median reply length under ${cond} was ${Math.round(lengths[`sealion_${cond}`])} words for SEA-LION and ` +
      `${Math.round(lengths[`gemma_${cond}`])} for Gemma, against ${Math.round(lengths.community)} for community replies.`;
  };
  tabs($("lang-tabs"), [["taglish", "Taglish"], ["english", "English gloss"]], (k) => { lang = k; draw(); });
  tabs($("cond-tabs"), [["P0", "P0"], ["P-Oracle", "P-Oracle"]], (k) => { cond = k; draw(); });

  const formatPrompt = (text) => escapeHtml(text)
    .replace(/(Background from a trained reader[\s\S]*?do not name or quote these labels\.)/, '<span class="oracle">$1</span>')
    .replace(/\{\{(\w+)\}\}/g, '<span class="slot">{{$1}}</span>');
  tabs($("prompt-tabs"), [["P0", "P0 prompt"], ["P-Oracle", "P-Oracle prompt"], ["taskA", "Task A prompt"]],
    (key) => { $("prompt").innerHTML = formatPrompt(data.prompts[key]); });
}

function renderRatings(data) {
  const rows = [
    ["community", "none", "Community"],
    ["sealion", "P0", "SEA-LION P0"], ["sealion", "P-Oracle", "SEA-LION Oracle"],
    ["gemma", "P0", "Gemma P0"], ["gemma", "P-Oracle", "Gemma Oracle"],
  ];
  const find = (s, c) => data.mean_ratings.find((r) => r.source === s && r.condition === c);
  $("ratings").innerHTML = `<div class="rubric">${Object.entries(DIMENSIONS).map(([dim, [fil, en]]) => `
    <div class="dim"><span class="fil">${fil}</span><span class="en">${en}</span>${rows.map(([s, c, label]) => {
      const v = find(s, c)[dim];
      return `<div class="gbar"><span>${label}</span>
        <span class="track"><span class="fill ${c === "P-Oracle" ? "oracle" : ""}" style="width:${(v / 5) * 100}%;background:${COLORS[s]}"></span></span>
        <span class="val">${v.toFixed(2)}</span></div>`;
    }).join("")}</div>`).join("")}</div>
    <p class="caption">Raw mean of both raters on a 1–5 scale. Lighter bars are P-Oracle. The paper's estimates come from linear mixed models.</p>`;

  const fits = Object.fromEntries(data.best_fit.map((b) => [b.source, b]));
  $("bestfit-takeaway").textContent = `SEA-LION's reply was picked as the best fit most often, and the community's least (${pct(fits.community.rate, 0)}).`;
  $("bestfit").innerHTML = ["sealion", "gemma", "community"]
    .map((s) => bar(SOURCES[s], fits[s].rate, 1, pct(fits[s].rate, 0), COLORS[s], `${fits[s].wins} of ${fits[s].n_posts} posts`))
    .join("");

  const mix = Object.fromEntries(data.strategy_mix.map((s) => [s.source, s]));
  $("strategy-takeaway").textContent =
    `Both models give more relational advice than the community (${pct(mix.gemma.relational, 0)} and ${pct(mix.sealion.relational, 0)} vs ${pct(mix.community.relational, 0)}).`;
  $("strategy").innerHTML = ["sealion", "gemma", "community"].map((src) => `<div class="stack-row"><span>${SHORT[src]}</span>
      <div class="stack">${Object.entries(STRATEGIES).map(([k, [bg, fg]]) =>
        `<div style="width:${mix[src][k] * 100}%;background:${bg};color:${fg}">${mix[src][k] >= 0.08 ? pct(mix[src][k], 0) : ""}</div>`).join("")}</div></div>`).join("") +
    `<div class="legend">${Object.entries(STRATEGIES).map(([k, [bg]]) => `<span><i style="background:${bg}"></i>${pretty(k)}</span>`).join("")}</div>`;
}

function renderFindings(data) {
  const acc = (by, level, model) => metric(data, by, level, model).accuracy;
  const oracle = data.oracle_effect.map((o) => o.mean_delta);
  const cards = [
    ["RQ1 · Recognition", "Implicit emotion is the hard part",
      `Both models got about ${pct(acc("all", "all", "sealion"), 0)} of posts right. Implied emotions were mostly missed (${pct(acc("expression", "implicit", "gemma"), 0)}–${pct(acc("expression", "implicit", "sealion"), 0)}), while culture-bound ones were not harder (${pct(acc("emotion_type", "culture_bound", "gemma"), 0)}). Neither model ever predicted none/practical.`],
    ["RQ2 · Advice quality", "More empathic, not more culturally fitting",
      "Raters scored LLM replies higher than community replies on empathy and about the same on helpfulness. Cultural fit did not differ, and community replies scored best on register."],
    ["RQ3 · Regional model", "Adaptation changes the writing, not the reading",
      "SEA-LION was no more accurate than Gemma, but raters picked its reply as the best fit most often."],
    ["RQ4 · Perception vs response", "Knowing the emotion does not fix the advice",
      `Giving the model the gold emotion did not improve its advice (P-Oracle − P0: ${Math.min(...oracle).toFixed(2)} to ${Math.max(...oracle).toFixed(2)} points). The weak point is response generation.`],
  ];
  $("findings").innerHTML = cards.map(([rq, title, text]) => `<div class="card"><div class="rq">${rq}</div><h3>${title}</h3><p>${text}</p></div>`).join("");
  const alphas = data.reliability.filter((r) => r.measure.includes("α"))
    .map((r) => `${r.measure.split(" ")[0].replace("_", " ")} ${r.value.toFixed(2)}`).join(", ");
  $("reliability").innerHTML = `<b>Read the ratings with caution.</b> Agreement between raters was low (Krippendorff's α: ${alphas}), and LLM replies were about twice as long as community replies.`;
}

async function main() {
  setupDeck(); // first, so the deck works even if the data fails to load
  const [data, ex] = await Promise.all(["data.json", "example.json"].map((f) => fetch(f).then((r) => r.json())));
  renderHero(data);
  renderHeadline(data);
  renderCollection(data, ex);
  renderMasking(data, ex);
  renderSampling(data, ex);
  renderAnnotation(data, ex);
  renderTaskA(data, ex);
  renderTaskB(data, ex);
  renderRatings(data);
  renderFindings(data);
}

main().catch((err) => {
  document.querySelector(".slide .inner").insertAdjacentHTML("afterbegin",
    `<p class="callout">Could not load data (${escapeHtml(String(err))}). Serve this folder over HTTP: <code>python -m http.server -d web</code>.</p>`);
});
