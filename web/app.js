// Payo Benchmark pipeline demo. Renders data.json (real results) and example.json (invented example).

const STAGES = [
  ["collect", "Collect"], ["mask", "Mask"], ["sample", "Sample"], ["annotate", "Annotate"],
  ["taskA", "Task A"], ["taskB", "Task B"], ["rate", "Rate"], ["analyze", "Analyze"],
];
const SOURCES = { community: "Community", gemma: "Gemma 3 4B", sealion: "SEA-LION v4 4B" };
const COLORS = { community: "var(--community)", gemma: "var(--gemma)", sealion: "var(--sealion)" };
const DIMENSIONS = { empathy: "Empathy", cultural_fit: "Cultural fit", helpfulness: "Helpfulness", register_tone: "Register" };
const STRATEGIES = { relational: "#b4442f", autonomy: "#2f6db4", neutral_practical: "#8a8f98" };

const $ = (id) => document.getElementById(id);
const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
const pretty = (id) => id.replaceAll("_", " ");
const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function bar(label, value, max, display, color = "var(--accent)", note = "") {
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

function renderHero(data) {
  const overall = data.metrics.filter((m) => m.by === "all");
  const best = Math.max(...overall.map((m) => m.accuracy));
  const kappa = data.kappa.find((k) => k.field === "emotion_final");
  $("hero-stats").innerHTML = [
    [data.emotion_counts.reduce((s, e) => s + e.n_after, 0), "posts in the benchmark"],
    [`≈${Math.round(best * 100)}%`, "emotion recognition accuracy"],
    [`κ = ${kappa.kappa.toFixed(2)}`, "agreement between annotators"],
    ["0%", "practical requests recognised"],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
}

function renderNav() {
  $("stage-nav").innerHTML = STAGES.map(([id, label], i) => `<a href="#${id}">${i + 1}. ${label}</a>`).join("");
  const links = [...$("stage-nav").querySelectorAll("a")];
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${entry.target.id}`));
    }
  }, { rootMargin: "-40% 0px -55% 0px" });
  document.querySelectorAll(".stage").forEach((s) => observer.observe(s));
}

function renderCollection(data, ex) {
  const max = data.attrition[0].posts;
  $("funnel").innerHTML = data.attrition
    .map((r) => bar(r.step, r.posts, max, r.posts.toLocaleString(), "var(--accent)", r.reason))
    .join("");
  $("ex-raw").innerHTML = renderPost(ex.raw);
}

function renderMasking(data, ex) {
  const max = Math.max(...data.pii.map((p) => p.replacements));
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
  const excluded = data.exclusions.reduce((s, e) => s + e.n, 0);
  $("exclusions").innerHTML = `<h3>Excluded (${excluded} posts)</h3>` +
    data.exclusions.map((e) => bar(pretty(e.exclude_reason), e.n, max, e.n)).join("");
  $("ex-prescreen").innerHTML = renderPost(ex.masked, ex.prescreen.keywords_hit) +
    `<p class="caption">Keyword hits mark this post as <b>${ex.prescreen.stratum}</b>.</p>`;
}

function renderAnnotation(data, ex) {
  const kappa = data.kappa.find((k) => k.field === "emotion_final");
  $("kappa").textContent = `Agreement on the double-annotated posts: Cohen's κ = ${kappa.kappa.toFixed(2)} (n = ${kappa.n_posts}).`;
  const counts = Object.fromEntries(data.emotion_counts.map((e) => [e.emotion, e]));
  const merges = data.schema.merges;
  const chip = (e) => {
    const c = counts[e.id];
    const merged = merges[e.id];
    const title = `${e.definition}${merged ? ` (merged into ${pretty(merged)})` : ""}`;
    const native = e.native_term && e.native_term !== e.id ? ` · ${e.native_term}` : "";
    return `<span class="chip ${e.type} ${merged ? "merged" : ""}" title="${escapeHtml(title)}">${e.name}${native}<span class="n">${c ? c.n_after || "" : ""}</span></span>`;
  };
  const groups = [["culture_bound", "Culture-bound emotions"], ["shared", "Shared emotions"], ["none", "No emotion"]];
  $("labels").innerHTML = groups.map(([type, title]) => `<div class="label-group"><h3>${title}</h3><div class="chips">
      ${data.schema.emotions.filter((e) => e.type === type).map(chip).join("")}</div></div>`).join("") +
    `<div class="label-group"><h3>Cultural concepts</h3><div class="chips">${data.schema.concepts
      .map((c) => `<span class="chip none" title="${escapeHtml(c.definition || "")}">${c.name || pretty(c.id)}</span>`).join("")}</div></div>
    <p class="caption">Numbers are post counts after merging. Struck-through labels were merged (hover for definitions).</p>`;
  const g = ex.gold;
  $("ex-gold").innerHTML = `<div class="chips">
    <span class="chip culture_bound">emotion: ${pretty(g.emotion)}</span>
    <span class="chip none">concept: ${pretty(g.cultural_concept)}</span>
    <span class="chip none">expression: ${g.expression}</span>
    <span class="chip none">domain: ${g.domain}</span></div>`;
}

function renderTaskA(data, ex) {
  const rows = [
    ["all", "all", "Overall"], ["emotion_type", "culture_bound", "Culture-bound"], ["emotion_type", "shared", "Shared"],
    ["expression", "explicit", "Explicit"], ["expression", "implicit", "Implicit"], ["emotion_type", "none", "None/practical"],
  ];
  const cell = (by, level, model) => {
    const m = data.metrics.find((x) => x.by === by && x.level === level && x.model === model);
    const ci = m.acc_upper > m.acc_lower ? `<span class="ci">${pct(m.acc_lower)}–${pct(m.acc_upper)}</span>` : "";
    return `<td>${pct(m.accuracy)}${ci}</td>`;
  };
  $("acc").innerHTML = `<thead><tr><th>Accuracy</th><th>n</th><th>Gemma</th><th>SEA-LION</th></tr></thead><tbody>` +
    rows.map(([by, level, label]) => {
      const n = data.metrics.find((x) => x.by === by && x.level === level).n;
      return `<tr><td>${label}</td><td>${n}</td>${cell(by, level, "gemma")}${cell(by, level, "sealion")}</tr>`;
    }).join("") + "</tbody>";

  const drawMatrix = (model) => {
    const { predicted, rows: cm } = data.confusion[model];
    const color = model === "gemma" ? "47,109,180" : "194,124,14";
    $("cm").innerHTML = `<thead><tr><th></th>${predicted.map((p) => `<th>${pretty(p)}</th>`).join("")}</tr></thead><tbody>` +
      cm.map((r) => {
        const total = r.counts.reduce((a, b) => a + b, 0) || 1;
        return `<tr><th class="rowh">${pretty(r.gold)}</th>${r.counts.map((c, i) => {
          const share = c / total;
          const diag = predicted[i] === r.gold ? "outline:2px solid #1f2328;outline-offset:-2px;" : "";
          return `<td style="background:rgba(${color},${share.toFixed(2)});color:${share > 0.5 ? "#fff" : "inherit"};${diag}" title="${c} posts">${Math.round(share * 100)}</td>`;
        }).join("")}</tr>`;
      }).join("") + "</tbody>";
  };
  tabs($("cm-tabs"), [["gemma", SOURCES.gemma], ["sealion", SOURCES.sealion]], drawMatrix);

  const g = ex.gold.emotion;
  $("ex-taskA").innerHTML = Object.entries(ex.task_a).map(([model, p]) =>
    `<p class="post-field"><b>${SOURCES[model]}:</b> <code>{"emotion": "${p.emotion}", "cultural_concept": "${p.cultural_concept}", "confidence": ${p.confidence}}</code>
      ${p.emotion === g ? "✅ matches gold" : `❌ gold is <b>${pretty(g)}</b>`}</p>`).join("");
}

function renderTaskB(data, ex) {
  const formatPrompt = (text) => escapeHtml(text)
    .replace(/(Background from a trained reader[\s\S]*?do not name or quote these labels\.)/, '<span class="oracle">$1</span>')
    .replace(/\{\{(\w+)\}\}/g, '<span class="slot">{{$1}}</span>');
  tabs($("prompt-tabs"), [["P0", "P0 prompt"], ["P-Oracle", "P-Oracle prompt"], ["taskA", "Task A prompt"]],
    (key) => { $("prompt").innerHTML = formatPrompt(data.prompts[key]); });

  const lengths = Object.fromEntries(data.reply_length.map((r) => [r.source_condition, r["50%"]]));
  tabs($("reply-tabs"), [["community", "Community"], ["P0", "Model · P0"], ["P-Oracle", "Model · P-Oracle"]], (key) => {
    const median = key === "community" ? lengths.community : lengths[`sealion_${key}`];
    $("ex-reply").innerHTML = `${escapeHtml(ex.replies[key])}<br><span class="caption">Median length in the study for this kind of reply: ${Math.round(median)} words.</span>`;
  });
}

function renderRatings(data) {
  const series = data.mean_ratings.map((r) => ({
    ...r, key: r.source, label: r.source === "community" ? "Community" : `${r.source === "gemma" ? "Gemma" : "SEA-LION"} ${r.condition}`,
  }));
  $("ratings").innerHTML = `<div class="rating-grid">${Object.entries(DIMENSIONS).map(([dim, title]) => `
    <div class="dim"><h3>${title}</h3><div class="dots">${series.map((s) => `
      <div class="dot-row"><span>${s.label}</span>
        <span class="track"><span class="pt" style="left:${((s[dim] - 1) / 4) * 100}%;background:${COLORS[s.key]}"></span></span>
        <span>${s[dim].toFixed(2)}</span></div>`).join("")}</div></div>`).join("")}</div>
    <p class="caption">Raw means of both raters on a 1–5 scale. The paper's estimates come from linear mixed models.</p>`;

  $("bestfit").innerHTML = data.best_fit
    .map((b) => bar(SOURCES[b.source], b.rate, 1, `${pct(b.rate, 0)}`, COLORS[b.source], `${b.wins} of ${b.n_posts} posts`))
    .join("");

  $("strategy").innerHTML = data.strategy_mix.map((s) => `<div class="stack-row"><span>${SOURCES[s.source].split(" ")[0]}</span>
      <div class="stack">${Object.entries(STRATEGIES).map(([k, c]) =>
        `<div style="width:${s[k] * 100}%;background:${c}">${s[k] >= 0.08 ? pct(s[k], 0) : ""}</div>`).join("")}</div></div>`).join("") +
    `<div class="legend">${Object.entries(STRATEGIES).map(([k, c]) => `<span><i style="background:${c}"></i>${pretty(k)}</span>`).join("")}</div>`;
}

function renderFindings(data) {
  const acc = (by, level, model) => data.metrics.find((m) => m.by === by && m.level === level && m.model === model).accuracy;
  const oracle = data.oracle_effect.map((o) => o.mean_delta);
  const cards = [
    ["RQ1 · Recognition", `Both models got about ${pct(acc("all", "all", "sealion"), 0)} of posts right. Implied emotions were the hard part (${pct(acc("expression", "implicit", "gemma"), 0)}–${pct(acc("expression", "implicit", "sealion"), 0)}), not culture-bound ones (${pct(acc("emotion_type", "culture_bound", "gemma"), 0)}). Neither model ever predicted none/practical.`],
    ["RQ2 · Advice quality", "Raters scored LLM replies higher than community replies on empathy and about the same on helpfulness. Cultural fit did not differ, and community replies scored best on register."],
    ["RQ3 · Regional model", "SEA-LION was no more accurate than Gemma, but raters picked its reply as the best fit most often. The adaptation seems to change how the model writes more than what it understands."],
    ["RQ4 · Perception vs response", `Giving the model the gold emotion did not improve its advice (P-Oracle − P0: ${Math.min(...oracle).toFixed(2)} to ${Math.max(...oracle).toFixed(2)} points). The weak point is response generation.`],
  ];
  $("findings").innerHTML = cards.map(([rq, text]) => `<div class="card"><div class="rq">${rq}</div><p>${text}</p></div>`).join("");
  const alphas = data.reliability.filter((r) => r.measure.includes("α"))
    .map((r) => `${r.measure.split(" ")[0].replace("_", " ")} ${r.value.toFixed(2)}`).join(", ");
  $("reliability").innerHTML = `<b>Read the ratings with caution.</b> Agreement between raters was low (Krippendorff's α: ${alphas}), and LLM replies were about twice as long as community replies.`;
}

async function main() {
  const [data, ex] = await Promise.all(["data.json", "example.json"].map((f) => fetch(f).then((r) => r.json())));
  renderHero(data);
  renderNav();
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
  document.querySelector("main").insertAdjacentHTML("afterbegin",
    `<p class="callout">Could not load data (${escapeHtml(String(err))}). Serve this folder over HTTP: <code>python -m http.server -d web</code>.</p>`);
});
