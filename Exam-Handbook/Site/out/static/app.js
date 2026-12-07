(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* ---------- maths ---------- */
  if (window.katex) {
    $$(".math-inline, .math-block").forEach((el) => {
      try { katex.render(el.textContent, el, { displayMode: el.classList.contains("math-block"), throwOnError: false }); } catch (e) {}
    });
  }

  /* ---------- theme ---------- */
  $("#themeBtn").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) {}
  });

  /* ---------- mobile menu ---------- */
  $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
  const active = $(".nav-group a.active");
  if (active) active.scrollIntoView({ block: "center" });

  /* ---------- copy buttons ---------- */
  $$(".code .copy").forEach((b) =>
    b.addEventListener("click", () => {
      const code = b.closest(".code").querySelector("pre").innerText;
      const done = () => { b.textContent = "Copied ✓"; b.classList.add("done"); setTimeout(() => { b.textContent = "Copy"; b.classList.remove("done"); }, 1400); };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(code).then(done, fallback);
      else fallback();
      function fallback() {
        const ta = document.createElement("textarea"); ta.value = code; document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (e) {} ta.remove();
      }
    })
  );

  /* ---------- lightbox ---------- */
  const lb = $("#lightbox");
  document.addEventListener("click", (e) => {
    const img = e.target.closest(".fig img, .slide-card img");
    if (img) {
      lb.querySelector("img").src = img.src;
      const cap = img.closest("figure").querySelector("figcaption");
      lb.querySelector(".lb-cap").textContent = cap ? cap.textContent : "";
      lb.hidden = false;
    } else if (e.target.closest("#lightbox")) lb.hidden = true;
  });

  /* ---------- term tooltips ---------- */
  const tip = $("#tip");
  let tipTimer;
  document.addEventListener("mouseover", (e) => {
    const a = e.target.closest("a.term");
    if (!a || !window.TERMS) return;
    const t = TERMS[a.dataset.term];
    if (!t) return;
    clearTimeout(tipTimer);
    tip.innerHTML = `<div class="tip-name">${esc(t.n)}</div>${t.h}<div class="tip-more">click for the full explanation</div>`;
    tip.hidden = false;
    if (window.katex) $$(".math-inline, .math-block", tip).forEach((el) => { try { katex.render(el.textContent, el, { throwOnError: false }); } catch (x) {} });
    const r = a.getBoundingClientRect();
    const w = Math.min(420, innerWidth - 20);
    tip.style.left = Math.max(10, Math.min(scrollX + r.left, scrollX + innerWidth - w - 10)) + "px";
    tip.style.top = scrollY + r.bottom + 8 + "px";
  });
  document.addEventListener("mouseout", (e) => {
    if (e.target.closest("a.term")) tipTimer = setTimeout(() => (tip.hidden = true), 120);
  });
  tip.addEventListener("mouseover", () => clearTimeout(tipTimer));
  tip.addEventListener("mouseleave", () => (tip.hidden = true));

  /* ---------- scrollspy ---------- */
  const tocLinks = $$("#toc a");
  if (tocLinks.length) {
    const targets = tocLinks.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
    const spy = () => {
      let cur = targets[0];
      for (const t of targets) if (t.getBoundingClientRect().top < 120) cur = t;
      tocLinks.forEach((a) => a.classList.toggle("active", cur && a.hash === "#" + cur.id));
    };
    addEventListener("scroll", spy, { passive: true }); spy();
  }

  /* ---------- search ---------- */
  const modal = $("#searchModal"), input = $("#searchInput"), list = $("#searchResults");
  let fuse = null, kind = "all", results = [], sel = 0, timer;
  const data = (window.SEARCH_INDEX || []).map((d) => ({ ...d, all: `${d.t} ${d.kw} ${d.p} ${d.x}` }));
  function getFuse() {
    if (!fuse) fuse = new Fuse(data, {
      keys: [{ name: "t", weight: 4 }, { name: "kw", weight: 2 }, { name: "all", weight: 1 }],
      includeMatches: true, ignoreLocation: true, threshold: 0.34, minMatchCharLength: 2,
      useExtendedSearch: true, ignoreFieldNorm: true,
    });
    return fuse;
  }
  function open() { modal.hidden = false; input.focus(); input.select(); if (input.value) run(); }
  function close() { modal.hidden = true; }
  $("#searchBtn").addEventListener("click", open);
  modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
  $$("#searchFilters button").forEach((b) => b.addEventListener("click", () => {
    kind = b.dataset.k; $$("#searchFilters button").forEach((x) => x.classList.toggle("on", x === b)); run(); input.focus();
  }));
  input.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 90); });


  /* ---------- question mode: paste a whole exam question ----------
     Long queries (or short ones with few hits) are ranked by TF-IDF instead of "every word must match":
     exam boilerplate is dropped, words are stemmed, everyday phrasing is mapped to course terms (SYN),
     and results come back grouped by kind. */
  const STOP = new Set(("a an the of to in on at is are was were be been being it its this that these those and or not no nor with for from by as if then than so we you i me my can could do does did done how what which when where who whom why will would should shall may might must has have had there here their them they he she his her our your following question questions answer answers select choose choice correct wrong true false statement statements one two three each every given use using used apply applied result results value values number numbers many much test grade code run python import numpy np cv2 cv print get step steps after before into out only all any both between about above below over under such same other another also most more less best very approximately approx closest nearest following consider perform show shows please want need needs make makes let assume assuming suppose case example option options below mark marked "
    + "property properties determine determined approximate taking take takes while around within png jpg jpeg file files download link figure figures shown provided obtain obtained calculate compute computed find found report rounded round decimal decimals "
    + "rng rs seed random randomstate default_rng astype uint8 float32 float64 int array arrays shape full zeros ones clip copy return def range len list dict tuple none true false").split(" "));
  const stem = (w) => {
    if (w.length > 5 && w.endsWith("ies")) return w.slice(0, -3) + "y";
    if (w.length > 6 && w.endsWith("ing")) w = w.slice(0, -3);
    else if (w.length > 5 && w.endsWith("ed")) w = w.slice(0, -2);
    else if (w.length > 4 && w.endsWith("es") && /(ch|sh|x|ss)es$/.test(w)) w = w.slice(0, -2);
    else if (w.length > 3 && w.endsWith("s") && !/(ss|us|is)$/.test(w)) w = w.slice(0, -1);
    if (w.length > 4 && w.endsWith("e")) w = w.slice(0, -1);
    return w;
  };
  const toks = (s) => {
    const out = [];
    s = s.normalize("NFKD").replace(/[̀-ͯ]/g, "").replace(/θ/g, " theta ").replace(/ρ/g, " rho ").replace(/λ/g, " lambda eigenvalue ")
      .replace(/σ/g, " sigma ").replace(/\bcolou?r/gi, "color").replace(/\bgrey/gi, "gray").replace(/\bneighbou?r/gi, "neighbor")
      .replace(/\bnormalis/gi, "normaliz").replace(/\boptimis/gi, "optimiz").replace(/\bcentre/gi, "center");
    for (const raw of s.match(/[A-Za-z][A-Za-z0-9]*/g) || []) {
      const l = raw.toLowerCase();
      if ((l.length > 1 || raw === "k") && !STOP.has(l)) out.push(stem(l));
      const parts = raw.replace(/([a-z0-9])([A-Z])/g, "$1 $2").split(" ");   // camelCase: findFundamentalMat -> find fundamental mat
      if (parts.length > 1) for (const x of parts) { const y = x.toLowerCase(); if (y.length > 2 && !STOP.has(y)) out.push(stem(y)); }
    }
    return out;
  };
  // everyday phrasing in exam questions -> the words the handbook uses
  const SYN = [
    [/picture|photo/i, "image"], [/\bgroups?\b|grouping/i, "cluster clustering"], [/unknown number of (groups|clusters)|arbitrary shape/i, "dbscan density"],
    [/fill\w*[^.?]{0,20}(hole|gap)|close\w* (the )?(gap|hole)/i, "closing morphology"], [/remov\w*[^.?]{0,20}(small|tiny|speck|noise)/i, "opening morphology"],
    [/salt|pepper|isolated (white|black|bright|dark)/i, "median salt pepper"], [/blob|how many objects|count\w* (the )?objects/i, "connected components"],
    [/duplicate|overlapping (box|detection)|same object[^.?]*box/i, "nms non maximum suppression iou"], [/overlap/i, "iou intersection union"],
    [/only rotat|pure(ly)? rotat|rotat\w* only|without translat|panorama/i, "homography rotation"], [/\bplanar|a plane\b|flat (scene|surface|wall)/i, "homography plane"],
    [/same (row|scanline|line)|row.aligned|scan.?line/i, "rectified rectification epipolar"], [/vote|voting/i, "hough accumulator"],
    [/how far|distance to the (object|point|camera)|range to/i, "depth"], [/brightness/i, "intensity"], [/\bblur|smooth/i, "gaussian filter smoothing"],
    [/zero.crossing|second derivative/i, "laplacian hessian"], [/curvature/i, "hessian eigenvalue"], [/neural|network|trained|deep|learn/i, "learned"],
    [/revisit|return\w* to[^.?]*(place|start|location)|same place/i, "loop closure"], [/grow\w*[^.?]*(time|distance)|accumulat\w* error/i, "drift"],
    [/(known|real|true|metric|absolute) (size|scale|distance)/i, "scale monocular"], [/neighbou?rs? vote|closest (samples|points) vote/i, "knn"],
    [/without labels|unlabel/i, "unsupervised clustering"], [/information (kept|retained|lost)|keep\w*[^.?]*variance/i, "explained variance pca"],
    [/fus(e|ion|ing)|combin\w* (two )?sensors/i, "kalman sensor fusion"], [/\b(roll|pitch|yaw)\b/i, "euler quaternion gimbal"], [/time.of.flight|laser/i, "lidar"],
    [/textureless|uniform (region|wall)|white wall|plain wall/i, "texture correspondence"], [/steepest/i, "gradient descent"],
    [/where is the camera|camera (position|location)/i, "camera center extrinsics"], [/focal|principal point|skew/i, "intrinsics"], [/\b3\s*[x×]\s*4\b/i, "projection matrix"],
    [/(minimum|at least|how many)[^.?]{0,40}(point|correspondence|pair|match)/i, "minimum points degrees freedom"], [/degrees? of freedom|\bdof\b/i, "degrees freedom"],
    [/wrong match|bad match|outlier/i, "ransac outlier inlier"], [/uncertain|covariance|variance/i, "variance covariance"], [/\bE and F\b|essential.*fundamental|fundamental.*essential/i, "essential fundamental"],
    [/corner/i, "harris corner"], [/edge/i, "edge gradient"], [/move\w*|motion|displacement/i, "motion flow"], [/rotat/i, "rotation"], [/align|overlay|register/i, "registration icp"],
    [/lane|road marking/i, "line hough"], [/\b(coins?|balls?|wheels?|circular)\b/i, "circle"], [/wall|floor|ground|table/i, "plane"], [/frames? (selected|subset)|subset of (the )?frames/i, "keyframe"],
    [/(every|each|per) pixel[^.?]*(class|label)/i, "semantic segmentation"], [/speed/i, "velocity"], [/predict\w*[^.?]*(next|future)/i, "prediction kalman"],
  ];
  let IDX = null;
  function buildIdx() {   // per entry: weighted term frequencies over title (3), keywords (2), path (0.5), text (1)
    const df = {};
    for (const d of data) {
      const tf = {};
      for (const [txt, w] of [[d.t, 3], [d.kw || "", 2], [d.p || "", 0.5], [d.x || "", 1]]) {
        const seen = {};
        for (const t of toks(txt)) seen[t] = (seen[t] || 0) + 1;
        for (const t in seen) tf[t] = (tf[t] || 0) + w * Math.min(seen[t], 4);
      }
      d._tf = tf;
      for (const t in tf) df[t] = (df[t] || 0) + 1;
    }
    IDX = { df, n: data.length, voc: Object.keys(df) };
  }
  function qterms(q) {
    if (!IDX) buildIdx();
    const w = {}, used = [];
    const T = [...new Set(toks(q.replace(/\b(?:rs|rng|np\.random)\.\w+/g, " ")))];
    for (const t of T) {
      if (IDX.df[t]) { w[t] = 1; used.push(t); continue; }
      if (t.length >= 4) {   // not in the handbook: try a prefix ("rectif" -> "rectification")
        const pre = IDX.voc.filter((v) => v.startsWith(t)).sort((a, b) => IDX.df[b] - IDX.df[a]).slice(0, 2);
        pre.forEach((v) => { w[v] = Math.max(w[v] || 0, 0.7); }); if (pre.length) used.push(pre[0]);
      }
    }
    for (const [re, x] of SYN) if (re.test(q)) for (const t of toks(x)) if (IDX.df[t]) { w[t] = Math.max(w[t] || 0, 1.2); if (!used.includes(t)) used.push(t); }
    return { w, used };
  }
  const kindMul = { calc: 1.3, term: 1.35, section: 1.2, code: 1.1, question: 1.0, slide: 0.9, page: 0.55 };
  function rankTfidf(q) {
    const { w, used } = qterms(q);
    const scored = [];
    for (const d of data) {
      let s = 0, hits = 0;
      for (const t in w) { const f = d._tf[t]; if (f) { s += w[t] * Math.log(1 + IDX.n / IDX.df[t]) * f / (f + 1.5); hits++; } }
      if (s > 0) scored.push([s * (kindMul[d.k] || 1) * (1 + 0.15 * hits), d]);
    }
    scored.sort((a, b) => b[0] - a[0]);
    return { list: scored.map((x) => x[1]), used };
  }
  const GROUPS = [["calc", "Calculators", 3], ["term", "Glossary", 4], ["section", "Theory", 6], ["code", "Code", 5], ["question", "Mock questions", 4], ["slide", "Slides", 5]];

  function snippet(item, q) {
    const text = item.x || "";
    const words = q.toLowerCase().split(/\s+/).filter((w) => w.length > 1 && !/^[=!'^]/.test(w));
    const lower = text.toLowerCase();
    let at = -1;
    for (const w of words) { at = lower.indexOf(w); if (at >= 0) break; }
    if (at < 0) { // fuzzy hit: use Fuse's match indices if available
      const m = (item._m || []).find((m) => m.key === "all");
      if (m && m.indices.length) { const off = `${item.t} ${item.kw} ${item.p} `.length; at = Math.max(0, m.indices[0][0] - off); }
      else at = 0;
    }
    const start = Math.max(0, at - 60);
    let s = (start ? "…" : "") + text.slice(start, start + 220);
    s = esc(s);
    for (const w of words) s = s.replace(new RegExp("(" + w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig"), "<mark>$1</mark>");
    return s;
  }
  function run() {
    const q = input.value.trim().replace(/\s+/g, " ");
    if (!q) { list.innerHTML = '<li class="search-empty">Start typing. Try <b>fitness</b>, <b>camera center</b>, <b>kalman missing</b>, <b>kabsch reflection</b>.</li>'; results = []; return; }
    // Tier 1: entries containing EVERY typed word at the START of a word ("imu" must not match "minimum"), scored.
    // Glossary terms rank first, then sections and code, then slides; whole pages last (their keyword lists are long).
    // Tier 2: fuzzy matches (typos).
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    const kindBonus = { calc: 5, term: 8, section: 3, code: 2, question: 2, slide: 1, page: 0 };
    const isWordChar = (c) => /[a-z0-9]/.test(c);
    const count = (text, w, max) => { // occurrences of w at a word start, capped
      let n = 0, i = text.indexOf(w);
      while (i >= 0 && n < max) { if (i === 0 || !isWordChar(text[i - 1]) || !isWordChar(w[0])) n++; i = text.indexOf(w, i + 1); }
      return n;
    };
    const exact = [];
    for (const d of data) {
      const all = d._l || (d._l = d.all.toLowerCase()), t = d._t || (d._t = d.t.toLowerCase()), kw = d._k || (d._k = (d.kw || "").toLowerCase());
      if (!words.every((w) => count(all, w, 1))) continue;
      let sc = kindBonus[d.k] || 0;
      for (const w of words) {
        if (count(t, w, 1)) sc += 12;
        else if (count(kw, w, 1)) sc += d.k === "page" ? 2 : 8;
        sc += count(all, w, 4);
      }
      const phrase = words.join(" ");
      if (t === phrase || kw.split(/\s*,\s*/).includes(phrase)) sc += 30;
      else if (t.includes(phrase)) sc += 12;
      exact.push([sc, d]);
    }
    exact.sort((a, b) => b[0] - a[0]);
    const nWords = toks(q).length;
    if (nWords >= 5 || exact.length < 3) {               // QUESTION MODE
      const { list: ranked, used } = rankTfidf(q);
      const seenQ = new Set(exact.length && nWords < 5 ? exact.slice(0, 5).map((e) => e[1].u) : []);
      const pool = [...(nWords < 5 ? exact.slice(0, 5).map((e) => e[1]) : []), ...ranked.filter((d) => !seenQ.has(d.u))];
      const filt = pool.filter((d) => kind === "all" || d.k === kind || (kind === "section" && d.k === "page"));
      results = []; let html = `<li class="r-used">Searching for: ${used.length ? used.slice(0, 14).map((t) => `<b>${esc(t)}</b>`).join(" · ") : "(no course words found)"}</li>`;
      if (kind === "all") {
        for (const [k, label, n] of GROUPS) {
          const g = filt.filter((d) => d.k === k || (k === "section" && d.k === "page")).slice(0, n);
          if (!g.length) continue;
          html += `<li class="r-group">${label}</li>`;
          for (const d of g) { results.push(d); html += item(d, results.length - 1, used.join(" ")); }
        }
      } else for (const d of filt.slice(0, 40)) { results.push(d); html += item(d, results.length - 1, used.join(" ")); }
      sel = 0;
      list.innerHTML = results.length ? html : '<li class="search-empty">No match. Try fewer or different words.</li>';
      return;
    }
    let fz = getFuse().search(q, { limit: 80 }).map((r) => ({ ...r.item, _m: r.matches }));
    const seen = new Set(), merged = [];
    for (const d of [...exact.map((e) => e[1]), ...fz]) { if (!seen.has(d.u)) { seen.add(d.u); merged.push(d); } }
    results = merged.filter((d) => kind === "all" || d.k === kind || (kind === "section" && d.k === "page")).slice(0, 60);
    sel = 0;
    if (!results.length) { list.innerHTML = '<li class="search-empty">No match. Try fewer or different words.</li>'; return; }
    list.innerHTML = results.map((d, i) => item(d, i, q)).join("");
  }
  function item(d, i, q) {
    return `<li class="r-item${i === 0 ? " sel" : ""}"><a href="${d.u}">
      <div class="r-top"><span class="r-kind ${d.k}">${d.k === "section" ? "§" : d.k === "question" ? "mock Q" : d.k === "calc" ? "calculator" : d.k}</span><span class="r-title">${esc(d.t)}</span><span class="r-path">${esc(d.p)}</span></div>
      <div class="r-snip">${snippet(d, q)}</div></a></li>`;
  }
  function move(d) {
    const lis = $$("li.r-item", list); if (!lis.length) return;
    lis[sel] && lis[sel].classList.remove("sel");
    sel = (sel + d + lis.length) % lis.length;
    lis[sel].classList.add("sel"); lis[sel].scrollIntoView({ block: "nearest" });
  }
  function go(newTab) {
    const d = results[sel]; if (!d) return;
    if (newTab) window.open(d.u, "_blank");
    else { close(); location.href = d.u; }
  }
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
    else if (e.key === "Enter") { e.preventDefault(); go(e.metaKey || e.ctrlKey); }
    else if (e.key === "Escape") close();
  });
  document.addEventListener("keydown", (e) => {
    const typing = /INPUT|TEXTAREA/.test(document.activeElement.tagName);
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); modal.hidden ? open() : close(); }
    else if (e.key === "/" && !typing) { e.preventDefault(); open(); }
    else if (e.key === "Escape") { close(); lb.hidden = true; tip.hidden = true; }
    else if (!typing && modal.hidden && (e.key === "[" || e.key === "]")) {
      const a = $(e.key === "[" ? ".prevnext .prev" : ".prevnext .next"); if (a) location.href = a.href;
    }
  });
})();
