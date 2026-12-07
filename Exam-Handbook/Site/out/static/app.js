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
    const q = input.value.trim();
    if (!q) { list.innerHTML = '<li class="search-empty">Start typing. Try <b>fitness</b>, <b>camera center</b>, <b>kalman missing</b>, <b>kabsch reflection</b>.</li>'; results = []; return; }
    // Tier 1: entries containing EVERY typed word at the START of a word ("imu" must not match "minimum"), scored.
    // Glossary terms rank first, then sections and code, then slides; whole pages last (their keyword lists are long).
    // Tier 2: fuzzy matches (typos).
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    const kindBonus = { term: 8, section: 3, code: 2, question: 2, slide: 1, page: 0 };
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
    let fz = getFuse().search(q, { limit: 80 }).map((r) => ({ ...r.item, _m: r.matches }));
    const seen = new Set(), merged = [];
    for (const d of [...exact.map((e) => e[1]), ...fz]) { if (!seen.has(d.u)) { seen.add(d.u); merged.push(d); } }
    results = merged.filter((d) => kind === "all" || d.k === kind || (kind === "section" && d.k === "page")).slice(0, 60);
    sel = 0;
    if (!results.length) { list.innerHTML = '<li class="search-empty">No match. Try fewer or different words.</li>'; return; }
    list.innerHTML = results.map((d, i) => `<li class="${i === 0 ? "sel" : ""}"><a href="${d.u}">
      <div class="r-top"><span class="r-kind ${d.k}">${d.k === "section" ? "§" : d.k === "question" ? "mock Q" : d.k}</span><span class="r-title">${esc(d.t)}</span><span class="r-path">${esc(d.p)}</span></div>
      <div class="r-snip">${snippet(d, q)}</div></a></li>`).join("");
  }
  function move(d) {
    const lis = $$("li", list); if (!lis.length) return;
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
