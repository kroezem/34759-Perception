---
title: Calculators
nav_title: "Calculators"
section: Exam tools
order: 1
summary: "Type numbers, get the answer and the substituted formula. Everything updates as you type. Lists are comma- or space-separated. Each calculator links to the theory it implements."
keywords: "calculator depth disparity Z = fB/d pinhole projection pixel SAD SSD NCC patch matching ratio test IoU NMS bounding box RANSAC iterations Kalman 1D update predict gain histogram filter Bayes posterior least squares line fit MSE Hough rho theta PCA eigenvalues covariance explained variance distance point line SVM"
---

::: tip How to use
Every box recomputes as you type and shows the **formula with your numbers substituted**, so you can check the working and not just the result. Lists: separate numbers with commas or spaces. Nothing is sent anywhere; it all runs in this page.
:::

<div class="calc-grid">

<section class="calc" id="c-depth"><h2 id="depth-from-disparity-calc">Depth from disparity</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#depth-from-disparity">Theory</a> · <span class="math-inline">Z = fB/d</span>, <span class="math-inline">d = x_L - x_R</span></p>
<label>f (pixels)<input data-k="f" value="720"></label>
<label>B (metres)<input data-k="B" value="0.12"></label>
<label>x_L (px)<input data-k="xl" value="412"></label>
<label>x_R (px)<input data-k="xr" value="394"></label>
<label>or disparity d directly (overrides)<input data-k="d" value=""></label>
<output></output></section>

<section class="calc" id="c-proj"><h2 id="pinhole-projection-calc">Pinhole projection</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#camera-projection">Theory</a> · <span class="math-inline">u = f_x X/Z + c_x</span>, <span class="math-inline">v = f_y Y/Z + c_y</span> (point already in camera coordinates)</p>
<label>f_x<input data-k="fx" value="800"></label><label>f_y<input data-k="fy" value="800"></label>
<label>c_x<input data-k="cx" value="320"></label><label>c_y<input data-k="cy" value="240"></label>
<label>X Y Z (camera frame)<input data-k="P" value="0.766 0 2.898"></label>
<output></output></section>

<section class="calc" id="c-patch"><h2 id="patch-matching-calc">Patch matching: SAD, SSD, NCC</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#local-window-methods">Theory</a> · one candidate per line: <code>x: values</code></p>
<label>left patch values<input data-k="L" value="8 10 15"></label>
<label>left patch centre x<input data-k="xl" value="56"></label>
<label>right candidates (x: values; one per line)<textarea data-k="R" rows="3">47: 9 12 14
50: 8 11 15
53: 9 10 13</textarea></label>
<label>f (px), B (m) for depth (optional)<input data-k="fB" value="360 0.15"></label>
<output></output></section>

<section class="calc" id="c-ratio"><h2 id="ratio-test-calc">Ratio test</h2>
<p class="calc-theory"><a href="02-edges-features-flow.html#matching-and-rejecting-bad-matches">Theory</a> · keep if best / second-best &lt; threshold</p>
<label>pairs "best second", one per line<textarea data-k="M" rows="4">2 8
5 8
6 8
4 5</textarea></label>
<label>threshold<input data-k="t" value="0.75"></label>
<output></output></section>

<section class="calc" id="c-iou"><h2 id="iou-and-nms-calc">IoU and NMS</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#object-detection-slides-38-41">Theory</a> · IoU = intersection / union; NMS keeps the best, drops IoU &gt; threshold</p>
<label>box format<select data-k="fmt"><option value="corners">corners: x_min y_min x_max y_max</option><option value="xywh">x y w h</option></select></label>
<label>boxes, one per line (row 1 = ID 1)<textarea data-k="B" rows="5">0 0 4 4
1 0 5 4
8 0 12 4</textarea></label>
<label>scores (same order)<input data-k="S" value="0.9 0.8 0.7"></label>
<label>IoU threshold (suppress if &gt;)<input data-k="t" value="0.5"></label>
<output></output></section>

<section class="calc" id="c-ransac"><h2 id="ransac-iterations-calc">RANSAC iterations</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#ransac">Theory</a> · <span class="math-inline">N = \dfrac{\log(1-p)}{\log(1-w^s)}</span></p>
<label>p (success probability)<input data-k="p" value="0.99"></label>
<label>w (inlier fraction)<input data-k="w" value="0.5"></label>
<label>s (sample size: line 2, homography 4, F 8, 3D rigid 3)<input data-k="s" value="2"></label>
<output></output></section>

<section class="calc" id="c-kalman"><h2 id="kalman-1d-calc">1D Kalman / Gaussian filter</h2>
<p class="calc-theory"><a href="08-state-estimation.html#the-gaussian-1d-filter">Theory</a> · update: <span class="math-inline">K = P/(P+R)</span>, <span class="math-inline">x \leftarrow x + K(z-x)</span>, <span class="math-inline">P \leftarrow (1-K)P</span>; predict: <span class="math-inline">x \leftarrow x + u</span>, <span class="math-inline">P \leftarrow P + Q</span></p>
<label>x (mean)<input data-k="x" value="10"></label><label>P (variance)<input data-k="P" value="4"></label>
<label>z (measurement; blank = skip update)<input data-k="z" value="14"></label><label>R (measurement variance)<input data-k="R" value="12"></label>
<label>u (motion; blank = skip predict)<input data-k="u" value=""></label><label>Q (motion variance)<input data-k="Q" value=""></label>
<output></output></section>

<section class="calc" id="c-hist"><h2 id="histogram-filter-calc">Histogram filter: sense and move</h2>
<p class="calc-theory"><a href="08-state-estimation.html#histogram-filter-discrete-bayes-filter">Theory</a> · posterior ∝ prior × likelihood, then normalise; move = shift (cyclic)</p>
<label>prior<input data-k="p" value="0.2 0.2 0.2 0.2 0.2"></label>
<label>likelihood of the reading per cell (blank = skip)<input data-k="l" value="0.2 0.6 0.6 0.2 0.2"></label>
<label>then move right by (cells; blank = no move; cyclic)<input data-k="m" value=""></label>
<output></output></section>

<section class="calc" id="c-line"><h2 id="least-squares-line-calc">Least-squares line, MSE</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#regression-slides-10-16">Theory</a> · slope = Cov(x, y)/Var(x), intercept = ȳ − slope·x̄</p>
<label>points "x y", one per line<textarea data-k="P" rows="4">0 1
1 3
2 4
3 6</textarea></label>
<label>predict at x =<input data-k="x" value="4"></label>
<output></output></section>

<section class="calc" id="c-hough"><h2 id="hough-calc">Hough line through points</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#hough-transform">Theory</a> · <span class="math-inline">\rho = x\cos\theta + y\sin\theta</span>, <span class="math-inline">\theta \in [0°, 180°)</span></p>
<label>point 1 "x y"<input data-k="a" value="2 2"></label>
<label>point 2 "x y" (blank: list ρ for some θ)<input data-k="b" value="4 0"></label>
<output></output></section>

<section class="calc" id="c-pca"><h2 id="pca-2d-calc">PCA of 2D points</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#dimensionality-reduction-and-pca-slides-12-17">Theory</a> · covariance (÷ N−1), eigenvalues, explained variance</p>
<label>points "x y", one per line<textarea data-k="P" rows="5">2 1
3 2
4 2
5 4
6 4</textarea></label>
<output></output></section>

<section class="calc" id="c-svm"><h2 id="hyperplane-side-calc">Side of a hyperplane (SVM)</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#support-vector-machines-slides-28-36">Theory</a> · <span class="math-inline">h(x) = w^\top x + b</span>, class = sgn(h), distance = |h|/‖w‖, margin = 2/‖w‖</p>
<label>w<input data-k="w" value="1 1"></label><label>b<input data-k="b" value="-3"></label>
<label>point x<input data-k="x" value="3 2"></label>
<output></output></section>

</div>

<script>
(function () {
  const num = (s) => (s || "").trim().split(/[\s,;]+/).filter(Boolean).map(Number);
  const f = (v, d = 4) => (Number.isFinite(v) ? (+v.toFixed(d)).toString() : "—");
  const lines = (s) => (s || "").split("\n").map((l) => l.trim()).filter(Boolean);
  const get = (sec) => { const o = {}; sec.querySelectorAll("[data-k]").forEach((el) => (o[el.dataset.k] = el.value)); return o; };
  const calcs = {
    "c-depth": (v) => {
      const F = +v.f, B = +v.B, d = v.d.trim() ? +v.d : +v.xl - +v.xr;
      const Z = F * B / d;
      return `d = ${v.d.trim() ? f(d) : `${v.xl} − ${v.xr} = ${f(d)}`} px<br>Z = f·B/d = ${F}·${B}/${f(d)} = <b>${f(Z)} m</b>` +
        (d <= 0 ? `<br><span class="warn">d ≤ 0: check which image is left (x_L − x_R should be positive).</span>` : "") +
        `<br><small>1 px less disparity → ${f(F * B / (d - 1))} m; 1 px more → ${f(F * B / (d + 1))} m. Z ∝ f and B, Z ∝ 1/d.</small>`;
    },
    "c-proj": (v) => {
      const [X, Y, Z] = num(v.P), u = +v.fx * X / Z + +v.cx, w = +v.fy * Y / Z + +v.cy;
      return `x = X/Z = ${f(X / Z)}, y = Y/Z = ${f(Y / Z)}<br>u = ${v.fx}·${f(X / Z)} + ${v.cx} = <b>${f(u, 3)}</b><br>v = ${v.fy}·${f(Y / Z)} + ${v.cy} = <b>${f(w, 3)}</b><br><small>Nearest pixel (${Math.round(u)}, ${Math.round(w)}). Z must be &gt; 0 (in front of the camera).</small>`;
    },
    "c-patch": (v) => {
      const L = num(v.L), mL = L.reduce((a, b) => a + b, 0) / L.length, fb = num(v.fB);
      const rows = lines(v.R).map((l) => { const [x, vals] = l.split(":"); const R = num(vals); const mR = R.reduce((a, b) => a + b, 0) / R.length;
        let sad = 0, ssd = 0, nu = 0, dl = 0, dr = 0;
        L.forEach((a, i) => { const b = R[i]; sad += Math.abs(a - b); ssd += (a - b) ** 2; nu += (a - mL) * (b - mR); dl += (a - mL) ** 2; dr += (b - mR) ** 2; });
        return { x: +x, sad, ssd, ncc: nu / Math.sqrt(dl * dr) }; });
      const best = (k, max) => rows.reduce((a, b) => (max ? b[k] > a[k] : b[k] < a[k]) ? b : a);
      const bs = best("ssd"), d = +v.xl - bs.x;
      let out = `<table><tr><th>x_R</th><th>SAD</th><th>SSD</th><th>NCC</th></tr>` + rows.map((r) => `<tr><td>${r.x}</td><td>${f(r.sad)}</td><td>${f(r.ssd)}</td><td>${f(r.ncc)}</td></tr>`).join("") + `</table>`;
      out += `Best by SSD: x_R = ${bs.x} (SAD best: ${best("sad").x}, NCC best: ${best("ncc", true).x})<br>d = ${v.xl} − ${bs.x} = <b>${d}</b> px`;
      if (fb.length === 2) out += `<br>Z = ${fb[0]}·${fb[1]}/${d} = <b>${f(fb[0] * fb[1] / d)} m</b>`;
      return out;
    },
    "c-ratio": (v) => lines(v.M).map((l, i) => { const [a, b] = num(l); const r = a / b; return `match ${i + 1}: ${a}/${b} = ${f(r)} → ${r < +v.t ? "<b>keep</b>" : "reject"}`; }).join("<br>"),
    "c-iou": (v) => {
      const B = lines(v.B).map((l) => { const q = num(l); return v.fmt === "xywh" ? [q[0], q[1], q[0] + q[2], q[1] + q[3]] : q; });
      const S = num(v.S), t = +v.t;
      const area = (b) => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
      const iou = (a, b) => { const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])); const I = w * h; return [I, area(a) + area(b) - I]; };
      let out = "<table><tr><th>pair</th><th>∩</th><th>∪</th><th>IoU</th></tr>";
      for (let i = 0; i < B.length; i++) for (let j = i + 1; j < B.length; j++) { const [I, U] = iou(B[i], B[j]); out += `<tr><td>${i + 1}–${j + 1}</td><td>${f(I)}</td><td>${f(U)}</td><td>${f(I / U)}</td></tr>`; }
      out += "</table>";
      if (S.length === B.length) {
        const order = S.map((s, i) => i).sort((a, b) => S[b] - S[a]), keep = [], gone = new Set();
        for (const i of order) { if (gone.has(i)) continue; keep.push(i); for (const j of order) if (!gone.has(j) && j !== i && !keep.includes(j)) { const [I, U] = iou(B[i], B[j]); if (I / U > t) gone.add(j); } }
        out += `NMS keeps IDs (1-based): <b>${keep.map((k) => k + 1).sort((a, b) => a - b).join(", ")}</b>`;
      }
      return out;
    },
    "c-ransac": (v) => { const p = +v.p, w = +v.w, s = +v.s, ws = w ** s, N = Math.log(1 - p) / Math.log(1 - ws);
      return `w^s = ${w}^${s} = ${f(ws, 6)}<br>N = log(1−${p}) / log(1−${f(ws, 6)}) = ${f(N, 3)} → <b>${Math.ceil(N)}</b> iterations (round up)`; },
    "c-kalman": (v) => {
      let x = +v.x, P = +v.P, out = [];
      if (v.z.trim()) { const z = +v.z, R = +v.R, K = P / (P + R); const xn = x + K * (z - x), Pn = (1 - K) * P;
        out.push(`UPDATE: K = ${P}/(${P}+${R}) = ${f(K)}; x = ${x} + ${f(K)}·(${z}−${x}) = <b>${f(xn)}</b>; P = (1−${f(K)})·${P} = <b>${f(Pn)}</b>`); x = xn; P = Pn; }
      if (v.u.trim()) { const u = +v.u, Q = +(v.Q || 0); out.push(`PREDICT: x = ${f(x)} + ${u} = <b>${f(x + u)}</b>; P = ${f(P)} + ${Q} = <b>${f(P + Q)}</b>`); }
      return out.join("<br>") + "<br><small>Same as the Gaussian update μ' = (r²μ + σ²ν)/(σ²+r²), σ'² = σ²r²/(σ²+r²).</small>";
    },
    "c-hist": (v) => {
      let p = num(v.p), out = [];
      const L = num(v.l);
      if (L.length === p.length) { const q = p.map((a, i) => a * L[i]), s = q.reduce((a, b) => a + b, 0);
        out.push(`prior × likelihood = [${q.map((a) => f(a)).join(", ")}], sum = ${f(s)}`); p = q.map((a) => a / s);
        out.push(`posterior = <b>[${p.map((a) => f(a)).join(", ")}]</b>`); }
      if (v.m.trim()) { const m = +v.m, n = p.length; p = p.map((_, i) => p[((i - m) % n + n) % n]); out.push(`after moving ${m}: <b>[${p.map((a) => f(a)).join(", ")}]</b>`); }
      return out.join("<br>") + "<br><small>Cells numbered from 1 left to right.</small>";
    },
    "c-line": (v) => {
      const P = lines(v.P).map(num), n = P.length, mx = P.reduce((a, p) => a + p[0], 0) / n, my = P.reduce((a, p) => a + p[1], 0) / n;
      let cxy = 0, vx = 0; P.forEach(([x, y]) => { cxy += (x - mx) * (y - my); vx += (x - mx) ** 2; });
      const b = cxy / vx, c = my - b * mx, mse = P.reduce((a, [x, y]) => a + (y - (b * x + c)) ** 2, 0) / n;
      return `x̄ = ${f(mx)}, ȳ = ${f(my)}<br>slope = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)² = ${f(cxy)}/${f(vx)} = <b>${f(b)}</b><br>intercept = ${f(my)} − ${f(b)}·${f(mx)} = <b>${f(c)}</b><br>MSE = <b>${f(mse)}</b>, RMSE = ${f(Math.sqrt(mse))}<br>y(${v.x}) = <b>${f(b * +v.x + c)}</b>`;
    },
    "c-hough": (v) => {
      const [x1, y1] = num(v.a), b = num(v.b), r = (x, y, t) => x * Math.cos(t) + y * Math.sin(t);
      if (b.length < 2) return [0, 30, 45, 60, 90, 120, 135, 150].map((d) => `θ = ${d}°: ρ = ${f(r(x1, y1, d * Math.PI / 180), 3)}`).join("<br>");
      let t = Math.atan2(b[0] - x1, -(b[1] - y1)); t = ((t % Math.PI) + Math.PI) % Math.PI;
      return `Both points satisfy ρ = x cos θ + y sin θ at θ = <b>${f(t * 180 / Math.PI, 2)}°</b>, ρ = <b>${f(r(x1, y1, t), 3)}</b><br><small>check: point 2 gives ρ = ${f(r(b[0], b[1], t), 3)}</small>`;
    },
    "c-pca": (v) => {
      const P = lines(v.P).map(num), n = P.length, mx = P.reduce((a, p) => a + p[0], 0) / n, my = P.reduce((a, p) => a + p[1], 0) / n;
      let a = 0, d = 0, c = 0; P.forEach(([x, y]) => { a += (x - mx) ** 2; d += (y - my) ** 2; c += (x - mx) * (y - my); }); a /= n - 1; d /= n - 1; c /= n - 1;
      const tr = a + d, det = a * d - c * c, disc = Math.sqrt(tr * tr / 4 - det), l1 = tr / 2 + disc, l2 = tr / 2 - disc;
      let e = Math.abs(c) > 1e-12 ? [l1 - d, c] : (a >= d ? [1, 0] : [0, 1]); const nrm = Math.hypot(...e); e = e.map((q) => q / nrm);
      return `mean (${f(mx)}, ${f(my)})<br>C = [[${f(a)}, ${f(c)}], [${f(c)}, ${f(d)}]] (÷ N−1)<br>λ1 = <b>${f(l1)}</b>, λ2 = <b>${f(l2)}</b><br>explained: PC1 ${f(100 * l1 / tr, 2)}%, PC2 ${f(100 * l2 / tr, 2)}%<br>PC1 direction ±(${f(e[0])}, ${f(e[1])})<br><small>÷ N instead: multiply λ by ${n - 1}/${n}; ratios unchanged.</small>`;
    },
    "c-svm": (v) => { const w = num(v.w), x = num(v.x), b = +v.b, h = w.reduce((s, wi, i) => s + wi * x[i], 0) + b, nw = Math.hypot(...w);
      return `h = w·x + b = ${f(h)} → ${Math.abs(h) < 1e-12 ? "<b>on the boundary</b>" : `class <b>${h > 0 ? "+1" : "−1"}</b>`}<br>distance = |h|/‖w‖ = ${f(Math.abs(h))}/${f(nw)} = <b>${f(Math.abs(h) / nw)}</b><br>margin 2/‖w‖ = ${f(2 / nw)}`; },
  };
  document.querySelectorAll("section.calc").forEach((sec) => {
    const fn = calcs[sec.id], out = sec.querySelector("output");
    const go = () => { try { out.innerHTML = fn(get(sec)); } catch (e) { out.textContent = "Check the inputs: " + e.message; } };
    sec.addEventListener("input", go); sec.addEventListener("change", go); go();
  });
})();
</script>
