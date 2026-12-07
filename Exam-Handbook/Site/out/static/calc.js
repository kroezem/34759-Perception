// Calculators page: every <section class="calc" id="c-…"> has [data-k] inputs and an <output>.
(function () {
  const num = (s) => (s || "").trim().split(/[\s,;]+/).filter(Boolean).map(Number);
  // 4 decimals normally; small numbers (F entries, 1e-5 …) keep 4 significant digits; float noise (< 1e-12) shows as 0
  const f = (v, d = 4) => { if (!Number.isFinite(v)) return "—"; const a = Math.abs(v); if (a !== 0 && a < 1e-12) return "0";
    if (a !== 0 && a < 10 ** -(d - 1)) return (+v.toPrecision(4)).toString(); return (+v.toFixed(d)).toString(); };
  const lines = (s) => (s || "").split("\n").map((l) => l.trim()).filter(Boolean);
  const get = (sec) => { const o = {}; sec.querySelectorAll("[data-k]").forEach((el) => (o[el.dataset.k] = el.value)); return o; };

  // ===================== shared helpers: expressions, matrices, linear algebra, display =====================
  // Any number box accepts expressions: 1/9, sqrt(2), cos(30*deg), pi/4, 2^3, 1e-3 (deg = π/180).
  const FN = { sqrt: "Math.sqrt", sin: "Math.sin", cos: "Math.cos", tan: "Math.tan", asin: "Math.asin", acos: "Math.acos", atan: "Math.atan", atan2: "Math.atan2",
    exp: "Math.exp", log: "Math.log", ln: "Math.log", log10: "Math.log10", abs: "Math.abs", pi: "Math.PI", deg: "(Math.PI/180)", inf: "Infinity" };
  const ev = (t, vars = {}) => {
    t = String(t).trim();
    if (/^nan$/i.test(t) || t === "-") return NaN;
    if (!/^[-+*/^().,\w\s]+$/.test(t)) throw new Error(`cannot read "${t}"`);
    if (/^\(/.test(t) && /,/.test(t) && !/^\([^,]*\)$/.test(t)) throw new Error(`"${t}" looks like a tuple: write the numbers separated by spaces`);
    const e = t.replace(/\^/g, "**").replace(/(\d*\.?\d+(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)/g, (m, n, w) => {
      if (n) return n;
      if (w in vars) return "(" + vars[w] + ")";
      const k = w.toLowerCase(); if (k in FN) return FN[k];
      throw new Error(`unknown name "${w}" in "${t}"`);
    });
    let r; try { r = Number(Function('"use strict";return (' + e + ")")()); } catch (err) { throw new Error(`cannot read "${t}"`); }
    return r;
  };
  const evOr = (s, d) => ((s || "").trim() ? ev(s) : d);
  const splitTop = (s) => { const out = []; let cur = "", dep = 0;
    for (const ch of s) { if (ch === "(") dep++; if (ch === ")") dep--; if (dep === 0 && /[\s,]/.test(ch)) { if (cur) out.push(cur); cur = ""; } else cur += ch; }
    if (cur) out.push(cur); return out; };
  const rowToks = (row) => { const out = [];
    for (const t of splitTop(row)) { const p = out[out.length - 1];
      if (p !== undefined && p !== "-" && (/^[*/^]/.test(t) || /[*/^+\-]$/.test(p))) out[out.length - 1] = p + t; else out.push(t); }
    return out; };
  const Ide = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j)));
  const zeros = (r, c) => Array.from({ length: r }, () => Array(c).fill(0));
  // Matrix / point-list parser: "1 2; 3 4", one row per line, [[1,2],[3,4]], np.array(...), [(1,2),(3,4)], diag(1,2), eye(3), I, 0.5*I
  const parseM = (s, o = {}) => {
    const nm = o.name || "matrix", vars = o.vars || {};
    let t = String(s || "").trim().replace(/\bnp\./g, "").replace(/,\s*dtype\s*=\s*[\w.]+/g, "");
    if (!t) { if (o.def !== undefined) return o.def; throw new Error(`${nm} is empty`); }
    let m;
    if ((m = t.match(/^(?:array|matrix|asarray|float32|float64)\s*\(([\s\S]*)\)$/))) t = m[1].trim();
    if ((m = t.match(/^eye\s*\(\s*(\d+)\s*\)$/i))) return Ide(+m[1]);
    if ((m = t.match(/^zeros\s*\(\s*\(?\s*(\d+)\s*(?:,\s*(\d+))?\s*\)?\s*\)$/i))) return zeros(+m[1], m[2] ? +m[2] : +m[1]);
    if ((m = t.match(/^diag\s*\(([\s\S]*)\)$/i))) { const d = rowToks(m[1].replace(/[\[\]]/g, " ")).map((x) => ev(x, vars)); return d.map((a, i) => d.map((_, j) => (i === j ? a : 0))); }
    if ((m = t.match(/^(?:(.+?)\s*\*\s*)?I$/))) { if (!o.n) throw new Error(`${nm}: "I" needs a known size here; type the numbers`); const k = m[1] ? ev(m[1], vars) : 1; return Ide(o.n).map((r) => r.map((a) => a * k)); }
    if (/^\[?\s*\(\s*[-+\d.]/.test(t)) t = t.replace(/\)\s*,?\s*\(/g, ";").replace(/[()]/g, " ");
    t = t.replace(/\]\s*,?\s*\[/g, ";").replace(/[\[\]]/g, " ");
    const rows = t.split(/\n|;/).map((r) => r.trim()).filter(Boolean).map((r) => rowToks(r).map((x) => ev(x, vars)));
    if (!rows.length) { if (o.def !== undefined) return o.def; throw new Error(`${nm} is empty`); }
    if (rows.some((r) => r.length !== rows[0].length)) throw new Error(`${nm}: rows have different lengths (${rows.map((r) => r.length).join(", ")})`);
    return rows;
  };
  const parseV = (s, o = {}) => parseM(s, o).flat();
  const shape = (A, r, c, nm) => { if (A.length !== r || A[0].length !== c) throw new Error(`${nm} must be ${r}×${c}; got ${A.length}×${A[0].length}`); return A; };
  const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const mm = (A, B) => { if (A[0].length !== B.length) throw new Error(`size mismatch: ${A.length}×${A[0].length} · ${B.length}×${B[0].length}`);
    return A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0))); };
  const mv = (A, x) => A.map((r) => r.reduce((s, a, k) => s + a * x[k], 0));
  const madd = (A, B, s = 1) => A.map((r, i) => r.map((a, j) => a + s * B[i][j]));
  const msc = (A, k) => A.map((r) => r.map((a) => a * k));
  const colv = (v) => v.map((a) => [a]);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const norm = (a) => Math.sqrt(dot(a, a));
  const vsub = (a, b) => a.map((x, i) => x - b[i]);
  const vadd = (a, b) => a.map((x, i) => x + b[i]);
  const dist = (a, b) => norm(vsub(a, b));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const skew = (t) => [[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]];
  const mean = (P) => P[0].map((_, j) => P.reduce((s, p) => s + p[j], 0) / P.length);
  const sum = (a) => a.reduce((s, x) => s + x, 0);
  const minv = (A, nm = "matrix") => { const n = A.length; if (A[0].length !== n) throw new Error(`${nm} is not square`);
    const M = A.map((r, i) => [...r, ...Ide(n)[i]]);
    for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-13) throw new Error(`${nm} is singular (not invertible)`); [M[c], M[p]] = [M[p], M[c]];
      const d = M[c][c]; M[c] = M[c].map((a) => a / d);
      for (let r = 0; r < n; r++) if (r !== c) { const k = M[r][c]; M[r] = M[r].map((a, j) => a - k * M[c][j]); } }
    return M.map((r) => r.slice(n)); };
  const mdet = (A) => { const n = A.length, M = A.map((r) => r.slice()); let d = 1;
    for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (M[p][c] === 0) return 0; if (p !== c) { [M[c], M[p]] = [M[p], M[c]]; d = -d; } d *= M[c][c];
      for (let r = c + 1; r < n; r++) { const k = M[r][c] / M[c][c]; for (let j = c; j < n; j++) M[r][j] -= k * M[c][j]; } }
    return d; };
  const signFix = (v) => { let k = 0; v.forEach((a, i) => { if (Math.abs(a) > Math.abs(v[k]) + 1e-12) k = i; }); return v[k] < 0 ? v.map((a) => -a) : v; };
  // symmetric eigen-decomposition (Jacobi). Returns eigenvalues DESCENDING and unit eigenvectors (sign: largest component positive)
  const eigSym = (S0) => { const n = S0.length, A = S0.map((r) => r.slice()), V = Ide(n);
    for (let sweep = 0; sweep < 100; sweep++) { let off = 0, tot = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { tot += A[i][j] ** 2; if (i !== j) off += A[i][j] ** 2; }
      if (off <= 1e-30 * (tot || 1)) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
        for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
        for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; } } }
    const idx = A.map((_, i) => i).sort((a, b) => A[b][b] - A[a][a]);
    return { val: idx.map((i) => A[i][i]), vecs: idx.map((i) => signFix(V.map((r) => r[i]))) }; };
  // SVD by one-sided Jacobi (accurate). A = U·diag(S)·Vᵀ, U m×m, V n×n (full, so null-space vectors are the last columns of V)
  const gramComplete = (cols, m) => { const out = cols.map((c) => c.slice());
    for (let e = 0; out.length < m && e < m; e++) { let u = Array(m).fill(0); u[e] = 1;
      for (let rep = 0; rep < 2; rep++) for (const q of out) { const d = dot(u, q); u = u.map((a, k) => a - d * q[k]); }
      const nu = norm(u); if (nu > 1e-6) out.push(u.map((a) => a / nu)); }
    return out; };
  const svd = (A0) => { let A = A0.map((r) => r.slice()), m = A.length, n = A[0].length, T = false;
    if (m < n) { A = tr(A); [m, n] = [n, m]; T = true; }
    const V = Ide(n);
    for (let sweep = 0; sweep < 80; sweep++) { let rot = 0;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) { let a = 0, b = 0, c = 0;
        for (let i = 0; i < m; i++) { a += A[i][p] ** 2; b += A[i][q] ** 2; c += A[i][p] * A[i][q]; }
        if (c === 0 || Math.abs(c) <= 1e-15 * Math.sqrt(a * b)) continue; rot++;
        const z = (b - a) / (2 * c), t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z)), cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
        for (let i = 0; i < m; i++) { const x = A[i][p], y = A[i][q]; A[i][p] = cs * x - sn * y; A[i][q] = sn * x + cs * y; }
        for (let i = 0; i < n; i++) { const x = V[i][p], y = V[i][q]; V[i][p] = cs * x - sn * y; V[i][q] = sn * x + cs * y; } }
      if (!rot) break; }
    const S0 = Array.from({ length: n }, (_, j) => Math.sqrt(A.reduce((s, r) => s + r[j] ** 2, 0)));
    const idx = S0.map((_, i) => i).sort((a, b) => S0[b] - S0[a]), S = idx.map((i) => S0[i]);
    const tol = Math.max(m, n) * (S[0] || 0) * 1e-12;
    const Vc = idx.map((i) => V.map((r) => r[i])), Uc = [];
    idx.forEach((i, k) => { if (S[k] > tol) Uc.push(A.map((r) => r[i] / S[k])); });
    const rank = Uc.length, Ufull = gramComplete(Uc, m);
    const U = tr(Ufull), Vm = tr(Vc);
    return T ? { U: Vm, S, V: U, rank } : { U, S, V: Vm, rank }; };
  const nullVec = (A) => { const { V } = svd(A); return V.map((r) => r[r.length - 1]); };
  // least squares min ||Ax − b|| (minimum-norm if rank deficient), via SVD
  const lstsq = (A, b) => { const { U, S, V } = svd(A), n = A[0].length, tol = Math.max(A.length, n) * (S[0] || 0) * 1e-12;
    const x = Array(n).fill(0);
    S.forEach((s, i) => { if (s > tol) { const c = dot(U.map((r) => r[i]), b) / s; for (let k = 0; k < n; k++) x[k] += c * V[k][i]; } });
    return x; };
  const roundEven = (x) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));
  // border index for filters (OpenCV names)
  const bix = (i, n, mode) => { if (i >= 0 && i < n) return i;
    if (mode === "reflect101") { if (n === 1) return 0; const p = 2 * (n - 1); i = ((i % p) + p) % p; return i < n ? i : p - i; }
    if (mode === "replicate") return Math.min(n - 1, Math.max(0, i));
    if (mode === "reflect") { const p = 2 * n; i = ((i % p) + p) % p; return i < n ? i : p - 1 - i; }
    return -1; };
  // correlate image with kernel at (y, x); border mode as above; "zero" pads 0
  const corrAt = (I, K, y, x, mode) => { const kh = K.length, kw = K[0].length, ry = (kh - 1) / 2, rx = (kw - 1) / 2; let s = 0;
    for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) { const yy = bix(y + a - ry, I.length, mode), xx = bix(x + b - rx, I[0].length, mode); s += K[a][b] * (yy < 0 || xx < 0 ? 0 : I[yy][xx]); }
    return s; };
  const DK = { sobel: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], central: [[-1, 0, 1]], central2: [[-0.5, 0, 0.5]], prewitt: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], forward: [[0, -1, 1]] };
  // image gradients. border "valid" = only pixels whose full 3×3 neighbourhood is inside (output shrinks by 1 on each side)
  const grads = (I, kind, border) => { const Kx = DK[kind], Ky = tr(Kx), H = I.length, W = I[0].length, v = border === "valid";
    const ys = v ? [1, H - 1] : [0, H], xs = v ? [1, W - 1] : [0, W];
    if (ys[1] <= ys[0] || xs[1] <= xs[0]) throw new Error("patch too small: need at least 3×3");
    const gx = [], gy = [];
    for (let y = ys[0]; y < ys[1]; y++) { const rx = [], ry = []; for (let x = xs[0]; x < xs[1]; x++) { rx.push(corrAt(I, Kx, y, x, border)); ry.push(corrAt(I, Ky, y, x, border)); } gx.push(rx); gy.push(ry); }
    return { gx, gy, off: v ? 1 : 0 }; };
  // display
  const fx = (a, d = 4) => (typeof a === "number" ? f(a, d) : a);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const box = (name, A, hl) => `<div class="kf-m${hl ? " hl" : ""}"><div class="kf-n">${name}</div><table>${A.map((r) => `<tr>${(Array.isArray(r) ? r : [r]).map((a) => `<td>${fx(a)}</td>`).join("")}</tr>`).join("")}</table></div>`;
  const vbox = (name, v, hl) => box(name, v.map((a) => [a]), hl);
  const rowb = (...xs) => `<div class="kf-row">${xs.join("")}</div>`;
  const hd = (t) => `<div class="kf-h">${t}</div>`;
  const vs = (v, d = 4) => `(${v.map((a) => f(a, d)).join(", ")})`;
  const tbl = (head, rows, mark) => `<div class="c-scroll"><table class="kf-sum"><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>${rows.map((r, i) => `<tr${mark && mark(i, r) ? ' class="mk"' : ""}>${r.map((c) => `<td>${fx(c)}</td>`).join("")}</tr>`).join("")}</table></div>`;
  const grid = (name, A, o = {}) => { const rb = o.rb ?? o.base ?? 0, cb = o.cb ?? o.base ?? 0, mk = o.mark;
    const isMk = (i, j) => (mk ? (typeof mk === "function" ? mk(i, j) : mk[0] === i && mk[1] === j) : false);
    return `<div class="kf-m${o.hl ? " hl" : ""}"><div class="kf-n">${name}</div><table class="g"><tr><th></th>${A[0].map((_, j) => `<th>${j + cb}</th>`).join("")}</tr>` +
      `${A.map((r, i) => `<tr><th>${i + rb}</th>${r.map((a, j) => `<td${isMk(i, j) ? ' class="mk"' : ""}>${o.fmt ? o.fmt(a) : fx(a)}</td>`).join("")}</tr>`).join("")}</table></div>`; };
  const step = (open, title, body) => `<details class="kf-step"${open ? " open" : ""}><summary>${title}</summary>${body}</details>`;
  const ans = (s) => `<div class="c-ans">${s}</div>`;
  const note = (s) => `<div class="c-note">${s}</div>`;
  const R2D = 180 / Math.PI;
  // rotations
  const Rx = (a) => [[1, 0, 0], [0, Math.cos(a), -Math.sin(a)], [0, Math.sin(a), Math.cos(a)]];
  const Ry = (a) => [[Math.cos(a), 0, Math.sin(a)], [0, 1, 0], [-Math.sin(a), 0, Math.cos(a)]];
  const Rz = (a) => [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
  const eulerR = (ax, ay, az, order) => (order === "xyz" ? mm(mm(Rx(ax), Ry(ay)), Rz(az)) : mm(mm(Rz(az), Ry(ay)), Rx(ax)));
  const rodr = (r) => { const th = norm(r); if (th < 1e-15) return Ide(3); const K = skew(r.map((a) => a / th));
    return madd(madd(Ide(3), msc(K, Math.sin(th))), msc(mm(K, K), 1 - Math.cos(th))); };
  const quatR = (q) => { const n = norm(q), [w, x, y, z] = q.map((a) => a / n);
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]; };
  const axisAngle = (R) => { const c = Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)), th = Math.acos(c);
    if (th < 1e-9) return { th: 0, axis: [0, 0, 1] };
    if (Math.PI - th < 1e-6) { const d = [0, 1, 2].map((i) => R[i][i]), i = d.indexOf(Math.max(...d)); const col = [0, 1, 2].map((k) => (R[k][i] + (k === i ? 1 : 0)) / 2); return { th, axis: col.map((a) => a / norm(col)) }; }
    const a = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]].map((x) => x / (2 * Math.sin(th))); return { th, axis: a }; };
  const eulerOf = (R, order) => { if (order === "xyz") { const sb = Math.max(-1, Math.min(1, R[0][2])), b = Math.asin(sb);
      if (Math.abs(sb) > 1 - 1e-9) return [Math.atan2(R[2][1], R[1][1]), b, 0];
      return [Math.atan2(-R[1][2], R[2][2]), b, Math.atan2(-R[0][1], R[0][0])]; }
    const sb = Math.max(-1, Math.min(1, -R[2][0])), b = Math.asin(sb);
    if (Math.abs(sb) > 1 - 1e-9) return [0, b, Math.atan2(-R[0][1], R[1][1])];
    return [Math.atan2(R[2][1], R[2][2]), b, Math.atan2(R[1][0], R[0][0])]; };
  // complex polynomial roots (Durand–Kerner) for general eigenvalues
  const cpx = { mul: (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]], sub: (a, b) => [a[0] - b[0], a[1] - b[1]],
    div: (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; } };
  const charPoly = (A) => { const n = A.length; let M = zeros(n, n); const c = Array(n + 1).fill(0); c[n] = 1;
    for (let k = 1; k <= n; k++) { M = madd(mm(A, M), msc(Ide(n), c[n - k + 1])); const AM = mm(A, M); c[n - k] = -AM.reduce((s, r, i) => s + r[i], 0) / k; }
    return c; };
  const polyRoots = (c) => { const n = c.length - 1, a = c.map((x) => x / c[n]), R = 1 + Math.max(...a.slice(0, n).map(Math.abs));
    let z = Array.from({ length: n }, (_, i) => [R * Math.cos(2 * Math.PI * i / n + 0.4), R * Math.sin(2 * Math.PI * i / n + 0.4)]);
    const p = (x) => { let r = [1, 0]; for (let k = n - 1; k >= 0; k--) r = [cpx.mul(r, x)[0] + a[k], cpx.mul(r, x)[1]]; return r; };
    for (let it = 0; it < 2000; it++) { let mx = 0;
      z = z.map((zi, i) => { let den = [1, 0]; z.forEach((zj, j) => { if (j !== i) den = cpx.mul(den, cpx.sub(zi, zj)); }); const dz = cpx.div(p(zi), den); mx = Math.max(mx, Math.hypot(...dz)); return cpx.sub(zi, dz); });
      if (mx < 1e-14 * R) break; }
    return z.map(([re, im]) => [re, Math.abs(im) < 1e-9 * R ? 0 : im]).sort((x, y) => y[0] - x[0] || y[1] - x[1]); };
  // binary grid: "0110", ". # #", "0 1 1 0", 255 → 1
  const binGrid = (s, nm = "grid") => { const L = (s || "").split("\n").map((l) => l.trim()).filter(Boolean);
    if (!L.length) throw new Error(`${nm} is empty`);
    if (L.some((l) => /[\[(]/.test(l))) return parseM(s, { name: nm }).map((r) => r.map((a) => +(a > 0)));
    const rows = L.map((l) => (/^[01.#xXo]+$/.test(l) && l.length > 1 ? l.split("") : rowToks(l)).map((t) => (/^[#xXo]$/.test(t) ? 1 : t === "." ? 0 : +(ev(t) > 0))));
    if (rows.some((r) => r.length !== rows[0].length)) throw new Error(`${nm}: rows have different lengths`);
    return rows; };
  const bfmt = (a) => (a ? "■" : "·");
  const components = (B, conn) => { const H = B.length, W = B[0].length, lab = zeros(H, W), comps = [];
    const nb = conn === 8 ? [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]] : [[-1, 0], [0, -1], [0, 1], [1, 0]];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (B[y][x] && !lab[y][x]) {
      const id = comps.length + 1, st = [[y, x]]; lab[y][x] = id; const c = { id, area: 0, sx: 0, sy: 0, x0: x, x1: x, y0: y, y1: y };
      while (st.length) { const [cy, cx] = st.pop(); c.area++; c.sx += cx; c.sy += cy; c.x0 = Math.min(c.x0, cx); c.x1 = Math.max(c.x1, cx); c.y0 = Math.min(c.y0, cy); c.y1 = Math.max(c.y1, cy);
        for (const [dy, dx] of nb) { const ny = cy + dy, nx = cx + dx; if (ny >= 0 && ny < H && nx >= 0 && nx < W && B[ny][nx] && !lab[ny][nx]) { lab[ny][nx] = id; st.push([ny, nx]); } } }
      comps.push(c); }
    return { lab, comps }; };
  const parsePtsLab = (s, nm) => lines(s).map((l, i) => { const tk = rowToks(l.replace(/[\[\]()]/g, " ")); if (tk.length < 2) throw new Error(`${nm} line ${i + 1}: need features and a label`);
    return { x: tk.slice(0, -1).map((t) => ev(t)), y: tk[tk.length - 1] }; });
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
    "c-kf": (v) => {
      const dt = +(v.dt || 1);
      const evalTok = (t) => {
        if (/^nan$/i.test(t) || t === "-") return NaN;
        const e = t.replace(/\bdt\b/g, "(" + dt + ")").replace(/\^/g, "**");
        if (!/^[-+*/().\d\seE]+$/.test(e)) throw new Error(`cannot read "${t}"`);
        return Number(Function('"use strict";return (' + e + ")")());
      };
      const rowsOf = (s) => {
        s = (s || "").trim().replace(/^np\./, "");
        if (/^(array|matrix)\(/.test(s)) s = s.replace(/^(array|matrix)\(/, "").replace(/\)\s*$/, "").trim();
        if (!s) return [];
        const ey = s.match(/^eye\s*\(\s*(\d+)\s*\)$/i); if (ey) return I(+ey[1]);
        const dg = s.match(/^diag\s*\((.*)\)$/i); if (dg) { const d = dg[1].replace(/[\[\]]/g, " ").split(/[\s,]+/).filter(Boolean).map(evalTok); return d.map((a, i) => d.map((_, j) => (i === j ? a : 0))); }
        s = s.replace(/\]\s*,\s*\[/g, ";").replace(/[\[\]]/g, " ");
        return s.split(/\n|;/).map((r) => r.trim()).filter(Boolean).map((r) => r.split(/[\s,]+/).filter(Boolean).map(evalTok));
      };
      const I = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j)));
      const Z = (r, c) => Array.from({ length: r }, () => Array(c).fill(0));
      const mat = (s, n, name, def) => {
        const t = (s || "").trim();
        if (!t) { if (def) return def; throw new Error(name + " is empty"); }
        const m1 = t.match(/^(-?[\d.eE]+)?\s*\*?\s*I$/); if (m1) { const k = m1[1] ? +m1[1] : 1; return I(n).map((r) => r.map((a) => a * k)); }
        return rowsOf(t);
      };
      const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
      const mul = (A, B) => { if (A[0].length !== B.length) throw new Error(`size mismatch ${A.length}×${A[0].length} · ${B.length}×${B[0].length}`);
        return A.map((r) => B[0].map((_, j) => r.reduce((s, a, k) => s + a * B[k][j], 0))); };
      const add = (A, B, sg = 1) => A.map((r, i) => r.map((a, j) => a + sg * B[i][j]));
      const inv = (A) => { const n = A.length, M = A.map((r, i) => [...r, ...I(n)[i]]);
        for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
          if (Math.abs(M[p][c]) < 1e-14) throw new Error("S is singular (not invertible)"); [M[c], M[p]] = [M[p], M[c]];
          const d = M[c][c]; M[c] = M[c].map((a) => a / d);
          for (let r = 0; r < n; r++) if (r !== c) { const k = M[r][c]; M[r] = M[r].map((a, j) => a - k * M[c][j]); } }
        return M.map((r) => r.slice(n)); };
      const col = (a) => a.map((q) => [q]);
      const show = (name, A, hl) => `<div class="kf-m${hl ? " hl" : ""}"><div class="kf-n">${name}</div><table>${A.map((r) => `<tr>${r.map((a) => `<td>${f(a)}</td>`).join("")}</tr>`).join("")}</table></div>`;

      let x = col(rowsOf(v.x).flat()), n = x.length;
      let P = mat(v.P, n, "P"), F = mat(v.F, n, "F"), Q = mat(v.Q, n, "Q", Z(n, n)), H = mat(v.H, n, "H");
      const m = H.length, R = mat(v.R, m, "R");
      const u = (v.u || "").trim() ? col(rowsOf(v.u).flat()) : col(Array(n).fill(0));
      const chk = (A, r, c, name) => { if (A.length !== r || A.some((row) => row.length !== c)) throw new Error(`${name} must be ${r}×${c} (state has n = ${n}, measurement m = ${m}); got ${A.length}×${A[0] ? A[0].length : 0}`); };
      chk(P, n, n, "P"); chk(F, n, n, "F"); chk(Q, n, n, "Q"); chk(H, m, n, "H"); chk(R, m, m, "R"); chk(u, n, 1, "u");
      const zs = (v.z || "").split("\n").map((l) => l.trim()).filter(Boolean).map((l) => rowsOf(l).flat());
      zs.forEach((z, i) => { if (z.length !== m && !(z.length === 1 && Number.isNaN(z[0]))) throw new Error(`measurement line ${i + 1} has ${z.length} numbers; H says m = ${m}`); });
      const extra = Math.max(0, Math.floor(+(v.extra || 0)));
      const steps = [...zs.map((z) => ({ z })), ...Array(extra).fill({ z: null })];
      const Inn = I(n), summary = [];
      let out = `<div class="kf-dims">n = ${n} (state), m = ${m} (measurement), Δt = ${dt}</div>`;
      steps.forEach((st, k) => {
        let html = "";
        const doPredict = !(k === 0 && v.order === "update_first" && st.z);
        let xm = x, Pm = P;
        if (doPredict) {
          const Fx = mul(F, x), FP = mul(F, P), FPFt = mul(FP, T(F));
          xm = add(Fx, u); Pm = add(FPFt, Q);
          html += `<div class="kf-h">PREDICT</div><div class="kf-row">${show("F·x", Fx)}${show("x⁻ = F·x + u", xm, 1)}${show("F·P", FP)}${show("F·P·Fᵀ", FPFt)}${show("P⁻ = FPFᵀ + Q", Pm, 1)}</div>`;
        } else html += `<div class="kf-h">no predict before the first update (order setting)</div>`;
        const z = st.z, missing = !z || z.some((a) => Number.isNaN(a));
        if (missing) {
          html += `<div class="kf-h">${z ? "MEASUREMENT MISSING → skip update: x = x⁻, P = P⁻" : "PREDICT-ONLY STEP"}</div>`;
          x = xm; P = Pm;
        } else {
          const Hx = mul(H, xm), y = add(col(z), Hx, -1), HP = mul(H, Pm), S = add(mul(HP, T(H)), R), Si = inv(S);
          const PHt = mul(Pm, T(H)), K = mul(PHt, Si), Ky = mul(K, y), KH = mul(K, H), IKH = add(Inn, KH, -1);
          x = add(xm, Ky); P = mul(IKH, Pm);
          html += `<div class="kf-h">UPDATE with z = [${z.map((a) => f(a)).join(", ")}]</div><div class="kf-row">${show("H·x⁻", Hx)}${show("y = z − H·x⁻", y, 1)}${show("H·P⁻·Hᵀ", mul(HP, T(H)))}${show("S = HP⁻Hᵀ + R", S, 1)}${show("S⁻¹", Si)}${show("P⁻·Hᵀ", PHt)}${show("K = P⁻HᵀS⁻¹", K, 1)}</div>`
            + `<div class="kf-row">${show("K·y", Ky)}${show("x = x⁻ + K·y", x, 1)}${show("K·H", KH)}${show("I − K·H", IKH)}${show("P = (I − KH)·P⁻", P, 1)}</div>`;
        }
        summary.push([k + 1, missing ? (z ? "missing" : "—") : z.map((a) => f(a)).join(", "), x.map((r) => f(r[0])).join(", "), P.map((r, i) => f(Math.sqrt(Math.max(0, r[i])))).join(", ")]);
        out += `<details class="kf-step"${k < 3 || k === steps.length - 1 ? " open" : ""}><summary>Step ${k + 1}: x = [${x.map((r) => f(r[0])).join(", ")}]</summary>${html}</details>`;
      });
      if (!steps.length) out += `<div class="warn">Enter at least one measurement line (or a number of extra predict steps).</div>`;
      out += `<table class="kf-sum"><tr><th>step</th><th>z</th><th>x after the step</th><th>std = √diag(P)</th></tr>${summary.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
      out += `<div>Final x = <b>[${x.map((r) => f(r[0])).join(", ")}]</b>, final P = <b>[[${P.map((r) => r.map((a) => f(a)).join(", ")).join("], [")}]]</b></div>`;
      return out;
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

    // ============================ WEEK 1 ============================
    "c-conv": (v) => {
      const img = parseM(v.img, { name: "image" }), sc = evOr(v.scale, 1), K = msc(parseM(v.K, { name: "kernel" }), sc), kh = K.length, kw = K[0].length;
      if (kh % 2 === 0 || kw % 2 === 0) throw new Error("kernel must have odd height and width (3×3, 5×5, 1×3 …)");
      const op = v.op, lin = op === "corr" || op === "conv", Ku = op === "conv" ? K.slice().reverse().map((r) => r.slice().reverse()) : K;
      const H = img.length, W = img[0].length, ry = (kh - 1) / 2, rx = (kw - 1) / 2, bd = v.border, valid = bd === "valid";
      const y0 = valid ? ry : 0, y1 = valid ? H - ry : H, x0 = valid ? rx : 0, x1 = valid ? W - rx : W;
      if (y1 <= y0 || x1 <= x0) throw new Error("image is smaller than the kernel: no valid output");
      const win = (y, x) => { const w = [];
        for (let a = 0; a < kh; a++) for (let b = 0; b < kw; b++) { const yy = bix(y + a - ry, H, bd), xx = bix(x + b - rx, W, bd);
          w.push({ a, b, k: Ku[a][b], val: yy < 0 || xx < 0 ? (bd === "ignore" ? null : 0) : img[yy][xx] }); }
        return w; };
      const one = (w) => { if (lin) return w.reduce((s, q) => s + q.k * (q.val ?? 0), 0);
        const vals = (op === "median" ? w : w.filter((q) => q.k !== 0)).map((q) => q.val).filter((a) => a !== null);
        if (!vals.length) return NaN;
        if (op === "median") { vals.sort((a, b) => a - b); const m = vals.length; return m % 2 ? vals[(m - 1) / 2] : (vals[m / 2 - 1] + vals[m / 2]) / 2; }
        return op === "min" ? Math.min(...vals) : Math.max(...vals); };
      const u8 = v.u8 === "u8", sat = (x) => (u8 ? Math.min(255, Math.max(0, roundEven(x))) : x);
      const out = []; for (let y = y0; y < y1; y++) { const r = []; for (let x = x0; x < x1; x++) r.push(sat(one(win(y, x)))); out.push(r); }
      const pp = (v.pix || "").trim() ? parseV(v.pix) : [Math.floor(H / 2), Math.floor(W / 2)], py = pp[0], px = pp[1];
      let det = "";
      if (py >= y0 && py < y1 && px >= x0 && px < x1) {
        const w = win(py, px), wv = zeros(kh, kw), pr = zeros(kh, kw); w.forEach((q) => { wv[q.a][q.b] = q.val ?? "–"; pr[q.a][q.b] = q.val === null ? "–" : q.k * q.val; });
        const raw = one(w);
        if (lin) det = rowb(box(`window around (row ${py}, col ${px})`, wv), box(op === "conv" ? "kernel FLIPPED 180° (convolution)" : "kernel (as typed × scale)", Ku), box("window × kernel", pr, 1)) +
          `Σ = ${w.filter((q) => q.k !== 0 && q.val !== null).map((q) => `${fx(q.k)}·${fx(q.val)}`).join(" + ") || "0"} = <b>${f(raw)}</b>${u8 ? ` → uint8 <b>${sat(raw)}</b>` : ""}`;
        else { const vals = (op === "median" ? w : w.filter((q) => q.k !== 0)).map((q) => q.val).filter((a) => a !== null);
          det = rowb(box(`window around (row ${py}, col ${px})`, wv)) + `${op === "median" ? "sorted" : "values under the structuring element"}: [${(op === "median" ? vals.slice().sort((a, b) => a - b) : vals).map((a) => fx(a)).join(", ")}] → ${op} = <b>${f(raw)}</b>`; }
      } else det = `<span class="warn">pixel (${py}, ${px}) has no output (outside the valid region)</span>`;
      return rowb(grid("input image (row, col from 0)", img, { mark: [py, px] }), grid(`output (${out.length}×${out[0].length})`, out, { hl: 1, rb: y0, cb: x0, mark: [py - y0, px - x0] })) +
        hd("ONE PIXEL IN DETAIL") + det +
        note(`sum of output = ${f(sum(out.flat()))}, mean = ${f(sum(out.flat()) / (out.length * out[0].length))}. OpenCV defaults: filter2D / blur / GaussianBlur / Sobel use <b>reflect101</b> and <b>correlate</b> (no flip); medianBlur uses replicate; erode/dilate ignore outside pixels. scipy.ndimage.convolve flips, correlate does not; its default border is 'reflect' (= OpenCV reflect).`);
    },
    "c-gauss": (v) => {
      const n = Math.round(ev(v.k)); if (!(n >= 1) || n % 2 === 0) throw new Error("ksize must be odd and ≥ 1");
      const s0 = evOr(v.s, 0), TAB = { 1: [1], 3: [0.25, 0.5, 0.25], 5: [0.0625, 0.25, 0.375, 0.25, 0.0625], 7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125] };
      let g, txt;
      if (!(s0 > 0) && TAB[n]) { g = TAB[n]; txt = `σ ≤ 0 and ksize ≤ 7 → OpenCV uses its fixed table (binomial weights; σ_eff = 0.3·((ksize−1)/2 − 1) + 0.8 = ${f(0.3 * ((n - 1) / 2 - 1) + 0.8)})`; }
      else { const s = s0 > 0 ? s0 : 0.3 * ((n - 1) / 2 - 1) + 0.8, r = (n - 1) / 2, raw = Array.from({ length: n }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * s * s))), S = sum(raw);
        g = raw.map((a) => a / S); txt = `${s0 > 0 ? "" : "σ ≤ 0 → σ = 0.3·((ksize−1)/2 − 1) + 0.8. "}σ = ${f(s)}; raw exp(−x²/2σ²) = [${raw.map((a) => f(a)).join(", ")}], sum ${f(S)}, then divided by the sum`; }
      const K2 = g.map((a) => g.map((b) => a * b));
      return txt + rowb(vbox("1D kernel g (getGaussianKernel)", g, 1), box("2D kernel = g·gᵀ (GaussianBlur)", K2)) + note(`Each kernel sums to 1. 2D = outer product (separable). ${n === 3 ? "3×3 = [1 2 1; 2 4 2; 1 2 1]/16." : ""}`);
    },
    "c-morph": (v) => {
      const B = binGrid(v.img, "image"), H = B.length, W = B[0].length;
      const SE = { sq3: [[1, 1, 1], [1, 1, 1], [1, 1, 1]], cross3: [[0, 1, 0], [1, 1, 1], [0, 1, 0]], sq5: Array.from({ length: 5 }, () => [1, 1, 1, 1, 1]), h3: [[1, 1, 1]], v3: [[1], [1], [1]] };
      const se = v.se === "custom" ? binGrid(v.custom, "structuring element") : SE[v.se], sh = se.length, sw = se[0].length;
      if (sh % 2 === 0 || sw % 2 === 0) throw new Error("structuring element must have odd size (anchor = centre)");
      const ry = (sh - 1) / 2, rx = (sw - 1) / 2, zeroOut = v.border === "zero", it = Math.max(1, Math.round(evOr(v.it, 1)));
      const er = (A) => A.map((r, y) => r.map((_, x) => { for (let a = 0; a < sh; a++) for (let b = 0; b < sw; b++) if (se[a][b]) { const yy = y + a - ry, xx = x + b - rx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) { if (zeroOut) return 0; continue; } if (!A[yy][xx]) return 0; } return 1; }));
      const di = (A) => A.map((r, y) => r.map((_, x) => { for (let a = 0; a < sh; a++) for (let b = 0; b < sw; b++) if (se[a][b]) { const yy = y + a - ry, xx = x + b - rx;
        if (yy >= 0 && yy < H && xx >= 0 && xx < W && A[yy][xx]) return 1; } return 0; }));
      const rep = (fn, A) => { for (let i = 0; i < it; i++) A = fn(A); return A; };
      const ops = { none: (A) => A, erode: (A) => rep(er, A), dilate: (A) => rep(di, A), open: (A) => rep(di, rep(er, A)), close: (A) => rep(er, rep(di, A)),
        gradient: (A) => { const d = rep(di, A), e = rep(er, A); return d.map((r, y) => r.map((a, x) => a - e[y][x])); },
        tophat: (A) => { const o = rep(di, rep(er, A)); return A.map((r, y) => r.map((a, x) => a - o[y][x])); }, blackhat: (A) => { const c = rep(er, rep(di, A)); return A.map((r, y) => r.map((a, x) => c[y][x] - a)); } };
      const R = ops[v.op](B), conn = +v.conn, cc = components(R, conn), c4 = components(R, 4).comps.length, c8 = components(R, 8).comps.length;
      const fg = (A) => sum(A.flat());
      return rowb(grid(`input (${fg(B)} white)`, B, { fmt: bfmt }), box("structuring element", se.map((r) => r.map(bfmt))), grid(`after ${v.op}${it > 1 ? ` ×${it}` : ""} (${fg(R)} white)`, R, { fmt: bfmt, hl: 1 }),
          grid(`labels, ${conn}-connectivity`, cc.lab, { fmt: (a) => (a ? a : "·") })) +
        ans(`components: <b>${c4}</b> with 4-connectivity, <b>${c8}</b> with 8-connectivity (background not counted; cv2.connectedComponents returns this + 1)`) +
        tbl(["label", "area (px)", "centroid (x=col, y=row)", "bbox x, y, w, h"], cc.comps.map((c) => [c.id, c.area, vs([c.sx / c.area, c.sy / c.area], 3), `${c.x0}, ${c.y0}, ${c.x1 - c.x0 + 1}, ${c.y1 - c.y0 + 1}`])) +
        note(`Opening = erode then dilate (removes specks smaller than the element); closing = dilate then erode (fills holes/gaps). "iterations=2" repeats each step: opening ×2 = erode, erode, dilate, dilate. Border: ${zeroOut ? "outside = 0, so erosion eats objects touching the border (textbook)" : "OpenCV default: outside pixels are ignored, so objects touching the border are NOT eroded from outside"}.`);
    },
    "c-otsu": (v) => {
      let lv, ct;
      if (v.mode === "hist") { ct = parseV(v.data); lv = (v.levels || "").trim() ? parseV(v.levels) : ct.map((_, i) => i); if (lv.length !== ct.length) throw new Error(`${lv.length} levels but ${ct.length} counts`); }
      else { const vals = parseV(v.data), mp = new Map(); vals.forEach((a) => mp.set(a, (mp.get(a) || 0) + 1)); lv = [...mp.keys()]; ct = lv.map((a) => mp.get(a)); }
      const P = lv.map((l, i) => [l, ct[i]]).filter((p) => p[1] > 0).sort((a, b) => a[0] - b[0]);
      if (P.length < 2) throw new Error("need at least two different grey levels");
      const N = sum(P.map((p) => p[1])), mT = sum(P.map((p) => p[0] * p[1])) / N, vT = sum(P.map((p) => p[1] * (p[0] - mT) ** 2)) / N;
      const rows = []; let n0 = 0, s0 = 0, q0 = 0;
      for (let i = 0; i < P.length - 1; i++) { n0 += P[i][1]; s0 += P[i][0] * P[i][1]; q0 += P[i][0] ** 2 * P[i][1];
        const n1 = N - n0, s1 = mT * N - s0, q1 = sum(P.map((p) => p[0] ** 2 * p[1])) - q0, w0 = n0 / N, w1 = n1 / N, m0 = s0 / n0, m1 = s1 / n1;
        const v0 = q0 / n0 - m0 * m0, v1 = q1 / n1 - m1 * m1, sb = w0 * w1 * (m0 - m1) ** 2;
        rows.push({ T: P[i][0], next: P[i + 1][0], n0, n1, w0, w1, m0, m1, sb, sw: w0 * v0 + w1 * v1 }); }
      let bi = 0; rows.forEach((r, i) => { if (r.sb > rows[bi].sb * (1 + 1e-12) + 1e-15) bi = i; });
      const b = rows[bi];
      return ans(`Otsu threshold T = <b>${fx(b.T)}</b>: class 0 = values ≤ ${fx(b.T)} (${b.n0} px), class 1 = values &gt; ${fx(b.T)} (<b>${b.n1}</b> px → 255 with THRESH_BINARY)`) +
        tbl(["T (split ≤ T | &gt; T)", "n₀", "n₁", "w₀", "w₁", "μ₀", "μ₁", "σ²_B = w₀w₁(μ₀−μ₁)²", "σ²_W = w₀σ₀² + w₁σ₁²"], rows.map((r) => [r.T, r.n0, r.n1, r.w0, r.w1, r.m0, r.m1, r.sb, r.sw]), (i) => i === bi) +
        note(`N = ${N}, global mean ${f(mT)}, global variance ${f(vT)} = σ²_B + σ²_W on every row (maximising σ²_B = minimising σ²_W). Any T from ${fx(b.T)} up to just below ${fx(b.next)} gives the same split; OpenCV reports the lowest, ${fx(b.T)}. skimage.filters.threshold_otsu may return a value between the two levels; it then uses image &gt; T too.`);
    },
    "c-color": (v) => {
      const rows = parseM(v.c, { name: "colours" }).map((t) => (v.order === "bgr" ? [t[2], t[1], t[0]] : t));
      const lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
      const fl = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
      const out = rows.map(([R, G, B]) => { const mx = Math.max(R, G, B), mn = Math.min(R, G, B), d = mx - mn, V = mx, S = mx ? d / mx : 0;
        let Hh = 0; if (d) { if (mx === R) Hh = 60 * (G - B) / d; else if (mx === G) Hh = 120 + 60 * (B - R) / d; else Hh = 240 + 60 * (R - G) / d; } if (Hh < 0) Hh += 360;
        const Y = 0.299 * R + 0.587 * G + 0.114 * B, Cr = (R - Y) * 0.713 + 128, Cb = (B - Y) * 0.564 + 128;
        const [r, g, b] = [R, G, B].map(lin), X = (0.412453 * r + 0.35758 * g + 0.180423 * b) / 0.950456, Yl = 0.212671 * r + 0.71516 * g + 0.072169 * b, Z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
        const L = Yl > 0.008856 ? 116 * Math.cbrt(Yl) - 16 : 903.3 * Yl, A = 500 * (fl(X) - fl(Yl)), Bb = 200 * (fl(Yl) - fl(Z)), s = R + G + B;
        return [`${R}, ${G}, ${B}`, `${f(Y, 3)} → <b>${roundEven(Y)}</b>`, `${f(Hh, 2)}°, ${f(S, 4)}, ${f(V / 255, 4)}`, `<b>${roundEven(Hh / 2) % 180}, ${roundEven(S * 255)}, ${V}</b>`,
          `${roundEven(Y)}, ${roundEven(Cr)}, ${roundEven(Cb)}`, `${f(L, 2)}, ${f(A, 2)}, ${f(Bb, 2)}`, `${roundEven(L * 255 / 100)}, ${roundEven(A + 128)}, ${roundEven(Bb + 128)}`, s ? `${f(R / s, 3)}, ${f(G / s, 3)}, ${f(B / s, 3)}` : "–"]; });
      return tbl(["R, G, B", "gray 0.299R+0.587G+0.114B", "HSV (H°, S 0–1, V 0–1)", "OpenCV HSV uint8 (H/2, S·255, V)", "OpenCV YCrCb", "CIE L*a*b*", "OpenCV Lab uint8 ≈", "chromaticity r, g, b"], out) +
        note("cv2.imread gives <b>BGR</b>: pick the input order above. OpenCV HSV for uint8: H ∈ 0..179 (degrees/2), S and V ∈ 0..255; red wraps around (H near 0 and near 179). Gray uses these weights in OpenCV and skimage (skimage: 0.2125, 0.7154, 0.0721!).");
    },
    // ============================ WEEK 2 ============================
    "c-harris": (v) => {
      const k = evOr(v.k, 0.04); let Sxx, Syy, Sxy, out = "", npx = 0;
      if (v.mode === "M") { const M = shape(parseM(v.M, { name: "M" }), 2, 2, "M"); Sxx = M[0][0]; Sxy = M[0][1]; Syy = M[1][1]; }
      else { let Ix, Iy;
        if (v.mode === "patch") { const P = parseM(v.img, { name: "patch" }), g = grads(P, v.deriv, v.border); Ix = g.gx; Iy = g.gy;
          out += rowb(grid("patch I", P), grid(`Ix (${v.deriv}, correlate)`, Ix, { base: g.off }), grid("Iy", Iy, { base: g.off })); }
        else { Ix = parseM(v.Ix, { name: "Ix" }); Iy = parseM(v.Iy, { name: "Iy" }); if (Ix.length !== Iy.length || Ix[0].length !== Iy[0].length) throw new Error("Ix and Iy must have the same size"); }
        const xx = Ix.map((r) => r.map((a) => a * a)), yy = Iy.map((r) => r.map((a) => a * a)), xy = Ix.map((r, i) => r.map((a, j) => a * Iy[i][j]));
        Sxx = sum(xx.flat()); Syy = sum(yy.flat()); Sxy = sum(xy.flat()); npx = xx.flat().length;
        out += rowb(grid("Ix²", xx), grid("Iy²", yy), grid("Ix·Iy", xy)) + `Sums over the ${npx} pixels of the window (box weights): ΣIx² = ${f(Sxx)}, ΣIy² = ${f(Syy)}, ΣIxIy = ${f(Sxy)}`; }
      const M = [[Sxx, Sxy], [Sxy, Syy]], dt = Sxx * Syy - Sxy * Sxy, trc = Sxx + Syy, R = dt - k * trc * trc, disc = Math.sqrt(Math.max(0, trc * trc / 4 - dt)), l1 = trc / 2 + disc, l2 = trc / 2 - disc;
      const flat = l1 <= 1e-9 * (1 + Math.abs(trc)), thr = evOr(v.thr, 0);
      const verdict = flat ? "<b>FLAT</b>: both λ ≈ 0 (no gradient in the window), R ≈ 0" : R > thr ? `<b>CORNER</b>: R &gt; ${fx(thr)}, both λ large (gradients in two directions)` : R < 0 ? "<b>EDGE</b>: R &lt; 0, one λ ≫ the other (gradient in one direction only)" : `R between 0 and the threshold ${fx(thr)}: weak / flat-ish`;
      let o = out + rowb(box("M (structure tensor)", M, 1)) +
        `det M = ${f(Sxx)}·${f(Syy)} − ${f(Sxy)}² = <b>${f(dt)}</b>; trace M = <b>${f(trc)}</b><br>R = det − k·trace² = ${f(dt)} − ${k}·${f(trc)}² = <b>${f(R)}</b><br>eigenvalues λ₁ = ${f(l1)}, λ₂ = ${f(l2)} (λ₁λ₂ = det, λ₁+λ₂ = trace); Shi–Tomasi score min(λ) = <b>${f(l2)}</b>; λ₂/λ₁ = ${f(l1 ? l2 / l1 : NaN)}` + ans(verdict);
      if (v.mode !== "M" && v.deriv === "sobel") { const bs = evOr(v.bs, 3), s = 1 / (4 * bs * (v.u8 === "u8" ? 255 : 1)); o += note(`cv2.cornerHarris(img, blockSize=${bs}, ksize=3, k=${k}) scales the Sobel gradients by 1/(2^(ksize−1)·blockSize${v.u8 === "u8" ? "·255" : ""}) = ${f(s, 8)}, so it reports R × that⁴ = <b>${(R * s ** 4).toExponential(4)}</b>. Only the SCALE differs: corner / edge / flat and the ranking are the same.`); }
      return o + note("M is built from FIRST derivatives (structure tensor = second-moment matrix), not the Hessian of the image. Rotation invariant (eigenvalues), not scale invariant.");
    },
    "c-lk": (v) => {
      let Ix, Iy, It, out = "";
      if (v.mode === "frames") { const I1 = parseM(v.I1, { name: "frame 1" }), I2 = parseM(v.I2, { name: "frame 2" });
        if (I1.length !== I2.length || I1[0].length !== I2[0].length) throw new Error("frames must have the same size");
        const g1 = grads(I1, v.deriv, "valid"); let gx = g1.gx, gy = g1.gy;
        if (v.avg === "avg") { const g2 = grads(I2, v.deriv, "valid"); gx = gx.map((r, i) => r.map((a, j) => (a + g2.gx[i][j]) / 2)); gy = gy.map((r, i) => r.map((a, j) => (a + g2.gy[i][j]) / 2)); }
        const gt = gx.map((r, i) => r.map((_, j) => I2[i + 1][j + 1] - I1[i + 1][j + 1]));
        out += rowb(grid("Ix", gx, { base: 1 }), grid("Iy", gy, { base: 1 }), grid("It = I₂ − I₁", gt, { base: 1 }));
        Ix = gx.flat(); Iy = gy.flat(); It = gt.flat(); }
      else { Ix = parseV(v.Ix); Iy = parseV(v.Iy); It = parseV(v.It); if (Ix.length !== Iy.length || Ix.length !== It.length) throw new Error("Ix, Iy, It need the same number of values"); }
      const a = sum(Ix.map((x) => x * x)), b = sum(Ix.map((x, i) => x * Iy[i])), c = sum(Iy.map((y) => y * y)), p = -sum(Ix.map((x, i) => x * It[i])), q = -sum(Iy.map((y, i) => y * It[i]));
      const AtA = [[a, b], [b, c]], dt = a * c - b * b, trc = a + c, disc = Math.sqrt(Math.max(0, trc * trc / 4 - dt)), l1 = trc / 2 + disc, l2 = trc / 2 - disc;
      if (Ix.length <= 49) out += tbl(["i", "Ix", "Iy", "It", "Ix²", "IxIy", "Iy²", "IxIt", "IyIt"], Ix.map((x, i) => [i + 1, x, Iy[i], It[i], x * x, x * Iy[i], Iy[i] ** 2, x * It[i], Iy[i] * It[i]]).concat([["Σ", "", "", "", a, b, c, -p, -q]]));
      let sol, how;
      if (l2 > 1e-9 * Math.max(1, l1)) { sol = [(c * p - b * q) / dt, (a * q - b * p) / dt]; how = `[u, v] = (AᵀA)⁻¹ Aᵀb = 1/${f(dt)} · [[${f(c)}, ${f(-b)}], [${f(-b)}, ${f(a)}]] · [${f(p)}, ${f(q)}]`; }
      else { sol = lstsq([[a, b], [b, c]], [p, q]); how = `<span class="warn">AᵀA is singular (λ₂ ≈ 0): aperture problem, only the flow along the gradient (normal flow) is defined; minimum-norm solution shown</span>`; }
      return out + rowb(box("AᵀA = [[ΣIx², ΣIxIy], [ΣIxIy, ΣIy²]]", AtA, 1), vbox("Aᵀb = [−ΣIxIt, −ΣIyIt]", [p, q], 1)) + how +
        ans(`flow (u, v) = <b>${vs(sol)}</b> px/frame; |flow| = ${f(norm(sol))}, direction ${f(Math.atan2(sol[1], sol[0]) * R2D, 2)}° (x right, y down)`) +
        note(`Equation per pixel: Ix·u + Iy·v + It = 0. Eigenvalues of AᵀA: λ₁ = ${f(l1)}, λ₂ = ${f(l2)}: both large → well-conditioned (corner-like window); λ₂ ≈ 0 → edge → aperture problem; both ≈ 0 → flat, no flow. Same matrix as Harris.`);
    },
    "c-desc": (v) => {
      const metric = v.metric, t = evOr(v.t, 0.75);
      const parse = (s, pre) => lines(s).map((l, i) => { let name = `${pre}${i + 1}`; const m = l.match(/^([^:]+):(.*)$/); if (m) { name = m[1].trim(); l = m[2]; } return { name, tk: rowToks(l.replace(/[\[\]()]/g, " ")) }; });
      const A = parse(v.A, "a"), B = parse(v.B, "b"); if (!A.length || !B.length) throw new Error("need descriptors in both lists");
      const pc = (x) => { x = x >>> 0; let c = 0; while (x) { x &= x - 1; c++; } return c; };
      const conv = (d) => { if (metric === "hamming") { const bits = d.tk.every((s) => /^(0b)?[01]+$/.test(s)) && d.tk.some((s) => s.replace(/^0b/, "").length > 1);
          return bits ? { bits: d.tk.map((s) => s.replace(/^0b/, "")).join("") } : { ints: d.tk.map((s) => Number(s)) }; } return { v: d.tk.map((s) => ev(s)) }; };
      const a = A.map(conv), b = B.map(conv);
      const D = (p, q) => { if (metric === "hamming") { if (p.bits !== undefined) { if (p.bits.length !== q.bits?.length) throw new Error("bit strings have different lengths"); let c = 0; for (let i = 0; i < p.bits.length; i++) c += p.bits[i] !== q.bits[i]; return c; }
          if (p.ints.length !== q.ints?.length) throw new Error("descriptors have different lengths"); return sum(p.ints.map((x, i) => pc(x ^ q.ints[i]))); }
        if (p.v.length !== q.v.length) throw new Error("descriptors have different lengths"); const d = p.v.map((x, i) => x - q.v[i]);
        return metric === "l1" ? sum(d.map(Math.abs)) : metric === "l2sq" ? dot(d, d) : norm(d); };
      const M = a.map((p) => b.map((q) => D(p, q)));
      const best = M.map((r) => { const o = r.map((d, j) => [d, j]).sort((x, y) => x[0] - y[0]); return { j: o[0][1], d1: o[0][0], j2: o[1] ? o[1][1] : -1, d2: o[1] ? o[1][0] : Infinity, tie: o[1] && o[1][0] === o[0][0] }; });
      const bestA = B.map((_, j) => { let i0 = 0; M.forEach((r, i) => { if (r[j] < M[i0][j]) i0 = i; }); return i0; });
      const rows = best.map((r, i) => { const ratio = r.d2 > 0 && Number.isFinite(r.d2) ? r.d1 / r.d2 : r.d1 === 0 && r.d2 === 0 ? 1 : 0; const rp = ratio < t, mu = bestA[r.j] === i;
        return { i, ...r, ratio, rp, mu }; });
      const nm = (r) => `${A[r.i].name}→${B[r.j].name}`;
      return `<div class="c-scroll"><table class="kf-sum"><tr><th>${metric}</th>${B.map((q) => `<th>${esc(q.name)}</th>`).join("")}</tr>${M.map((r, i) => `<tr><th>${esc(A[i].name)}</th>${r.map((d, j) => `<td${best[i].j === j ? ' class="mk"' : ""}>${fx(d)}</td>`).join("")}</tr>`).join("")}</table></div>` +
        tbl(["query", "nearest", "d₁", "2nd", "d₂", "ratio d₁/d₂", `ratio &lt; ${t}`, "mutual (cross-check)"], rows.map((r) => [esc(A[r.i].name), esc(B[r.j].name) + (r.tie ? " (tie!)" : ""), r.d1, r.j2 >= 0 ? esc(B[r.j2].name) : "–", r.d2, r.ratio, r.rp ? "✓ keep" : "✗", r.mu ? "✓" : "✗"])) +
        ans(`plain nearest neighbour: ${rows.length} matches<br>ratio test: <b>${rows.filter((r) => r.rp).length}</b> (${rows.filter((r) => r.rp).map(nm).join(", ") || "none"})<br>cross-check (BFMatcher crossCheck=True): <b>${rows.filter((r) => r.mu).length}</b> (${rows.filter((r) => r.mu).map(nm).join(", ") || "none"})<br>both: <b>${rows.filter((r) => r.rp && r.mu).length}</b>`) +
        note("SIFT/SURF → L2 (NORM_L2, not squared). ORB/BRIEF/BRISK → Hamming (NORM_HAMMING) = number of differing bits; integers are treated as bytes (XOR + popcount). Lowe's test keeps a match when d₁ &lt; ratio·d₂ (strict).");
    },
    "c-rfit": (v) => {
      const P = parseM(v.P, { name: "points" }), n = P.length, t = ev(v.t), vert = v.dist === "vertical";
      let pairs = []; if ((v.pairs || "").trim()) pairs = parseM(v.pairs).map((r) => [r[0] - 1, r[1] - 1]); else for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([i, j]);
      const lineOf = (p, q) => { const A = p[1] - q[1], B = q[0] - p[0], C = p[0] * q[1] - q[0] * p[1], s = Math.hypot(A, B); return s ? [A / s, B / s, C / s] : null; };
      const eq = (L) => (Math.abs(L[1]) > 1e-12 ? `y = ${f(-L[0] / L[1])}·x + ${f(-L[2] / L[1])}` : `x = ${f(-L[2] / L[0])}`);
      const dists = (L) => P.map(([x, y]) => (vert ? (Math.abs(L[1]) > 1e-12 ? Math.abs(y - (-L[0] * x - L[2]) / L[1]) : Infinity) : Math.abs(L[0] * x + L[1] * y + L[2])));
      const res = pairs.map(([i, j]) => { if (i < 0 || j < 0 || i >= n || j >= n) throw new Error("pair index out of range (1-based)"); const L = lineOf(P[i], P[j]); if (!L) return null;
        const d = dists(L), inl = d.map((x, k) => [x, k]).filter((q) => q[0] <= t + 1e-12).map((q) => q[1]); return { i, j, L, d, inl, sd: sum(inl.map((k) => d[k])), edge: d.some((x) => Math.abs(x - t) < 1e-9) }; }).filter(Boolean);
      res.sort((x, y) => y.inl.length - x.inl.length || x.sd - y.sd);
      const b = res[0], I = b.inl.map((k) => P[k]);
      let refit = "";
      if (I.length >= 2) { const m = mean(I), sxx = sum(I.map((p) => (p[0] - m[0]) ** 2)), sxy = sum(I.map((p) => (p[0] - m[0]) * (p[1] - m[1]))), syy = sum(I.map((p) => (p[1] - m[1]) ** 2));
        const ols = sxx > 1e-12 ? [sxy / sxx, m[1] - sxy / sxx * m[0]] : null, ev2 = eigSym([[sxx, sxy], [sxy, syy]]), nrm = ev2.vecs[1], Lt = [nrm[0], nrm[1], -(nrm[0] * m[0] + nrm[1] * m[1])];
        refit = hd("REFIT ON THE BEST INLIERS") + (ols ? `least squares (vertical errors): <b>y = ${f(ols[0])}·x + ${f(ols[1])}</b><br>` : "") + `total least squares (perpendicular): <b>${eq(Lt)}</b>; inliers of the refit line: ${dists(Lt).filter((x) => x <= t + 1e-12).length}`; }
      const w = b.inl.length / n, N = Math.log(1 - 0.99) / Math.log(1 - w * w);
      return tbl(["pair (1-based)", "line", "# inliers", "inliers (1-based)"], res.slice(0, 15).map((r) => [`${r.i + 1}–${r.j + 1}`, eq(r.L), r.inl.length, r.inl.map((k) => k + 1).join(", ") + (r.edge ? ' <span class="warn">(a distance = t exactly)</span>' : "")]), (i) => i === 0) +
        (res.length > 15 ? note(`${res.length - 15} more pairs not shown`) : "") +
        ans(`best: points ${b.i + 1} &amp; ${b.j + 1}, ${eq(b.L)}, <b>${b.inl.length}</b> inliers with ${vert ? "vertical" : "perpendicular"} distance ≤ ${t}; outliers: ${P.map((_, k) => k).filter((k) => !b.inl.includes(k)).map((k) => k + 1).join(", ") || "none"}`) +
        tbl(["point", "x", "y", "distance to best line"], P.map((p, k) => [k + 1, p[0], p[1], b.d[k]]), (i) => b.inl.includes(i)) + refit +
        note(`Trying every pair = what RANSAC does at random. Inlier fraction w = ${f(w, 3)} → RANSAC (p = 0.99, s = 2) needs N = ${Number.isFinite(N) ? Math.ceil(N) : "–"} iterations. Check whether the question uses &lt; or ≤ t.`);
    },
    "c-houghv": (v) => {
      const P = parseM(v.P, { name: "points" }), st = evOr(v.dth, 1), rs = evOr(v.drho, 1), th = [];
      for (let t = 0; t < 180 - 1e-9; t += st) th.push(t);
      if (th.length > 3600) throw new Error("θ step too small");
      const acc = new Map(), R = P.map((p) => th.map((t) => p[0] * Math.cos(t / R2D) + p[1] * Math.sin(t / R2D)));
      P.forEach((p, i) => th.forEach((t, k) => { const rb = Math.round(R[i][k] / rs), key = `${k}|${rb}`; if (!acc.has(key)) acc.set(key, { k, rb, pts: [] }); acc.get(key).pts.push(i + 1); }));
      const top = [...acc.values()].sort((a, b) => b.pts.length - a.pts.length || a.k - b.k).slice(0, 10);
      return ans(`most votes: <b>${top[0].pts.length}</b> at θ = ${f(th[top[0].k], 3)}°, ρ = ${f(top[0].rb * rs, 3)} (points ${top[0].pts.join(", ")})`) +
        tbl(["votes", "θ (°)", "ρ (bin centre)", "points (1-based)"], top.map((e) => [e.pts.length, th[e.k], e.rb * rs, e.pts.join(", ")]), (i) => i === 0) +
        (th.length <= 12 ? hd("ρ = x·cosθ + y·sinθ FOR EVERY POINT") + tbl(["point", ...th.map((t) => `θ=${f(t, 2)}°`)], P.map((p, i) => [`${i + 1}: (${p.join(", ")})`, ...R[i]])) : "") +
        note(`${th.length} θ bins (step ${st}°), ρ rounded to multiples of ${rs}. OpenCV HoughLines uses θ ∈ [0, π), ρ may be negative; a line is returned when votes ≥ threshold. Image y points DOWN.`);
    },
    // ============================ WEEK 3 ============================
    "c-stereo": (v) => {
      const F = ev(v.f), B = ev(v.B), cx = evOr(v.cx, NaN), cy = evOr(v.cy, NaN), dd = evOr(v.dd, 1), M = (v.m || "").trim() ? parseM(v.m, { name: "matches" }) : [];
      const rows = M.map((r) => { const [xL, y, xR] = r.length === 2 ? [r[0], NaN, r[1]] : r, d = xL - xR, Z = F * B / d;
        return [`${xL}, ${Number.isNaN(y) ? "–" : y}, ${xR}`, d, Z, (xL - cx) * Z / F, (y - cy) * Z / F, Z * Z / (F * B) * dd, `${f(F * B / (d + dd))} … ${d - dd > 0 ? f(F * B / (d - dd)) : "∞"}`]; });
      const nd = evOr(v.nd, NaN), md = evOr(v.md, 0), zs = (v.z || "").trim() ? parseV(v.z) : [];
      return (rows.length ? tbl(["x_L, y, x_R", "d = x_L − x_R", "Z = fB/d", "X = (x_L−c_x)Z/f", "Y = (y−c_y)Z/f", `ΔZ ≈ Z²Δd/(fB), Δd=${dd}`, `Z range for d ± ${dd}`], rows) : "") +
        (zs.length ? hd("DISPARITY NEEDED FOR A DEPTH") + zs.map((z) => `Z = ${z} → d = fB/Z = ${f(F * B / z)} px`).join("<br>") : "") +
        (Number.isFinite(nd) ? hd("MEASURABLE DEPTH RANGE") + `disparities searched: ${md} … ${md + nd - 1} → closest measurable Z = fB/d_max = <b>${f(F * B / (md + nd - 1))}</b>; ${md > 0 ? `farthest Z = fB/${md} = ${f(F * B / md)}` : "d = 0 means infinitely far; d = 1 px ↔ Z = fB = " + f(F * B)}` : "") +
        note("f in pixels, B in metres → Z in metres. Rectified images: same row y in both images, x_R &lt; x_L for points in front. StereoBM/SGBM return d × 16 (divide by 16).");
    },
    "c-scan": (v) => {
      const L = parseM(v.L, { name: "left" }), Rm = parseM(v.R, { name: "right" }); if (L.length !== Rm.length || L[0].length !== Rm[0].length) throw new Error("left and right must have the same size");
      const base = +v.base, x = ev(v.x) - base, y = L.length === 1 ? 0 : evOr(v.y, Math.floor(L.length / 2) + base) - base, w = Math.round(evOr(v.w, 1)), wy = L.length === 1 ? 0 : w;
      const W = L[0].length, H = L.length, dmin = Math.round(evOr(v.dmin, 0)), dmax = Math.round(evOr(v.dmax, 10)), sgn = v.dir === "R" ? 1 : -1;
      const win = (I, yc, xc) => { if (yc - wy < 0 || yc + wy >= H || xc - w < 0 || xc + w >= W) return null; const o = []; for (let a = -wy; a <= wy; a++) for (let b = -w; b <= w; b++) o.push(I[yc + a][xc + b]); return o; };
      const wl = win(L, y, x); if (!wl) throw new Error("the left window does not fit inside the image at that pixel");
      const ml = sum(wl) / wl.length;
      const rows = []; for (let d = dmin; d <= dmax; d++) { const xr = x + sgn * d, wr = win(Rm, y, xr);
        if (!wr) { rows.push([d, xr + base, "outside", "", "", ""]); continue; } const mr = sum(wr) / wr.length;
        const sad = sum(wl.map((a, i) => Math.abs(a - wr[i]))), ssd = sum(wl.map((a, i) => (a - wr[i]) ** 2)), nu = sum(wl.map((a, i) => (a - ml) * (wr[i] - mr))), de = Math.sqrt(sum(wl.map((a) => (a - ml) ** 2)) * sum(wr.map((b) => (b - mr) ** 2)));
        const ncc = de ? nu / de : NaN, nccr = Math.sqrt(sum(wl.map((a) => a * a)) * sum(wr.map((b) => b * b))); rows.push([d, xr + base, sad, ssd, ncc, nccr ? dot(wl, wr) / nccr : NaN]); }
      const ok = rows.filter((r) => r[2] !== "outside"); if (!ok.length) throw new Error("no candidate window fits inside the right image");
      const pick = (k, mx) => ok.reduce((a, b) => ((mx ? b[k] > a[k] : b[k] < a[k]) ? b : a));
      const ci = { sad: 2, ssd: 3, ncc: 4, nccraw: 5 }[v.cost], bst = pick(ci, ci >= 4), fb = (v.fB || "").trim() ? parseV(v.fB) : [];
      return `left window (${2 * wy + 1}×${2 * w + 1}) at row ${y + base}, col ${x + base}: [${wl.join(", ")}]` +
        tbl(["d", "x_R", "SAD", "SSD", "ZNCC (zero-mean)", "NCC (no mean)"], rows, (i) => rows[i] === bst) +
        ans(`best by ${v.cost.toUpperCase()}: <b>d = ${bst[0]}</b> (x_R = ${bst[1]}); SAD → d=${pick(2)[0]}, SSD → d=${pick(3)[0]}, ZNCC → d=${pick(4, 1)[0]}${fb.length === 2 && bst[0] ? `; Z = ${fb[0]}·${fb[1]}/${bst[0]} = <b>${f(fb[0] * fb[1] / bst[0])}</b>` : ""}`) +
        note("SAD/SSD: smallest is best; NCC: largest is best (ZNCC is invariant to brightness offset and gain). Ties go to the smallest d here; check the question. Column numbers use the base you chose (0 = Python).");
    },

    // ============================ WEEK 4 ============================
    "c-cam": (v) => {
      const K = shape(parseM(v.K, { name: "K", n: 3 }), 3, 3, "K"); let R, rtxt = "";
      const ang = () => parseV(v.ang).map((a) => a / R2D);
      if (v.rmode === "matrix") R = shape(parseM(v.R, { name: "R", n: 3 }), 3, 3, "R");
      else if (v.rmode === "zyx" || v.rmode === "xyz") { const [a, b, c] = ang(); R = eulerR(a, b, c, v.rmode); rtxt = rowb(box("Rx(α)", Rx(a)), box("Ry(β)", Ry(b)), box("Rz(γ)", Rz(c))); }
      else if (v.rmode === "rvec") R = rodr(parseV(v.ang)); else R = Ide(3);
      const tv = parseV(v.t); if (tv.length !== 3) throw new Error("t / C needs 3 numbers");
      let t, C; if (v.tmode === "C") { C = tv; t = mv(R, C).map((a) => -a); } else { t = tv; C = mv(tr(R), t).map((a) => -a); }
      const P = mm(K, R.map((r, i) => [...r, t[i]]));
      const dc = (v.dist || "").trim() ? parseV(v.dist) : [], [k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0] = dc;
      const X = (v.X || "").trim() ? parseM(v.X, { name: "points" }) : [], obs = (v.obs || "").trim() ? parseM(v.obs, { name: "observed" }) : null;
      const rows = X.map((Xw, i) => { const Xc = vadd(mv(R, Xw), t), x = Xc[0] / Xc[2], y = Xc[1] / Xc[2], r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3;
        const xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y, uvw = mv(K, [xd, yd, 1]), u = uvw[0] / uvw[2], w = uvw[1] / uvw[2];
        const e = obs && obs[i] ? Math.hypot(u - obs[i][0], w - obs[i][1]) : null;
        return [i + 1, vs(Xw, 3), vs(Xc), Xc[2] > 0 ? f(Xc[2]) : `<span class="warn">${f(Xc[2])} behind!</span>`, vs([x, y]), dc.length ? vs([xd, yd]) : "–", `<b>${vs([u, w], 3)}</b>`, e === null ? "–" : f(e)]; });
      const bp = (v.bp || "").trim() ? parseM(v.bp, { name: "back-projection" }).map(([u, w, Z]) => { const xn = mv(minv(K, "K"), [u, w, 1]), Xc = xn.map((a) => (a * Z) / xn[2]), Xw = mv(tr(R), vsub(Xc, t)); return [vs([u, w], 2), Z, vs(xn), vs(Xc), `<b>${vs(Xw)}</b>`]; }) : [];
      const errs = rows.map((r) => r[7]).filter((e) => e !== "–").map(Number);
      return rtxt + rowb(box("K", K), box("R (world → camera)", R, 1), vbox("t", t, 1), vbox("C = −Rᵀt (camera centre, world)", C), box("P = K[R | t] (3×4)", P, 1)) +
        (rows.length ? tbl(["#", "X_world", "X_cam = R·X + t", "depth Z_c", "normalised (X/Z, Y/Z)", "distorted", "pixel (u, v)", "reproj. error"], rows) : "") +
        (errs.length ? ans(`mean reprojection error ${f(sum(errs) / errs.length)} px, RMS ${f(Math.sqrt(sum(errs.map((e) => e * e)) / errs.length))} px`) : "") +
        (bp.length ? hd("BACK-PROJECTION (pixel + depth → 3D; distortion ignored)") + tbl(["(u, v)", "Z_c", "K⁻¹[u v 1]", "X_cam", "X_world = Rᵀ(X_cam − t)"], bp) : "") +
        note("x_cam = R·X_world + t; t is NOT the camera position (C = −Rᵀt). Distortion (OpenCV order k1 k2 p1 p2 k3) is applied to normalised coordinates before K. The point must have Z_c &gt; 0.");
    },
    "c-rot": (v) => {
      let R;
      const vals = () => parseV(v.vals);
      switch (v.mode) {
        case "matrix": R = parseM(v.R, { name: "R", n: 3 }); break;
        case "zyx": case "xyz": { const [a, b, c] = vals().map((x) => x / R2D); R = eulerR(a, b, c, v.mode); break; }
        case "axis": { const q = vals(); if (q.length !== 4) throw new Error("axis-angle: ax ay az angle°"); const ax = q.slice(0, 3), nn = norm(ax); R = rodr(ax.map((a) => (a / nn) * q[3] / R2D)); break; }
        case "rvec": R = rodr(vals()); break;
        case "quat": { const q = vals(); if (q.length !== 4) throw new Error("quaternion needs 4 numbers w x y z"); R = quatR(q); break; }
        case "2d": { const a = vals()[0] / R2D; R = [[Math.cos(a), -Math.sin(a)], [Math.sin(a), Math.cos(a)]]; break; }
      }
      if (R.length === 2) { const th = Math.atan2(R[1][0], R[0][0]); return rowb(box("R (2D)", R, 1), box("R⁻¹ = Rᵀ", tr(R))) + ans(`θ = <b>${f(th * R2D)}°</b> (${f(th)} rad), det = ${f(mdet(R))}`); }
      shape(R, 3, 3, "R");
      const dt = mdet(R), oe = Math.max(...madd(mm(tr(R), R), Ide(3), -1).flat().map(Math.abs)), { th, axis } = axisAngle(R), q = [Math.cos(th / 2), ...axis.map((a) => a * Math.sin(th / 2))];
      const zyx = eulerOf(R, "zyx").map((a) => a * R2D), xyz = eulerOf(R, "xyz").map((a) => a * R2D), p = (v.p || "").trim() ? parseV(v.p) : null;
      return rowb(box("R", R, 1), box("R⁻¹ = Rᵀ", tr(R))) +
        (Math.abs(dt - 1) > 1e-6 || oe > 1e-6 ? `<div class="warn">not a rotation: det = ${f(dt)}, max |RᵀR − I| = ${f(oe, 6)}</div>` : `valid rotation: det = ${f(dt)}, RᵀR = I ✓<br>`) +
        tbl(["representation", "value"], [["angle θ = acos((trace − 1)/2)", `<b>${f(th * R2D)}°</b> = ${f(th)} rad`], ["axis (unit)", vs(axis)], ["rotation vector θ·axis (cv2.Rodrigues, rad)", vs(axis.map((a) => a * th))],
          ["quaternion (w, x, y, z)", vs(q)], ["quaternion scipy as_quat() (x, y, z, w)", vs([...q.slice(1), q[0]])],
          ["Euler R = Rz(γ)Ry(β)Rx(α): α, β, γ (°) — scipy 'xyz' extrinsic / roll-pitch-yaw", vs(zyx)], ["Euler R = Rx(α)Ry(β)Rz(γ): α, β, γ (°) — scipy 'XYZ' intrinsic", vs(xyz)]]) +
        (p ? ans(`R·p = ${vs(mv(R, p))}; Rᵀ·p = ${vs(mv(tr(R), p))}`) : "") +
        note("Euler angles depend on the ORDER: the two conventions above give different angles for the same R. Quaternion q and −q are the same rotation (w ≥ 0 shown). Near β = ±90° Euler angles hit gimbal lock (α, γ not unique).");
    },
    "c-epi": (v) => {
      const K1 = (v.K1 || "").trim() ? shape(parseM(v.K1, { name: "K1", n: 3 }), 3, 3, "K1") : null, K2 = (v.K2 || "").trim() ? shape(parseM(v.K2, { name: "K2", n: 3 }), 3, 3, "K2") : K1;
      let E = null, F, out = "";
      if (v.mode === "Rt") { if (!K1) throw new Error("K1 is needed to get F from R, t"); const R = shape(parseM(v.R, { name: "R", n: 3 }), 3, 3, "R"), t = parseV(v.t), tx = skew(t); E = mm(tx, R);
        F = mm(mm(tr(minv(K2, "K2")), E), minv(K1, "K1")); out += rowb(box("[t]×", tx), box("R", R), box("E = [t]×R", E, 1), box("K₂⁻ᵀ", tr(minv(K2))), box("K₁⁻¹", minv(K1)), box("F = K₂⁻ᵀ E K₁⁻¹", F, 1)); }
      else if (v.mode === "E") { E = shape(parseM(v.E, { name: "E" }), 3, 3, "E"); if (!K1) throw new Error("K1 is needed to get F from E"); F = mm(mm(tr(minv(K2, "K2")), E), minv(K1, "K1")); out += rowb(box("E", E), box("F = K₂⁻ᵀ E K₁⁻¹", F, 1)); }
      else { F = shape(parseM(v.F, { name: "F" }), 3, 3, "F"); out += rowb(box("F", F, 1)); if (K1) { E = mm(mm(tr(K2), F), K1); out += rowb(box("E = K₂ᵀ F K₁", E)); } }
      const s = svd(F), e1 = s.V.map((r) => r[2]), e2 = s.U.map((r) => r[2]), fn = norm(F.flat());
      const ep = (e) => (Math.abs(e[2]) > 1e-9 * norm(e) ? `<b>${vs([e[0] / e[2], e[1] / e[2]], 3)}</b> px` : `at infinity, direction ${vs([e[0], e[1]])} (parallel epipolar lines)`);
      out += rowb(box("F / F₃₃", Math.abs(F[2][2]) > 1e-12 ? msc(F, 1 / F[2][2]) : [["F₃₃ = 0"]]), box("F / ‖F‖", msc(F, 1 / fn))) +
        `singular values of F: ${vs(s.S, 6)} → rank ${s.S[2] < 1e-9 * s.S[0] ? "2 ✓" : '<span class="warn">3 (not a valid F; σ₃ should be 0)</span>'}; det F = ${f(mdet(F), 8)}` +
        (E ? `<br>singular values of E: ${vs(svd(E).S, 6)} (valid E: two equal, one zero)` : "") +
        `<br>epipole in image 1 (F·e₁ = 0): ${ep(e1)}<br>epipole in image 2 (Fᵀ·e₂ = 0): ${ep(e2)}`;
      const W = evOr(v.W, 640), X1 = (v.x1 || "").trim() ? parseM(v.x1, { name: "x1" }) : [], X2 = (v.x2 || "").trim() ? parseM(v.x2, { name: "x2" }) : [];
      const lineTxt = (l) => { const n = Math.hypot(l[0], l[1]); return Math.abs(l[1]) > 1e-12 * n ? `${f(l[0])}u + ${f(l[1])}v + ${f(l[2])} = 0 → v = ${f(-l[0] / l[1])}·u + ${f(-l[2] / l[1])}; v(0) = ${f(-l[2] / l[1], 2)}, v(${W}) = ${f(-(l[2] + l[0] * W) / l[1], 2)}` : `vertical: u = ${f(-l[2] / l[0], 2)}`; };
      const rows = X1.map((p, i) => { const x1 = [p[0], p[1], 1], l2 = mv(F, x1), q = X2[i], o = [`(${p[0]}, ${p[1]})`, vs(l2), lineTxt(l2)];
        if (q) { const x2 = [q[0], q[1], 1], r = dot(x2, l2), l1 = mv(tr(F), x2), d2 = Math.abs(r) / Math.hypot(l2[0], l2[1]), d1 = Math.abs(r) / Math.hypot(l1[0], l1[1]), samp = r * r / (l2[0] ** 2 + l2[1] ** 2 + l1[0] ** 2 + l1[1] ** 2);
          o.push(`(${q[0]}, ${q[1]})`, f(r, 6), f(d2), f(d1), f(samp, 6)); } else o.push("–", "–", "–", "–", "–");
        return o; });
      return out + (rows.length ? tbl(["x₁", "l₂ = F·x₁ (a, b, c)", "epipolar line in image 2", "x₂", "x₂ᵀ F x₁", "dist x₂ ↔ l₂ (px)", "dist x₁ ↔ l₁ = Fᵀx₂", "Sampson error"], rows) : "") +
        note("Convention x₂ᵀ F x₁ = 0 (OpenCV: points1 = image 1, points2 = image 2). X₂ = R·X₁ + t (camera 2 relative to camera 1, as cv2.recoverPose returns). F and E are only defined up to scale: compare F/F₃₃ or F/‖F‖. A point maps to a LINE, not a point.");
    },
    "c-homog": (v) => {
      let H, out = "";
      if (v.mode === "estimate") { const C = parseM(v.corr, { name: "correspondences" }); if (C.length < 4 || C[0].length !== 4) throw new Error("need ≥ 4 lines \"x y x' y'\"");
        const nrmT = (pts) => { if (v.norm !== "yes") return Ide(3); const m = mean(pts), d = sum(pts.map((p) => dist(p, m))) / pts.length, s = Math.SQRT2 / d; return [[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]]; };
        const T1 = nrmT(C.map((r) => [r[0], r[1]])), T2 = nrmT(C.map((r) => [r[2], r[3]]));
        const A = []; C.forEach((r) => { const [x, y] = mv(T1, [r[0], r[1], 1]), [u, w] = mv(T2, [r[2], r[3], 1]); A.push([-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, w * x, w * y, w]); });
        const s = svd(A), h = s.V.map((r) => r[8]), Hn = [h.slice(0, 3), h.slice(3, 6), h.slice(6, 9)];
        H = mm(mm(minv(T2), Hn), T1); if (Math.abs(H[2][2]) > 1e-12) H = msc(H, 1 / H[2][2]);
        const err = C.map((r) => { const p = mv(H, [r[0], r[1], 1]); return Math.hypot(p[0] / p[2] - r[2], p[1] / p[2] - r[3]); });
        out += (C.length <= 6 ? rowb(box(`A (${A.length}×9)${v.norm === "yes" ? ", normalised coords" : ""}`, A)) : "") + `singular values of A: ${vs(s.S, 5)} (smallest → h)` +
          tbl(["#", "x, y", "x', y'", "H·x mapped", "error (px)"], C.map((r, i) => { const p = mv(H, [r[0], r[1], 1]); return [i + 1, `${r[0]}, ${r[1]}`, `${r[2]}, ${r[3]}`, vs([p[0] / p[2], p[1] / p[2]], 3), err[i]]; })); }
      else H = shape(parseM(v.H, { name: "H", n: 3 }), 3, 3, "H");
      const Hi = minv(H, "H"), P = (v.pts || "").trim() ? parseM(v.pts, { name: "points" }) : [];
      return out + rowb(box("H (H₃₃ = 1)", H, 1), box("H⁻¹ (scaled)", Math.abs(Hi[2][2]) > 1e-12 ? msc(Hi, 1 / Hi[2][2]) : Hi)) +
        (P.length ? tbl(["point", "H·[x y 1] = (x', y', w)", "→ (x'/w, y'/w)", "H⁻¹ maps it back from"], P.map((p) => { const q = mv(H, [p[0], p[1], 1]), b = mv(Hi, [p[0], p[1], 1]); return [`(${p[0]}, ${p[1]})`, vs(q), `<b>${vs([q[0] / q[2], q[1] / q[2]], 3)}</b>`, vs([b[0] / b[2], b[1] / b[2]], 3)]; })) : "") +
        note("H has 8 DoF → 4 point pairs minimum (no 3 collinear). Divide by the third coordinate w! Valid for a planar scene or a purely rotating camera. cv2.findHomography(src, dst) gives the same H for 4 points; with more points it refines the reprojection error, so the last digits can differ slightly.");
    },
    "c-triang": (v) => {
      const P1 = shape(parseM(v.P1, { name: "P1" }), 3, 4, "P1"), P2 = shape(parseM(v.P2, { name: "P2" }), 3, 4, "P2"), M = parseM(v.m, { name: "matches" });
      let first = "";
      const rows = M.map((r, i) => { const [u1, v1, u2, v2] = r, A = [P1[2].map((a, k) => u1 * a - P1[0][k]), P1[2].map((a, k) => v1 * a - P1[1][k]), P2[2].map((a, k) => u2 * a - P2[0][k]), P2[2].map((a, k) => v2 * a - P2[1][k])];
        const Xh = nullVec(A), X = Xh.slice(0, 3).map((a) => a / Xh[3]), Xh1 = [...X, 1], p1 = mv(P1, Xh1), p2 = mv(P2, Xh1);
        if (!i) first = rowb(box("A for match 1 (rows: u₁p₃ᵀ−p₁ᵀ, v₁p₃ᵀ−p₂ᵀ, u₂…, v₂…)", A), vbox("X̃ = null vector of A", Xh));
        return [i + 1, `(${u1}, ${v1}) ↔ (${u2}, ${v2})`, `<b>${vs(X)}</b>`, `${f(p1[2])}, ${f(p2[2])}`, `${f(Math.hypot(p1[0] / p1[2] - u1, p1[1] / p1[2] - v1))}, ${f(Math.hypot(p2[0] / p2[2] - u2, p2[1] / p2[2] - v2))}`]; });
      return first + tbl(["#", "x₁ ↔ x₂", "X (world)", "depth in cam 1, cam 2", "reproj. error 1, 2 (px)"], rows) +
        note("Linear (DLT) triangulation = cv2.triangulatePoints (which returns 4×N homogeneous: divide by the 4th row). Depth is the third coordinate of P·X̃ when P = K[R|t] with K₃₃ = 1; it must be &gt; 0 in both cameras.");
    },
    "c-homline": (v) => {
      const P = (v.P || "").trim() ? parseM(v.P, { name: "points" }) : [], L = (v.L || "").trim() ? parseM(v.L, { name: "lines" }) : [], out = [];
      const h = (p) => (p.length === 2 ? [p[0], p[1], 1] : p), pt = (x) => (Math.abs(x[2]) > 1e-12 ? `(${f(x[0] / x[2])}, ${f(x[1] / x[2])})` : `at infinity, direction (${f(x[0])}, ${f(x[1])})`);
      const ltxt = (l) => `${vs(l)}: ${f(l[0])}x + ${f(l[1])}y + ${f(l[2])} = 0${Math.abs(l[1]) > 1e-12 ? ` (y = ${f(-l[0] / l[1])}x + ${f(-l[2] / l[1])})` : ""}`;
      if (P.length >= 2) { const l = cross(h(P[0]), h(P[1])), n = Math.hypot(l[0], l[1]); let th = Math.atan2(l[1], l[0]), rho = -l[2] / n; if (th < 0) { th += Math.PI; rho = -rho; } if (th >= Math.PI - 1e-12) { th -= Math.PI; rho = -rho; }
        out.push(`line through points 1 and 2: l = x₁ × x₂ = ${ltxt(l)}<br>Hough form: θ = ${f(th * R2D, 3)}°, ρ = ${f(rho, 4)}`);
        if (P.length >= 3) out.push(`distance of point 3 to that line: |l·x₃|/√(a²+b²) = <b>${f(Math.abs(dot(l, h(P[2]))) / n)}</b>`); }
      if (L.length >= 2) out.push(`intersection of lines 1 and 2: l₁ × l₂ = ${vs(cross(L[0], L[1]))} → <b>${pt(cross(L[0], L[1]))}</b>`);
      if (L.length >= 1 && P.length >= 1) out.push(`point 1 on line 1? l·x = ${f(dot(L[0], h(P[0])))} (0 = on the line); distance ${f(Math.abs(dot(L[0], h(P[0]))) / Math.hypot(L[0][0], L[0][1]))}`);
      return out.join("<br>") || "enter points and/or lines";
    },
    // ============================ WEEK 5 ============================
    "c-kabsch": (v) => {
      const P = parseM(v.P, { name: "source" }), Q = parseM(v.Q, { name: "target" }), d = P[0].length;
      if (Q[0].length !== d || (d !== 2 && d !== 3)) throw new Error("points must be 2D or 3D, the same in both lists");
      const kab = (A, B) => { const pa = mean(A), qb = mean(B), Ac = A.map((p) => vsub(p, pa)), Bc = B.map((q) => vsub(q, qb)), H = mm(tr(Ac), Bc), s = svd(H);
        let R = mm(s.V, tr(s.U)), refl = false; if (mdet(R) < 0) { refl = true; const D = Ide(d); D[d - 1][d - 1] = -1; R = mm(mm(s.V, D), tr(s.U)); }
        return { pa, qb, H, s, R, t: vsub(qb, mv(R, pa)), refl }; };
      const app = (T, p) => vadd(mv(T.R, p), T.t), angle = (R) => (d === 2 ? Math.atan2(R[1][0], R[0][0]) * R2D : axisAngle(R).th * R2D);
      const maxd = evOr(v.maxd, Infinity);
      const nn = (p) => { let bj = 0, bd = Infinity; Q.forEach((q, j) => { const dd = dist(p, q); if (dd < bd) { bd = dd; bj = j; } }); return [bj, bd]; };
      const evalT = (T) => { const ds = P.map((p) => nn(app(T, p))[1]), inl = ds.filter((x) => x <= maxd); return { fit: inl.length / P.length, rmse: inl.length ? Math.sqrt(sum(inl.map((x) => x * x)) / inl.length) : NaN }; };
      let out = "", T;
      if (v.mode === "known") { if (P.length !== Q.length) throw new Error(`known correspondences need the same number of points (${P.length} vs ${Q.length})`);
        T = kab(P, Q); const res = P.map((p, i) => dist(app(T, p), Q[i]));
        out += `centroids: p̄ = ${vs(T.pa)}, q̄ = ${vs(T.qb)}` + rowb(box("H = Σ (p−p̄)(q−q̄)ᵀ", T.H), box("U", T.s.U), vbox("singular values", T.s.S), box("V", T.s.V), box(`R = V${T.refl ? "·diag(1,…,−1)" : ""}·Uᵀ`, T.R, 1), vbox("t = q̄ − R·p̄", T.t, 1)) +
          (T.refl ? note("det(VUᵀ) was −1 (reflection) → last sign flipped.") : "") +
          tbl(["#", "p", "q", "R·p + t", "residual"], P.map((p, i) => [i + 1, vs(p), vs(Q[i]), vs(app(T, p)), res[i]])) +
          ans(`rotation ${f(angle(T.R), 3)}°, t = ${vs(T.t)}, RMSE = <b>${f(Math.sqrt(sum(res.map((x) => x * x)) / res.length))}</b>`); }
      else { T = { R: Ide(d), t: Array(d).fill(0) }; let prev = "";
        const N = Math.max(1, Math.round(evOr(v.it, 10)));
        for (let it = 1; it <= N; it++) { const pr = P.map((p, i) => { const [j, dd] = nn(app(T, p)); return { i, j, dd }; }).filter((q) => q.dd <= maxd);
          if (pr.length < d) { out += `<div class="warn">iteration ${it}: fewer than ${d} pairs within max distance; stopped</div>`; break; }
          const key = pr.map((q) => `${q.i}-${q.j}`).join(","), before = Math.sqrt(sum(pr.map((q) => q.dd ** 2)) / pr.length);
          T = kab(pr.map((q) => P[q.i]), pr.map((q) => Q[q.j])); const after = Math.sqrt(sum(pr.map((q) => dist(app(T, P[q.i]), Q[q.j]) ** 2)) / pr.length);
          out += step(it <= 3, `iteration ${it}: ${pr.length} pairs, RMSE ${f(before)} → ${f(after)}`, `pairs (source → nearest target, 1-based): ${pr.map((q) => `${q.i + 1}→${q.j + 1} (${f(q.dd, 3)})`).join(", ")}` + rowb(box("R (total)", T.R, 1), vbox("t (total)", T.t, 1)));
          if (key === prev) { out += note(`correspondences unchanged → converged after ${it} iterations`); break; } prev = key; }
        out += ans(`final: rotation ${f(angle(T.R), 3)}°, t = ${vs(T.t)}`); }
      const e = evalT(T);
      return out + `fitness (source points with a target within ${Number.isFinite(maxd) ? maxd : "∞"}) = <b>${f(e.fit)}</b>, inlier RMSE = <b>${f(e.rmse)}</b>` +
        note("Kabsch: closed-form least squares GIVEN correspondences (not robust to wrong pairs). ICP re-guesses the pairs by nearest neighbour every iteration → local method, needs a good start. Open3D fitness = inliers / source points; inlier_rmse over inliers only.");
    },

    // ============================ WEEK 6 ============================
    "c-kmeans": (v) => {
      const X = parseM(v.P, { name: "points" }), k0 = Math.round(evOr(v.k, 2));
      let C = (v.C || "").trim() ? parseM(v.C, { name: "initial centroids" }) : X.slice(0, k0).map((p) => p.slice());
      if (C[0].length !== X[0].length) throw new Error("centroids and points must have the same dimension");
      const k = C.length, N = Math.max(1, Math.round(evOr(v.it, 20)));
      let lab = null, out = "", it = 0, empty = false;
      for (it = 1; it <= N; it++) { const D = X.map((p) => C.map((c) => dist(p, c))), L = D.map((r) => r.indexOf(Math.min(...r))), sse = sum(D.map((r, i) => r[L[i]] ** 2));
        const Cn = C.map((c, j) => { const m = X.filter((_, i) => L[i] === j); if (!m.length) { empty = true; return c; } return mean(m); });
        const same = lab && L.every((a, i) => a === lab[i]);
        out += step(it <= 3, `iteration ${it}: SSE ${f(sse)}${same ? " (assignments unchanged → converged)" : ""}`,
          `centroids used: ${C.map((c, j) => `c${j + 1} = ${vs(c)}`).join(", ")}` + tbl(["point", ...C.map((_, j) => `dist to c${j + 1}`), "→ cluster"], X.map((p, i) => [`${i + 1}: ${vs(p, 3)}`, ...D[i], `<b>c${L[i] + 1}</b>`])) +
          `new centroids (mean of members): ${Cn.map((c, j) => `c${j + 1} = <b>${vs(c)}</b>`).join(", ")}`);
        lab = L; const moved = Cn.some((c, j) => dist(c, C[j]) > 1e-12); C = Cn; if (same || !moved) break; }
      const inertia = sum(X.map((p, i) => dist(p, C[lab[i]]) ** 2));
      const sil = X.map((p, i) => { const own = X.filter((_, j) => j !== i && lab[j] === lab[i]); if (!own.length) return 0; const a = sum(own.map((q) => dist(p, q))) / own.length;
        let b = Infinity; for (let j = 0; j < k; j++) if (j !== lab[i]) { const o = X.filter((_, q) => lab[q] === j); if (o.length) b = Math.min(b, sum(o.map((q) => dist(p, q))) / o.length); } return Number.isFinite(b) ? (b - a) / Math.max(a, b) : 0; });
      return out + ans(`final centroids: ${C.map((c, j) => `c${j + 1} = <b>${vs(c)}</b> (${lab.filter((a) => a === j).length} pts)`).join(", ")}<br>labels (1-based clusters): [${lab.map((a) => a + 1).join(", ")}]<br>inertia (SSE to final centroids) = <b>${f(inertia)}</b>; mean silhouette = ${f(sum(sil) / sil.length)}`) +
        (empty ? note('<span class="warn">a cluster became empty; its centroid was kept.</span>') : "") +
        note("Ties go to the lower-numbered centroid. sklearn KMeans uses k-means++ random starts unless you pass init=array and n_init=1, so its numbering may differ. Converges to a LOCAL minimum; depends on the initial centroids.");
    },
    "c-dbscan": (v) => {
      const X = parseM(v.P, { name: "points" }), eps = ev(v.eps), mp = Math.round(ev(v.mp)), self = v.self === "yes", n = X.length;
      const dm = v.metric === "l1" ? (a, b) => sum(vsub(a, b).map(Math.abs)) : dist;
      const D = X.map((p) => X.map((q) => dm(p, q))), Nb = D.map((r, i) => r.map((d, j) => [d, j]).filter(([d, j]) => d <= eps + 1e-12 && (self || j !== i)).map((q) => q[1]));
      const core = Nb.map((nb) => nb.length >= mp), lab = Array(n).fill(-1); let c = 0;
      for (let i = 0; i < n; i++) { if (lab[i] !== -1 || !core[i]) continue; lab[i] = c; const st = [i];
        while (st.length) { const p = st.pop(); if (!core[p]) continue; for (const q of Nb[p]) if (lab[q] === -1) { lab[q] = c; if (core[q]) st.push(q); } } c++; }
      const type = (i) => (core[i] ? "core" : lab[i] >= 0 ? "border" : "noise");
      return (n <= 12 ? hd("DISTANCES") + tbl(["", ...X.map((_, j) => j + 1)], D.map((r, i) => [i + 1, ...r.map((d) => (d <= eps + 1e-12 ? `<b>${f(d, 3)}</b>` : f(d, 3)))])) : "") +
        tbl(["point", "coords", `neighbours within ε = ${eps} ${self ? "(incl. itself)" : "(excl. itself)"}`, "count", "type", "cluster"], X.map((p, i) => [i + 1, vs(p, 3), Nb[i].map((j) => j + 1).join(", "), Nb[i].length, type(i), lab[i] >= 0 ? lab[i] + 1 : "noise"])) +
        ans(`<b>${c}</b> cluster(s); core ${core.filter(Boolean).length}, border ${lab.filter((a, i) => a >= 0 && !core[i]).length}, noise <b>${lab.filter((a) => a < 0).length}</b>`) +
        note(`Core point: ≥ minPts neighbours within ε (distance ≤ ε). sklearn DBSCAN(eps, min_samples) counts the point ITSELF — choose "incl. itself" for sklearn; some slides count only the others. Border points are reachable from a core point but not core; labels here are 1-based (sklearn: 0-based, noise = −1). A border point near two clusters goes to the one found first.`);
    },
    "c-meanshift": (v) => {
      const X = parseM(v.P, { name: "points" }), h = ev(v.h), gauss = v.kern === "gauss", S = (v.S || "").trim() ? parseM(v.S, { name: "start points" }) : X;
      const shift = (x) => { const w = X.map((p) => { const d = dist(p, x); return gauss ? Math.exp(-(d * d) / (2 * h * h)) : +(d <= h + 1e-12); }), W = sum(w);
        return W ? { m: X[0].map((_, j) => sum(X.map((p, i) => w[i] * p[j])) / W), W, n: w.filter((a) => a > 0).length } : { m: x, W: 0, n: 0 }; };
      const res = S.map((s0) => { let x = s0.slice(); const tr_ = [x]; for (let it = 0; it < 100; it++) { const { m } = shift(x); const d = dist(m, x); x = m; tr_.push(x); if (d < 1e-9) break; } return tr_; });
      const modes = []; const lab = res.map((t) => { const m = t[t.length - 1]; let j = modes.findIndex((q) => dist(q, m) < h / 2); if (j < 0) { modes.push(m); j = modes.length - 1; } return j; });
      const first = res[0], s1 = shift(S[0]);
      return `start ${vs(S[0])}: ${s1.n} points in the window, new mean ${vs(s1.m)}` + tbl(["iteration", "position"], first.slice(0, 15).map((p, i) => [i, vs(p)])) +
        ans(`${modes.length} mode(s): ${modes.map((m, j) => `m${j + 1} = <b>${vs(m)}</b>`).join(", ")}<br>each start → mode: [${lab.map((a) => a + 1).join(", ")}]`) +
        note(`Mean shift moves to the ${gauss ? "Gaussian-weighted" : "flat-kernel (points within h)"} mean until it stops; points ending at the same mode form a cluster (modes closer than h/2 merged). Bigger bandwidth → fewer clusters.`);
    },
    "c-poly": (v) => {
      const T = parseM(v.P, { name: "train points" }), dg = Math.round(ev(v.deg)), x = T.map((r) => r[0]), y = T.map((r) => r[1]);
      if (T.length < dg + 1) throw new Error(`degree ${dg} needs at least ${dg + 1} points`);
      const A = x.map((a) => Array.from({ length: dg + 1 }, (_, j) => a ** j)), c = lstsq(A, y), pr = (a) => sum(c.map((cj, j) => cj * a ** j));
      const yh = x.map(pr), mse = sum(y.map((a, i) => (a - yh[i]) ** 2)) / y.length, my = sum(y) / y.length, r2 = 1 - sum(y.map((a, i) => (a - yh[i]) ** 2)) / sum(y.map((a) => (a - my) ** 2));
      const Te = (v.test || "").trim() ? parseM(v.test, { name: "test points" }) : [], tm = Te.length ? sum(Te.map((r) => (r[1] - pr(r[0])) ** 2)) / Te.length : NaN;
      const at = (v.at || "").trim() ? parseV(v.at) : [];
      const eq = c.map((cj, j) => `${f(cj)}${j ? "·x" + (j > 1 ? `^${j}` : "") : ""}`).join(" + ");
      return (A.length <= 10 ? rowb(box("design matrix A = [1, x, x², …]", A), vbox("y", y)) : "") + ans(`ŷ = <b>${eq}</b><br>np.polyfit(x, y, ${dg}) order (highest power first): [${c.slice().reverse().map((a) => f(a)).join(", ")}]`) +
        tbl(["x", "y", "ŷ", "residual"], x.map((a, i) => [a, y[i], yh[i], y[i] - yh[i]])) +
        `train MSE = <b>${f(mse)}</b>, RMSE = ${f(Math.sqrt(mse))}, R² = ${f(r2)}${Te.length ? `<br>test MSE = <b>${f(tm)}</b> on ${Te.length} points` : ""}${at.length ? "<br>" + at.map((a) => `ŷ(${a}) = <b>${f(pr(a))}</b>`).join(", ") : ""}` +
        note("Least squares: minimise Σ(y − ŷ)². Linear in the coefficients, so it is linear regression on [1, x, x², …]. Higher degree: train MSE never increases; test MSE eventually rises (overfitting). MSE divides by N (sklearn mean_squared_error).");
    },
    // ============================ WEEK 7 ============================
    "c-hist2": (v) => {
      const world = rowToks((v.world || "").trim()); if (!world.length) throw new Error("enter the map, e.g. green red red green green");
      const n = world.length; let p = (v.prior || "").trim() ? parseV(v.prior) : Array(n).fill(1 / n); if (p.length !== n) throw new Error(`prior has ${p.length} values, map has ${n} cells`);
      const ph = evOr(v.phit, 0.6), pm = evOr(v.pmiss, 0.2), pe = evOr(v.pex, 1), po = evOr(v.pov, 0), pu = evOr(v.pun, 0), cyc = v.cyc === "cyclic";
      const hdr = ["", ...world.map((w, i) => `${i + 1}: ${esc(w)}`)], rowsOut = []; let out = "";
      const row = (name, a, b) => `<tr${b ? ' class="mk"' : ""}><th>${name}</th>${a.map((x) => `<td>${fx(x)}</td>`).join("")}</tr>`;
      let body = row("start", p);
      lines(v.steps).forEach((l, si) => { const [cmd, ...rest] = l.split(/\s+/), c = cmd.toLowerCase();
        if (c === "sense" || c === "like") { const like = c === "like" ? parseV(rest.join(" ")) : world.map((w) => (w === rest.join(" ") ? ph : pm));
          if (like.length !== n) throw new Error(`step ${si + 1}: likelihood needs ${n} values`);
          const q = p.map((a, i) => a * like[i]), s = sum(q); if (!s) throw new Error(`step ${si + 1}: all probabilities became 0`);
          p = q.map((a) => a / s); body += row(`${esc(l)}: likelihood`, like) + row("prior × likelihood", q) + row(`÷ ${f(s)} = posterior`, p, 1); }
        else if (c === "move") { const U = Math.round(ev(rest[0] || "1")), q = Array(n).fill(0);
          const put = (i, w) => { let j = i; if (cyc) j = ((i % n) + n) % n; else j = Math.min(n - 1, Math.max(0, i)); q[j] += w; };
          p.forEach((a, i) => { put(i + U, a * pe); put(i + U + 1, a * po); put(i + U - 1, a * pu); });
          p = q; body += row(`${esc(l)} (exact ${pe}, over ${po}, under ${pu})`, p, 1); }
        else throw new Error(`step ${si + 1}: use "sense &lt;label&gt;", "like p1 p2 …" or "move k"`); });
      const mx = Math.max(...p), arg = p.map((a, i) => [a, i]).filter((q) => Math.abs(q[0] - mx) < 1e-12).map((q) => q[1] + 1);
      return `<div class="c-scroll"><table class="kf-sum"><tr>${hdr.map((h) => `<th>${h}</th>`).join("")}</tr>${body}</table></div>` + ans(`final belief: [${p.map((a) => f(a)).join(", ")}]; most likely cell(s): <b>${arg.join(", ")}</b> (p = ${f(mx)})`) +
        note(`Sense: multiply by p_hit (${ph}) where the cell matches the reading, p_miss (${pm}) elsewhere, then normalise. Move k (positive = right): exact/overshoot/undershoot split the mass; ${cyc ? "cyclic world (wraps around)" : "walls: mass is stopped at the ends"}. Move only blurs (entropy up), sense sharpens.`);
    },
    "c-particle": (v) => {
      const X = parseM(v.P, { name: "particles" }), n = X.length; let w = (v.w || "").trim() ? parseV(v.w) : Array(n).fill(1 / n); if (w.length !== n) throw new Error("one weight per particle");
      const z = parseV(v.z), s = ev(v.s), lm = (v.lm || "").trim() ? parseV(v.lm) : null;
      const pred = X.map((p) => (lm ? dist(p, lm) : p)), lik = pred.map((h) => { const d = lm ? h - z[0] : dist(h, z); return Math.exp(-(d * d) / (2 * s * s)) / (Math.sqrt(2 * Math.PI) * s); });
      const wl = w.map((a, i) => a * lik[i]), S = sum(wl); if (!S) throw new Error("all likelihoods are 0: σ too small?");
      const wn = wl.map((a) => a / S), cum = []; wn.reduce((a, b, i) => (cum[i] = a + b), 0);
      const est = X[0].map((_, j) => sum(X.map((p, i) => wn[i] * p[j]))), neff = 1 / sum(wn.map((a) => a * a));
      let res = "";
      const pick = (u) => { const i = cum.findIndex((c) => u <= c + 1e-12); return i < 0 ? n - 1 : i; };
      if (v.rs === "sys") { const u0 = ev(v.u); const us = Array.from({ length: n }, (_, i) => u0 + i / n), idx = us.map(pick);
        res = tbl(["i", "u = u₀ + i/N", "picks particle", "position"], us.map((u, i) => [i, u, idx[i] + 1, vs(X[idx[i]])])); }
      else if (v.rs === "multi") { const us = parseV(v.u), idx = us.map(pick); res = tbl(["random u", "picks particle", "position"], us.map((u, i) => [u, idx[i] + 1, vs(X[idx[i]])])); }
      return tbl(["#", "particle", lm ? "predicted distance to landmark" : "predicted z", "likelihood N(z; ẑ, σ²)", "w · likelihood", "normalised w", "cumulative"], X.map((p, i) => [i + 1, vs(p), lm ? pred[i] : vs(pred[i]), lik[i], wl[i], wn[i], cum[i]])) +
        ans(`weighted mean estimate = <b>${vs(est)}</b>; N_eff = 1/Σw² = ${f(neff)} of ${n}; highest weight: particle ${wn.indexOf(Math.max(...wn)) + 1}`) + res +
        note("Resampling picks particle i when u falls in its slice of the cumulative sum (u ≤ cumulative). Systematic: one u₀ ∈ [0, 1/N), then u₀ + i/N. After resampling all weights become 1/N. Gaussian normalising constant cancels when normalising.");
    },
    // ============================ WEEK 8 ============================
    "c-knn": (v) => {
      const T = parsePtsLab(v.T, "training"), Qs = parseM(v.Q, { name: "query" }), k = Math.round(ev(v.k)), d = T[0].x.length;
      let mu = Array(d).fill(0), sd = Array(d).fill(1);
      if (v.std === "yes") { mu = mean(T.map((t) => t.x)); sd = mu.map((m, j) => Math.sqrt(sum(T.map((t) => (t.x[j] - m) ** 2)) / T.length) || 1); }
      const sc = (x) => x.map((a, j) => (a - mu[j]) / sd[j]), dm = v.metric === "l1" ? (a, b) => sum(vsub(a, b).map(Math.abs)) : v.metric === "linf" ? (a, b) => Math.max(...vsub(a, b).map(Math.abs)) : dist;
      return Qs.map((q, qi) => { const o = T.map((t, i) => ({ i, lab: t.y, d: dm(sc(t.x), sc(q)) })).sort((a, b) => a.d - b.d), kk = o.slice(0, k), votes = {}, wv = {};
        kk.forEach((r) => { votes[r.lab] = (votes[r.lab] || 0) + 1; wv[r.lab] = (wv[r.lab] || 0) + (r.d ? 1 / r.d : 1e12); });
        const mx = Math.max(...Object.values(votes)), win = Object.keys(votes).filter((l) => votes[l] === mx).sort(), wwin = Object.keys(wv).sort((a, b) => wv[b] - wv[a])[0];
        const tieK = o[k] && Math.abs(o[k].d - o[k - 1].d) < 1e-12;
        return step(qi < 3, `query ${qi + 1} ${vs(q)} → <b>${esc(win.length > 1 ? win.join(" / ") + " (tie)" : win[0])}</b>`,
          tbl(["rank", "training point", "label", "distance"], o.slice(0, Math.min(o.length, k + 3)).map((r, j) => [j + 1, `${r.i + 1}: ${vs(T[r.i].x, 3)}`, esc(r.lab), r.d]), (i) => i < k) +
          `votes among the ${k} nearest: ${Object.entries(votes).map(([l, c]) => `${esc(l)}: ${c}`).join(", ")}${win.length > 1 ? ` <span class="warn">tie → sklearn picks the smallest label (${esc(win[0])}); distance-weighted picks ${esc(wwin)}</span>` : ""}` +
          (tieK ? `<br><span class="warn">distance tie at rank ${k} / ${k + 1}: which neighbour is used depends on the order</span>` : "") + `<br>distance-weighted (1/d) vote: ${esc(wwin)}`); }).join("") +
        note("k-NN stores the data (no training). Scale matters: a feature with a big range dominates the distance; standardise if the question says so. k = 1 → overfits; larger k → smoother boundary.");
    },
    "c-metrics": (v) => {
      let out = "";
      const bin = (TP, FP, FN, TN) => { const P = TP / (TP + FP), R = TP / (TP + FN), F1 = 2 * P * R / (P + R), A = (TP + TN) / (TP + FP + FN + TN), Sp = TN / (TN + FP);
        return tbl(["metric", "formula", "value"], [["accuracy", `(TP+TN)/all = (${TP}+${TN})/${TP + FP + FN + TN}`, A], ["precision", `TP/(TP+FP) = ${TP}/${TP + FP}`, P], ["recall (sensitivity, TPR)", `TP/(TP+FN) = ${TP}/${TP + FN}`, R],
          ["F1", "2PR/(P+R)", F1], ["specificity (TNR)", `TN/(TN+FP) = ${TN}/${TN + FP}`, Sp], ["false positive rate", "FP/(FP+TN)", 1 - Sp], ["balanced accuracy", "(TPR+TNR)/2", (R + Sp) / 2], ["IoU / Jaccard", "TP/(TP+FP+FN)", TP / (TP + FP + FN)]]); };
      if (v.mode === "counts") { const [TP, FP, FN, TN] = ["tp", "fp", "fn", "tn"].map((k) => evOr(v[k], 0)); out = bin(TP, FP, FN, TN); }
      else { const yt = rowToks(v.yt || ""), yp = rowToks(v.yp || ""); if (!yt.length || yt.length !== yp.length) throw new Error(`true has ${yt.length} labels, predicted ${yp.length}`);
        const cls = [...new Set([...yt, ...yp])].sort((a, b) => (isNaN(a) || isNaN(b) ? a.localeCompare(b) : a - b)), M = cls.map((a) => cls.map((b) => yt.filter((t, i) => t === a && yp[i] === b).length));
        out = `<div class="c-scroll"><table class="kf-sum"><tr><th>true ↓ / pred →</th>${cls.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>${M.map((r, i) => `<tr><th>${esc(cls[i])}</th>${r.map((a, j) => `<td${i === j ? ' class="mk"' : ""}>${a}</td>`).join("")}</tr>`).join("")}</table></div>`;
        const per = cls.map((c, i) => { const tp = M[i][i], fp = sum(M.map((r) => r[i])) - tp, fn = sum(M[i]) - tp, P = tp / (tp + fp), R = tp / (tp + fn); return [esc(c), tp, fp, fn, P, R, (2 * P * R) / (P + R), sum(M[i])]; });
        const acc = sum(cls.map((_, i) => M[i][i])) / yt.length, mac = (k) => sum(per.map((r) => (Number.isFinite(r[k]) ? r[k] : 0))) / per.length, wgt = (k) => sum(per.map((r) => (Number.isFinite(r[k]) ? r[k] * r[7] : 0))) / yt.length;
        out += tbl(["class", "TP", "FP", "FN", "precision", "recall", "F1", "support"], per) + ans(`accuracy = <b>${f(acc)}</b>; macro P/R/F1 = ${f(mac(4))} / ${f(mac(5))} / ${f(mac(6))}; weighted = ${f(wgt(4))} / ${f(wgt(5))} / ${f(wgt(6))}`);
        if (cls.length === 2) { const pos = cls.indexOf(v.pos.trim()) >= 0 ? cls.indexOf(v.pos.trim()) : 1, ng = 1 - pos; out += hd(`BINARY, POSITIVE CLASS = ${esc(cls[pos])}`) + bin(M[pos][pos], M[ng][pos], M[pos][ng], M[ng][ng]); } }
      return out + note("Rows = true class, columns = predicted (sklearn confusion_matrix). Precision: of what I called positive, how much was right. Recall: of the real positives, how many I found.");
    },
    "c-ap": (v) => {
      let det;
      if (v.mode === "boxes") { const D = parseM(v.D, { name: "detections" }), G = parseM(v.G, { name: "ground truth" }), thr = evOr(v.iou, 0.5), used = Array(G.length).fill(false);
        const iou = (a, b) => { const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), I = w * h; return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I); };
        det = D.map((r, i) => ({ i, s: r[0], b: r.slice(1) })).sort((a, b) => b.s - a.s).map((d) => { let bj = -1, bi = 0; G.forEach((g, j) => { const o = iou(d.b, g); if (o > bi) { bi = o; bj = j; } });
          const tp = bj >= 0 && bi >= thr && !used[bj]; if (tp) used[bj] = true; return { s: d.s, tp, why: `det ${d.i + 1}: best IoU ${f(bi, 3)} with GT ${bj + 1}${!tp && bi >= thr ? " (already matched)" : ""}` }; });
        det.nGT = G.length; }
      else { det = lines(v.L).map((l) => { const [s, t] = l.split(/[\s,]+/); return { s: ev(s), tp: /^(tp|1|true|t|y)$/i.test(t), why: "" }; }).sort((a, b) => b.s - a.s); det.nGT = ev(v.ngt); }
      const nG = det.nGT; let tp = 0, fp = 0;
      const rows = det.map((d, i) => { d.tp ? tp++ : fp++; return { r: i + 1, s: d.s, t: d.tp, tp, fp, P: tp / (tp + fp), R: tp / nG, why: d.why }; });
      const env = rows.map((_, i) => Math.max(...rows.slice(i).map((q) => q.P)));
      let ap = 0, pr = 0; rows.forEach((q, i) => { if (q.R > pr + 1e-15) { ap += (q.R - pr) * env[i]; pr = q.R; } });
      let skl = 0; pr = 0; rows.forEach((q) => { if (q.t) { skl += (q.R - pr) * q.P; pr = q.R; } });
      const pts = (k) => sum(Array.from({ length: k }, (_, j) => { const r = j / (k - 1), c = rows.filter((q) => q.R >= r - 1e-12).map((q) => q.P); return c.length ? Math.max(...c) : 0; })) / k;
      return tbl(["rank", "score", "TP/FP", "cum TP", "cum FP", "precision", `recall (/ ${nG} GT)`, "interp. precision", ...(v.mode === "boxes" ? ["matching"] : [])], rows.map((q, i) => [q.r, q.s, q.t ? "TP" : "FP", q.tp, q.fp, q.P, q.R, env[i], ...(v.mode === "boxes" ? [q.why] : [])])) +
        ans(`AP (all-point interpolation, VOC 2010+) = <b>${f(ap)}</b><br>AP (11-point, VOC 2007) = ${f(pts(11))}; AP (101-point, COCO) = ${f(pts(101))}; non-interpolated Σ ΔR·P (sklearn average_precision_score formula, recall over ALL ground truth) = ${f(skl)}`) +
        note("Sort detections by score (high first). Each ground-truth box can be matched once; a second detection on it is a FP. Recall divides by the number of ground-truth objects, including those never detected. mAP = mean of AP over classes.");
    },
    "c-pcan": (v) => {
      const X = parseM(v.P, { name: "data" }), n = X.length, d = X[0].length, div = v.div === "n" ? n : n - 1, k = Math.min(d, Math.max(1, Math.round(evOr(v.k, 1))));
      const mu = mean(X); let sd = Array(d).fill(1); if (v.std === "yes") sd = mu.map((m, j) => Math.sqrt(sum(X.map((x) => (x[j] - m) ** 2)) / n) || 1);
      const Z = X.map((x) => x.map((a, j) => (a - mu[j]) / sd[j])), C = mm(tr(Z), Z).map((r) => r.map((a) => a / div)), { val, vecs } = eigSym(C), tot = sum(val);
      const Wk = tr(vecs.slice(0, k)), S = mm(Z, Wk), Rc = mm(S, tr(Wk)), rerr = sum(Z.map((z, i) => sum(z.map((a, j) => (a - Rc[i][j]) ** 2)))) / n;
      let cum = 0; const ex = val.map((l) => { cum += l; return [l, l / tot, cum / tot]; }), need = (p) => ex.findIndex((e) => e[2] >= p - 1e-12) + 1;
      const Pn = (v.Q || "").trim() ? parseM(v.Q, { name: "new points" }) : [];
      return `mean ${vs(mu)}${v.std === "yes" ? `, std (÷N) ${vs(sd)}` : ""}` + rowb(box(`covariance (÷ ${v.div === "n" ? "N" : "N−1"})`, C, 1), box("eigenvectors (columns = PC1, PC2, …)", tr(vecs))) +
        tbl(["PC", "eigenvalue λ", "explained", "cumulative"], ex.map((e, i) => [i + 1, e[0], `${f(100 * e[1], 2)}%`, `${f(100 * e[2], 2)}%`])) +
        ans(`components needed: 90% → ${need(0.9)}, 95% → ${need(0.95)}, 99% → ${need(0.99)}; reconstruction MSE (per sample, ${k} PCs) = ${f(rerr)} = sum of dropped λ${v.div === "n" ? "" : " × (N−1)/N"}`) +
        (n <= 20 ? tbl(["sample", ...Array.from({ length: k }, (_, j) => `score PC${j + 1}`)], S.map((r, i) => [i + 1, ...r])) : "") +
        (Pn.length ? hd("PROJECT NEW POINTS") + tbl(["point", ...Array.from({ length: k }, (_, j) => `PC${j + 1}`)], Pn.map((p) => [vs(p), ...mv(tr(Wk), p.map((a, j) => (a - mu[j]) / sd[j]))])) : "") +
        note("Score = (x − mean)·eigenvector. Eigenvector signs are arbitrary (sklearn may flip them). Ratios are the same for ÷N and ÷N−1. sklearn PCA uses ÷(N−1) for explained_variance_ and does NOT standardise unless you do it first.");
    },
    "c-sizes": (v) => {
      const [W, H] = parseV(v.img), [w, h] = parseV(v.win), st = parseV(v.stride), sx = st[0], sy = st[1] ?? st[0];
      const nx = Math.floor((W - w) / sx) + 1, ny = Math.floor((H - h) / sy) + 1, s = evOr(v.scale, 2), L = Math.round(evOr(v.levels, 4));
      const lv = Array.from({ length: L }, (_, i) => { const lw = Math.floor(W / s ** i), lh = Math.floor(H / s ** i), a = lw >= w && lh >= h; return [i, `${lw}×${lh}`, a ? (Math.floor((lw - w) / sx) + 1) * (Math.floor((lh - h) / sy) + 1) : 0, `${f(w * s ** i, 2)}×${f(h * s ** i, 2)}`]; });
      const [n, kk, p, cs, dl = 1] = parseV(v.conv), [ci, co] = parseV(v.ch), on = Math.floor((n + 2 * p - dl * (kk - 1) - 1) / cs) + 1;
      return ans(`sliding window: ${nx} × ${ny} = <b>${nx * ny}</b> positions (floor((W − w)/stride) + 1 per axis)`) +
        tbl(["pyramid level", "image size (÷ scale^level)", "window positions", "object size it detects (in original px)"], lv) +
        ans(`conv layer: output size floor((${n} + 2·${p} − ${dl}·(${kk}−1) − 1)/${cs}) + 1 = <b>${on}</b> → ${on}×${on}×${co}; parameters (k²·C_in + 1)·C_out = (${kk}²·${ci} + 1)·${co} = <b>${(kk * kk * ci + 1) * co}</b>`) +
        note("Downscaling the image lets a fixed window find BIGGER objects; upscaling finds smaller ones. 'Same' padding with stride 1 keeps the size: p = (k−1)/2.");
    },
    // ============================ WEEKS 9–10 ============================
    "c-chain": (v) => {
      const d2 = v.mode === "2d", start = (v.start || "").trim() ? parseV(v.start) : null; let T, steps = [];
      const T2 = (x, y, th) => [[Math.cos(th), -Math.sin(th), x], [Math.sin(th), Math.cos(th), y], [0, 0, 1]];
      const T3 = (R, t) => [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]];
      if (d2) { T = start ? T2(start[0], start[1], (start[2] || 0) / R2D) : Ide(3); steps = parseM(v.T, { name: "motions" }).map((r) => T2(r[0], r[1], (r[2] || 0) / R2D)); }
      else if (v.mode === "3d") { T = start ? T3(eulerR(...[...start.slice(3, 6), 0, 0, 0].slice(0, 3).map((a) => a / R2D), "zyx"), start.slice(0, 3)) : Ide(4); steps = parseM(v.T, { name: "motions" }).map((r) => T3(eulerR(...[r[3] || 0, r[4] || 0, r[5] || 0].map((a) => a / R2D), "zyx"), r.slice(0, 3))); }
      else { T = Ide(4); steps = (v.T || "").split(/\n\s*\n/).filter((b) => b.trim()).map((b, i) => { const M = parseM(b, { name: `matrix ${i + 1}` }); if (M.length === 3 && M[0].length === 4) M.push([0, 0, 0, 1]); return shape(M, 4, 4, `matrix ${i + 1}`); }); }
      const pos = (M) => (d2 ? [M[0][2], M[1][2]] : [M[0][3], M[1][3], M[2][3]]), head = (M) => (d2 ? f(Math.atan2(M[1][0], M[0][0]) * R2D, 3) + "°" : vs(eulerOf(M.slice(0, 3).map((r) => r.slice(0, 3)), "zyx").map((a) => a * R2D), 3));
      const p0 = pos(T), rows = [["start", vs(p0), head(T), "–"]]; let len = 0, prev = p0;
      steps.forEach((S, i) => { T = v.frame === "world" ? mm(S, T) : mm(T, S); const p = pos(T); len += dist(p, prev); rows.push([i + 1, `<b>${vs(p)}</b>`, head(T), f(dist(p, prev))]); prev = p; });
      const Ti = minv(T), pt = (v.pt || "").trim() ? parseV(v.pt) : null, exp = (v.exp || "").trim() ? parseV(v.exp) : null;
      return tbl(["step", "position", d2 ? "heading θ" : "Euler α, β, γ (R = Rz·Ry·Rx), °", "step length"], rows) + rowb(box("final T", T, 1), box("T⁻¹", Ti)) +
        ans(`final position ${vs(pos(T))}; distance from start ${f(dist(pos(T), p0))}; path length ${f(len)}`) +
        (pt ? `point ${vs(pt)} given in the final frame → world: <b>${vs(mv(T, [...pt, 1]).slice(0, pt.length))}</b><br>` : "") +
        (exp ? `expected end ${vs(exp.slice(0, d2 ? 2 : 3))} → position error (drift) <b>${f(dist(pos(T), exp.slice(0, d2 ? 2 : 3)))}</b>` : "") +
        note(`${v.frame === "world" ? "World-frame increments: T_k = ΔT_k · T_{k−1}." : "Body-frame increments (odometry / VO): T_k = T_{k−1} · ΔT_k, each motion is in the robot's CURRENT frame (move forward, then turn)."} 2D line: dx dy dθ°; 3D line: tx ty tz rx ry rz (°). Matrix mode: 4×4 (or 3×4) blocks separated by a blank line.`);
    },
    "c-wls": (v) => {
      let A, b, wts, names = null, out = "";
      if (v.mode === "graph") { const E = lines(v.E).map((l) => rowToks(l).map((t) => ev(t)));
        const idx = [...new Set(E.flatMap((e) => (e.length >= 4 || (e.length === 3 && v.e3 === "rel") ? [e[0], e[1]] : [e[0]])))].sort((a, b) => a - b);
        const abs = E.some((e) => e.length === 2 || (e.length === 3 && v.e3 === "abs")); let fixed = null; if (!abs) fixed = idx[0];
        names = idx.filter((i) => i !== fixed); A = []; b = []; wts = [];
        E.forEach((e) => { const row = Array(names.length).fill(0), rel = e.length >= 4 || (e.length === 3 && v.e3 === "rel");
          if (rel) { const [i, j, z, s = 1] = e; if (names.includes(j)) row[names.indexOf(j)] += 1; if (names.includes(i)) row[names.indexOf(i)] -= 1; A.push(row); b.push(z); wts.push(1 / (s * s)); }
          else { const [i, z, s = 1] = e; if (names.includes(i)) row[names.indexOf(i)] = 1; A.push(row); b.push(z); wts.push(1 / (s * s)); } });
        if (fixed !== null) out += note(`no absolute measurement → x${fixed} fixed at 0 (gauge freedom).`); }
      else { A = parseM(v.A, { name: "A" }); b = parseV(v.b); const wv = (v.W || "").trim() ? parseV(v.W) : Array(b.length).fill(1); wts = v.wt === "sigma" ? wv.map((s) => 1 / (s * s)) : wv; }
      if (A.length !== b.length || wts.length !== b.length) throw new Error("A, b and the weights need the same number of rows");
      const AtW = tr(A).map((r) => r.map((a, i) => a * wts[i])), N = mm(AtW, A), rhs = mv(AtW, b);
      let x, cov = null; try { cov = minv(N, "AᵀWA"); x = mv(cov, rhs); } catch (e) { x = lstsq(A.map((r, i) => r.map((a) => a * Math.sqrt(wts[i]))), b.map((a, i) => a * Math.sqrt(wts[i]))); out += note('<span class="warn">AᵀWA singular: minimum-norm solution (add an anchor / prior)</span>'); }
      const r = vsub(mv(A, x), b), nm = names ? names.map((i) => `x${i}`) : x.map((_, i) => `x${i + 1}`);
      return out + rowb(box("A", A), vbox("b", b), vbox("W = 1/σ²", wts), box("AᵀWA", N, 1), vbox("AᵀWb", rhs, 1)) + (cov ? rowb(box("(AᵀWA)⁻¹ = covariance of x", cov)) : "") +
        ans(nm.map((n, i) => `${n} = <b>${f(x[i])}</b>${cov ? ` (σ ${f(Math.sqrt(Math.max(0, cov[i][i])))})` : ""}`).join(", ")) +
        tbl(["row", "A·x − b (residual)", "weighted r²"], r.map((a, i) => [i + 1, a, wts[i] * a * a])) + `weighted SSE = ${f(sum(r.map((a, i) => wts[i] * a * a)))}` +
        note("x = (AᵀWA)⁻¹AᵀWb. Pose graph lines: \"i j z σ\" means x_j − x_i = z (odometry or loop closure); \"i z σ\" means x_i = z (prior / GPS / anchor). A smaller σ (bigger weight) pulls the solution harder.");
    },
    "c-mat": (v) => {
      const A = parseM(v.A, { name: "A" }), m = A.length, n = A[0].length, B = (v.B || "").trim() ? parseM(v.B, { name: "B", n: m }) : null, bb = (v.b || "").trim() ? parseV(v.b) : null;
      let out = `A is ${m}×${n}` + rowb(box("A", A), box("Aᵀ", tr(A)));
      const s = svd(A), tol = Math.max(m, n) * s.S[0] * 1e-10, rank = s.S.filter((x) => x > tol).length;
      if (m === n) { const sym = A.every((r, i) => r.every((a, j) => Math.abs(a - A[j][i]) < 1e-12)), dt = mdet(A);
        out += `det = <b>${f(dt, 6)}</b>, trace = ${f(A.reduce((q, r, i) => q + r[i], 0))}, rank = ${rank}` + (Math.abs(dt) > 1e-12 ? rowb(box("A⁻¹", minv(A, "A"), 1)) : ' <span class="warn">(singular: no inverse)</span>');
        if (sym) { const e = eigSym(A); out += hd("EIGEN (symmetric → real, orthogonal vectors)") + rowb(vbox("eigenvalues", e.val, 1), box("eigenvectors (columns)", tr(e.vecs))); }
        else { const ls = polyRoots(charPoly(A)); out += hd("EIGEN (general)") + tbl(["λ", "eigenvector (unit)"], ls.map(([re, im]) => [im ? `${f(re)} ${im > 0 ? "+" : "−"} ${f(Math.abs(im))}i` : `<b>${f(re)}</b>`, im ? "complex" : vs(signFix(nullVec(madd(A, msc(Ide(n), re), -1))))])); } }
      else out += `rank = ${rank}`;
      out += hd("SVD  A = U·Σ·Vᵀ") + rowb(box("U", s.U), vbox("singular values σ", s.S, 1), box("V", s.V)) + `condition number σ_max/σ_min = ${f(s.S[0] / s.S[s.S.length - 1])}`;
      if (rank < n) out += `<br>null space (A·x = 0), last ${n - rank} column(s) of V: ${Array.from({ length: n - rank }, (_, i) => vs(s.V.map((r) => r[n - 1 - i]))).join("; ")}`;
      if (B) { if (B.length === n) out += rowb(box("A·B", mm(A, B), 1)); if (B.length === m && B[0].length === n) out += rowb(box("A + B", madd(A, B)), box("A − B", madd(A, B, -1))); if (B[0].length === n && B.length === m && m === 1 && n === 3) out += `<br>a × b = ${vs(cross(A[0], B[0]))}, a·b = ${f(dot(A[0], B[0]))}`; }
      if (m === 1 && n === 3) out += rowb(box("[a]× (skew-symmetric, for E = [t]×R)", skew(A[0])));
      if (bb) { if (bb.length !== m) throw new Error(`b needs ${m} numbers`); const x = lstsq(A, bb), r = vsub(mv(A, x), bb); out += ans(`${m === n && rank === n ? "solution of A·x = b" : "least-squares / minimum-norm solution (pseudo-inverse)"}: x = <b>${vs(x)}</b>, residual ‖Ax − b‖ = ${f(norm(r))}`); }
      return out + note("Matrices: rows on new lines or separated by ;, Python [[…]] and np.array(…) work, as do expressions (sqrt(2)/2, cos(30*deg)). Vectors' signs are arbitrary (numpy may show −v).");
    },
  };
  // Kalman presets: fill the matrix boxes (dt stays symbolic, evaluated from the Δt box)
  const KF = {
    cv1: { x: "0 1", P: "1 0\n0 1", F: "1 dt\n0 1", Q: "0 0\n0 0", H: "1 0", R: "1", u: "", z: "2" },
    cv2a: { x: "0 0 1 1", P: "I", F: "1 0 dt 0\n0 1 0 dt\n0 0 1 0\n0 0 0 1", Q: "0.01*I", H: "1 0 0 0\n0 1 0 0", R: "0.25 0\n0 0.25", u: "", z: "1.1 0.9\nnan\n3.2 2.8" },
    cv2b: { x: "0 1 0 1", P: "I", F: "1 dt 0 0\n0 1 0 0\n0 0 1 dt\n0 0 0 1", Q: "0.01*I", H: "1 0 0 0\n0 0 1 0", R: "0.25 0\n0 0.25", u: "", z: "1.1 0.9\nnan\n3.2 2.8" },
    ca1: { x: "0 0 1", P: "I", F: "1 dt dt^2/2\n0 1 dt\n0 0 1", Q: "0*I", H: "1 0 0", R: "1", u: "", z: "0.4\n2.1\n4.4" },
    rw2: { x: "0 0", P: "10*I", F: "I", Q: "0.5*I", H: "1 0\n0 1", R: "1 0\n0 1", u: "", z: "1 2\n1.4 2.2" },
  };
  window.CALC_PRESETS = {
    "c-conv": {
      box3: { K: "1 1 1\n1 1 1\n1 1 1", scale: "1/9", op: "corr" }, gauss3: { K: "1 2 1\n2 4 2\n1 2 1", scale: "1/16", op: "corr" },
      sobelx: { K: "-1 0 1\n-2 0 2\n-1 0 1", scale: "1", op: "corr" }, sobely: { K: "-1 -2 -1\n0 0 0\n1 2 1", scale: "1", op: "corr" },
      prewittx: { K: "-1 0 1\n-1 0 1\n-1 0 1", scale: "1", op: "corr" }, lap4: { K: "0 1 0\n1 -4 1\n0 1 0", scale: "1", op: "corr" },
      lap8: { K: "1 1 1\n1 -8 1\n1 1 1", scale: "1", op: "corr" }, sharpen: { K: "0 -1 0\n-1 5 -1\n0 -1 0", scale: "1", op: "corr" },
      median3: { K: "1 1 1\n1 1 1\n1 1 1", scale: "1", op: "median", border: "replicate" },
      erode3: { K: "1 1 1\n1 1 1\n1 1 1", scale: "1", op: "min", border: "ignore" }, dilate3: { K: "1 1 1\n1 1 1\n1 1 1", scale: "1", op: "max", border: "ignore" },
    },
  };
  const PRESETS = { "c-kf": KF, ...(window.CALC_PRESETS || {}) };
  document.querySelectorAll('section.calc [data-k="preset"]').forEach((sel) => sel.addEventListener("change", (e) => {
    const sec = sel.closest("section.calc"), p = (PRESETS[sec.id] || {})[e.target.value]; if (!p) return;
    for (const k in p) { const el = sec.querySelector(`[data-k="${k}"]`); if (el) el.value = p[k]; }
    sec.dispatchEvent(new Event("input"));
  }));
  document.querySelectorAll("section.calc").forEach((sec) => {
    const fn = calcs[sec.id], out = sec.querySelector("output");
    const go = () => { try { out.innerHTML = fn(get(sec)); } catch (e) { out.textContent = "Check the inputs: " + e.message; } };
    sec.addEventListener("input", go); sec.addEventListener("change", go); go();
  });
})();
