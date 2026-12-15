/**
 * Встроенный движок ImageToVector в браузере (порт логики из image_to_vector.py).
 * @param {Blob} blob — PNG/JPEG/WebP и т.п.
 * @param {object} opt — параметры с UI
 * @returns {Promise<{svg: string, paths: number, ms: number}>}
 */
export async function vectorizeBuiltinBlob(blob, opt) {
  const t0 = performance.now();
  const bmp = await createImageBitmap(blob);
  const w0 = bmp.width;
  const h0 = bmp.height;
  const scale = Math.max(0.1, Math.min(4, +opt.scale || 1));
  const sw = Math.max(1, Math.round(w0 * scale));
  const sh = Math.max(1, Math.round(h0 * scale));
  const canvas = new OffscreenCanvas(sw, sh);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const blur = Math.max(0, Math.min(15, +opt.blur || 0));
  if (blur > 0) ctx.filter = `blur(${blur}px)`;
  ctx.drawImage(bmp, 0, 0, sw, sh);
  ctx.filter = "none";
  const { data } = ctx.getImageData(0, 0, sw, sh);
  bmp.close();

  const n = sw * sh;
  const rgb = new Uint8Array(n * 3);
  const opaque = new Uint8Array(n);
  const alphaThr = 128;
  for (let i = 0; i < n; i++) {
    const p = i * 3;
    const d = i * 4;
    rgb[p] = data[d];
    rgb[p + 1] = data[d + 1];
    rgb[p + 2] = data[d + 2];
    opaque[i] = data[d + 3] >= alphaThr ? 1 : 0;
  }

  const mode = opt.mode === "bw" ? "bw" : "color";
  let labels;
  let palette;
  if (mode === "bw") {
    const thr = opt.threshold === "auto" || opt.threshold === "" || opt.threshold == null
      ? otsuThreshold(rgb, opaque, sw, sh)
      : +opt.threshold;
    ({ labels, palette } = quantizeBw(rgb, opaque, sw, sh, thr, !!+opt.invert));
  } else {
    const k = Math.max(2, Math.min(128, +opt.colors || 16));
    ({ labels, palette } = quantizeColor(rgb, opaque, sw, sh, k));
  }

  labels = removeSpecks(labels, sw, sh, +opt.min_area || 0);

  const ids = countLabels(labels);
  const order = [...ids.keys()].sort((a, b) => ids.get(b) - ids.get(a));

  const precision = 2;
  const traceOpt = {
    epsilon: +opt.epsilon || 0,
    minArea: +opt.min_area || 0,
    smooth: !!+opt.smooth,
    corner: +opt.corner || 50,
    scale,
    precision,
  };

  const allOpaque = opaque.every(v => v === 1);
  const body = [];
  for (let i = 0; i < order.length; i++) {
    const lab = order[i];
    const color = hexRgb(palette[lab * 3], palette[lab * 3 + 1], palette[lab * 3 + 2]);
    if (i === 0 && allOpaque) {
      body.push(`<rect width="${w0}" height="${h0}" fill="${color}"/>`);
      continue;
    }
    const stacked = new Uint8Array(n);
    for (let j = i; j < order.length; j++) {
      const L = order[j];
      for (let p = 0; p < n; p++) if (labels[p] === L) stacked[p] = 1;
    }
    const d = traceMask(stacked, sw, sh, traceOpt);
    if (d) body.push(`<path fill="${color}" fill-rule="evenodd" d="${d}"/>`);
  }

  const svg = (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w0}" height="${h0}" ` +
    `viewBox="0 0 ${w0} ${h0}" shape-rendering="geometricPrecision">\n` +
    body.join("\n") +
    "\n</svg>\n"
  );
  const paths = body.filter(s => s.startsWith("<path")).length;
  return { svg, paths, ms: Math.round(performance.now() - t0) };
}

function hexRgb(r, g, b) {
  const h = (x) => x.toString(16).padStart(2, "0");
  return `#${h(r)}${h(g)}${h(b)}`;
}

function rgbToLab(r, g, b) {
  let rr = r / 255;
  let gg = g / 255;
  let bb = b / 255;
  rr = rr <= 0.04045 ? rr / 12.92 : ((rr + 0.055) / 1.055) ** 2.4;
  gg = gg <= 0.04045 ? gg / 12.92 : ((gg + 0.055) / 1.055) ** 2.4;
  bb = bb <= 0.04045 ? bb / 12.92 : ((bb + 0.055) / 1.055) ** 2.4;
  const x = (rr * 0.4124564 + gg * 0.3575761 + bb * 0.1804375) / 0.95047;
  const y = rr * 0.2126729 + gg * 0.7151522 + bb * 0.072175;
  const z = (rr * 0.0193339 + gg * 0.119192 + bb * 0.9503041) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return [116 * fy, 500 * (fx - fy), 200 * (fy - fz)];
}

function labToRgb(L, a, b) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const inv = (t) => (t ** 3 > 0.008856 ? t ** 3 : (t - 16 / 116) / 7.787);
  let x = inv(fx) * 0.95047;
  let y = inv(fy);
  let z = inv(fz) * 1.08883;
  let rr = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
  let gg = x * -0.969266 + y * 1.8760108 + z * 0.041556;
  let bb = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
  const clip = (c) => Math.max(0, Math.min(255, Math.round(c * 255)));
  const lin = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
  return [clip(lin(rr)), clip(lin(gg)), clip(lin(bb))];
}

function quantizeColor(rgb, opaque, w, h, k) {
  const n = w * h;
  const labs = [];
  const idxs = [];
  for (let i = 0; i < n; i++) {
    if (!opaque[i]) continue;
    const p = i * 3;
    labs.push(rgbToLab(rgb[p], rgb[p + 1], rgb[p + 2]));
    idxs.push(i);
  }
  if (!idxs.length) throw new Error("Изображение полностью прозрачное");

  let sample = labs;
  if (labs.length > 200000) {
    const rng = mulberry32(0);
    const pick = new Set();
    while (pick.size < 200000) pick.add(Math.floor(rng() * labs.length));
    sample = [...pick].map(i => labs[i]);
  }

  const centers = kmeans(sample, k, 30);
  const paletteFlat = new Uint8Array(centers.length * 3);
  for (let c = 0; c < centers.length; c++) {
    const [r, g, b] = labToRgb(centers[c][0], centers[c][1], centers[c][2]);
    paletteFlat[c * 3] = r;
    paletteFlat[c * 3 + 1] = g;
    paletteFlat[c * 3 + 2] = b;
  }

  const labels = new Int32Array(n).fill(-1);
  for (let s = 0; s < idxs.length; s += 500000) {
    const end = Math.min(idxs.length, s + 500000);
    for (let j = s; j < end; j++) labels[idxs[j]] = nearestCenter(labs[j], centers);
  }
  return { labels, palette: paletteFlat };
}

function nearestCenter(lab, centers) {
  let best = 0;
  let bestD = Infinity;
  for (let c = 0; c < centers.length; c++) {
    const d = dist2(lab, centers[c]);
    if (d < bestD) {
      bestD = d;
      best = c;
    }
  }
  return best;
}

function dist2(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

function mulberry32(seed) {
  return () => {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function kmeans(points, k, maxIter) {
  const rng = mulberry32(0);
  k = Math.max(1, Math.min(k, points.length));
  const centers = [];
  const used = new Set();
  while (centers.length < k) {
    const i = Math.floor(rng() * points.length);
    if (used.has(i)) continue;
    used.add(i);
    centers.push(points[i].slice());
  }
  const assign = new Int32Array(points.length);
  for (let iter = 0; iter < maxIter; iter++) {
    let moved = 0;
    for (let i = 0; i < points.length; i++) {
      const c = nearestCenter(points[i], centers);
      if (assign[i] !== c) {
        assign[i] = c;
        moved++;
      }
    }
    const sums = Array.from({ length: k }, () => [0, 0, 0, 0]);
    for (let i = 0; i < points.length; i++) {
      const c = assign[i];
      sums[c][0] += points[i][0];
      sums[c][1] += points[i][1];
      sums[c][2] += points[i][2];
      sums[c][3]++;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c][3] === 0) continue;
      const nc = [sums[c][0] / sums[c][3], sums[c][1] / sums[c][3], sums[c][2] / sums[c][3]];
      if (dist2(nc, centers[c]) > 0.25) moved++;
      centers[c] = nc;
    }
    if (moved === 0) break;
  }
  return centers;
}

function gray(rgb, i) {
  const p = i * 3;
  return (rgb[p] * 0.299 + rgb[p + 1] * 0.587 + rgb[p + 2] * 0.114) | 0;
}

function otsuThreshold(rgb, opaque, w, h) {
  const hist = new Uint32Array(256);
  let total = 0;
  const n = w * h;
  for (let i = 0; i < n; i++) {
    if (!opaque[i]) continue;
    hist[gray(rgb, i)]++;
    total++;
  }
  if (!total) return 128;
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0;
  let wB = 0;
  let max = 0;
  let thr = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) ** 2;
    if (between > max) {
      max = between;
      thr = t;
    }
  }
  return thr;
}

function quantizeBw(rgb, opaque, w, h, threshold, invert) {
  const n = w * h;
  const labels = new Int32Array(n).fill(-1);
  const palette = new Uint8Array(6);
  palette[0] = 255;
  palette[1] = 255;
  palette[2] = 255;
  palette[3] = 0;
  palette[4] = 0;
  palette[5] = 0;
  for (let i = 0; i < n; i++) {
    if (!opaque[i]) continue;
    let dark = gray(rgb, i) < threshold;
    if (invert) dark = !dark;
    labels[i] = dark ? 1 : 0;
  }
  return { labels, palette };
}

function countLabels(labels) {
  const m = new Map();
  for (let i = 0; i < labels.length; i++) {
    const v = labels[i];
    if (v < 0) continue;
    m.set(v, (m.get(v) || 0) + 1);
  }
  return m;
}

function hasHoles(arr, val) {
  for (let i = 0; i < arr.length; i++) if (arr[i] === val) return true;
  return false;
}

function removeSpecks(labels, w, h, minArea) {
  if (minArea <= 1) return labels;
  const out = Int32Array.from(labels);
  const uniq = new Set();
  for (const v of labels) if (v >= 0) uniq.add(v);
  for (const lab of uniq) {
    const visited = new Uint8Array(labels.length);
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] !== lab || visited[i]) continue;
      const stack = [i];
      const cells = [];
      visited[i] = 1;
      while (stack.length) {
        const ci = stack.pop();
        cells.push(ci);
        const x = ci % w;
        const y = (ci / w) | 0;
        for (const [nx, ny] of neighbors4(x, y, w, h)) {
          const ni = ny * w + nx;
          if (labels[ni] === lab && !visited[ni]) {
            visited[ni] = 1;
            stack.push(ni);
          }
        }
      }
      if (cells.length < minArea) for (const ci of cells) out[ci] = -2;
    }
  }
  if (!hasHoles(out, -2)) return out;
  let filled = Int32Array.from(out);
  const steps = Math.floor(Math.sqrt(minArea)) + 3;
  for (let s = 0; s < steps; s++) {
    if (!hasHoles(filled, -2)) break;
    const next = Int32Array.from(filled);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (filled[i] !== -2) continue;
        const nbr = neighbors4(x, y, w, h)
          .map(([nx, ny]) => filled[ny * w + nx])
          .find(v => v >= 0);
        if (nbr !== undefined) next[i] = nbr;
      }
    }
    filled = next;
  }
  for (let i = 0; i < filled.length; i++) if (filled[i] === -2) filled[i] = labels[i];
  return filled;
}

function neighbors4(x, y, w, h) {
  const n = [];
  if (x > 0) n.push([x - 1, y]);
  if (x + 1 < w) n.push([x + 1, y]);
  if (y > 0) n.push([x, y - 1]);
  if (y + 1 < h) n.push([x, y + 1]);
  return n;
}

function traceMask(mask, w, h, opt) {
  const pw = w + 2;
  const ph = h + 2;
  const pad = new Uint8Array(pw * ph);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) pad[(y + 1) * pw + (x + 1)] = 1;
    }
  }
  const contours = findContours(pad, pw, ph);
  let d = "";
  for (const c of contours) {
    if (Math.abs(polyArea(c)) < opt.minArea) continue;
    let pts = c;
    if (opt.epsilon > 0) pts = rdp(pts, opt.epsilon);
    if (pts.length < 3) continue;
    pts = pts.map(([x, y]) => [(x - 1 + 0.5) / opt.scale, (y - 1 + 0.5) / opt.scale]);
    const seg = contourToPath(pts, opt.smooth, opt.precision, opt.corner);
    if (seg) d += seg;
  }
  return d;
}

function polyArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    a += x1 * y2 - x2 * y1;
  }
  return a / 2;
}

function findContours(grid, pw, ph) {
  const contours = [];
  const at = (x, y) => x >= 0 && x < pw && y >= 0 && y < ph && grid[y * pw + x] !== 0;
  const dirs = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const used = new Uint8Array(pw * ph);

  const moore = (sx, sy) => {
    const path = [];
    let x = sx;
    let y = sy;
    let back = 4;
    let guard = 0;
    do {
      const ci = y * pw + x;
      path.push([x, y]);
      used[ci] = 1;
      let found = false;
      for (let k = 0; k < 8; k++) {
        const d = (back + k) % 8;
        const nx = x + dirs[d][0];
        const ny = y + dirs[d][1];
        if (at(nx, ny)) {
          x = nx;
          y = ny;
          back = (d + 4) % 8;
          found = true;
          break;
        }
      }
      if (!found) break;
      guard++;
    } while ((x !== sx || y !== sy) && guard < pw * ph * 4);
    return path.length >= 3 ? path : null;
  };

  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      if (!at(x, y) || used[y * pw + x]) continue;
      if (x > 0 && at(x - 1, y)) continue;
      const path = moore(x, y);
      if (path) contours.push(path);
    }
  }
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      if (!at(x, y) || used[y * pw + x]) continue;
      const path = moore(x, y);
      if (path) contours.push(path);
    }
  }
  return contours;
}

function rdp(points, epsilon) {
  if (points.length <= 2) return points;
  const sqE = epsilon * epsilon;
  const keep = new Uint8Array(points.length);
  keep[0] = keep[points.length - 1] = 1;
  const stack = [[0, points.length - 1]];
  while (stack.length) {
    const [start, end] = stack.pop();
    let maxD = 0;
    let idx = 0;
    const [x1, y1] = points[start];
    const [x2, y2] = points[end];
    for (let i = start + 1; i < end; i++) {
      const d = segDist2(points[i], x1, y1, x2, y2);
      if (d > maxD) {
        maxD = d;
        idx = i;
      }
    }
    if (maxD > sqE) {
      keep[idx] = 1;
      stack.push([start, idx], [idx, end]);
    }
  }
  return points.filter((_, i) => keep[i]);
}

function segDist2(p, x1, y1, x2, y2) {
  let dx = x2 - x1;
  let dy = y2 - y1;
  if (dx === 0 && dy === 0) {
    dx = p[0] - x1;
    dy = p[1] - y1;
    return dx * dx + dy * dy;
  }
  const t = Math.max(0, Math.min(1, ((p[0] - x1) * dx + (p[1] - y1) * dy) / (dx * dx + dy * dy)));
  const px = x1 + t * dx;
  const py = y1 + t * dy;
  dx = p[0] - px;
  dy = p[1] - py;
  return dx * dx + dy * dy;
}

function fmt(v, p) {
  let s = v.toFixed(p).replace(/\.?0+$/, "");
  if (s === "-0") s = "0";
  return s || "0";
}

function contourToPath(pts, smooth, p, cornerDeg) {
  const n = pts.length;
  if (n < 3) return "";
  const f = (x, y) => `${fmt(x, p)} ${fmt(y, p)}`;
  if (!smooth || n < 4) {
    return "M" + pts.map(([x, y]) => f(x, y)).join(" L") + "Z";
  }
  const mids = pts.map((pt, i) => [(pt[0] + pts[(i + 1) % n][0]) / 2, (pt[1] + pts[(i + 1) % n][1]) / 2]);
  const cornerCos = Math.cos((cornerDeg * Math.PI) / 180);
  const parts = [`M${f(mids[n - 1][0], mids[n - 1][1])}`];
  for (let i = 0; i < n; i++) {
    const prev = pts[(i + n - 1) % n];
    const cur = pts[i];
    const next = pts[(i + 1) % n];
    const vIn = [cur[0] - prev[0], cur[1] - prev[1]];
    const vOut = [next[0] - cur[0], next[1] - cur[1]];
    const ln = Math.hypot(vIn[0], vIn[1]) * Math.hypot(vOut[0], vOut[1]) + 1e-9;
    const cos = (vIn[0] * vOut[0] + vIn[1] * vOut[1]) / ln;
    if (cos < cornerCos) parts.push(`L${f(cur[0], cur[1])}L${f(mids[i][0], mids[i][1])}`);
    else parts.push(`Q${f(cur[0], cur[1])} ${f(mids[i][0], mids[i][1])}`);
  }
  return parts.join("") + "Z";
}