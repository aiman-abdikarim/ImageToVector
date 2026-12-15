/**
 * vtracer в браузере (@pixagram/vtracer, WASM) — те же настройки, что у локального бэкенда.
 */
import { trace } from "./vendor/vtracer-inline.js";

function otsuGray(data, w, h) {
  const hist = new Uint32Array(256);
  let total = 0;
  for (let i = 0; i < w * h; i++) {
    const a = data[i * 4 + 3];
    if (a < 128) continue;
    const g = (data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114) | 0;
    hist[g]++;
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

async function pixelsFromBlob(blob, opt) {
  const bmp = await createImageBitmap(blob);
  const w0 = bmp.width;
  const h0 = bmp.height;
  const scale = Math.max(0.1, Math.min(4, +opt.scale || 1));
  const w = Math.max(1, Math.round(w0 * scale));
  const h = Math.max(1, Math.round(h0 * scale));
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const blur = Math.max(0, Math.min(15, +opt.blur || 0));
  if (blur > 0) ctx.filter = `blur(${blur}px)`;
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  let img = ctx.getImageData(0, 0, w, h);
  const bw = opt.mode === "bw";
  if (bw && !+opt.adaptive) {
    const thr = opt.threshold === "auto" || opt.threshold === "" ? otsuGray(img.data, w, h) : +opt.threshold;
    const d = img.data;
    for (let i = 0; i < w * h; i++) {
      const p = i * 4;
      let g = (d[p] * 0.299 + d[p + 1] * 0.587 + d[p + 2] * 0.114) | 0;
      if (+opt.invert) g = 255 - g;
      const v = g < thr ? 0 : 255;
      d[p] = d[p + 1] = d[p + 2] = v;
    }
  } else if (bw && +opt.invert) {
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255 - d[i];
      d[i + 1] = 255 - d[i + 1];
      d[i + 2] = 255 - d[i + 2];
    }
  }
  return { image: img, w0, h0, w, h };
}

function optionsFromUi(opt) {
  const bw = opt.mode === "bw";
  const colors = +opt.colors || 0;
  const clustering = bw
    ? "binary"
    : opt.clustering === "watershed"
      ? "watershed"
      : "color";
  const curve = opt.curve === "pixel" ? "pixel" : opt.curve;
  return {
    clustering,
    hierarchical: opt.hierarchical || "stacked",
    mode: curve || "spline",
    filterSpeckle: Math.round((+opt.speckle || 4) * (+opt.scale || 1)),
    colorPrecision: +opt.color_precision || 6,
    layerDifference: +opt.layer_difference || 16,
    cornerThreshold: +opt.corner || 60,
    lengthThreshold: +opt.length_threshold || 4,
    spliceThreshold: +opt.splice_threshold || 45,
    simplify: (+opt.simplify || 0) * (+opt.scale || 1) || 0,
    maxColors: colors > 0 && !bw ? colors : 0,
    adaptive: bw && !!+opt.adaptive,
    watershedDetail: +opt.watershed_detail || 128,
    pathPrecision: 2,
    alpha: "auto",
    alphaThreshold: 128,
    xmlHeader: false,
  };
}

function fitSvg(svg, w0, h0, w, h) {
  const root =
    `<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="${w0}" height="${h0}" ` +
    `viewBox="0 0 ${w} ${h}">`;
  return svg.replace(/<svg\b[^>]*>/, root);
}

/** Параметры встроенного движка → ближайшие аналоги vtracer (для GitHub Pages). */
export function mapBuiltinUiOptions(opt) {
  const area = Math.max(0, +opt.min_area || 4);
  return {
    ...opt,
    speckle: Math.max(1, Math.round(Math.sqrt(area))),
    simplify: +opt.epsilon || 0,
    curve: +opt.smooth ? "spline" : "polygon",
    clustering: opt.mode === "bw" ? "binary" : "color",
    hierarchical: "stacked",
    color_precision: 6,
    layer_difference: 16,
    length_threshold: 4,
    splice_threshold: 45,
    adaptive: 0,
  };
}

/** @param {Blob} blob @param {object} opt — поля с UI */
export async function vectorizeVtracerBlob(blob, opt) {
  const t0 = performance.now();
  const { image, w0, h0, w, h } = await pixelsFromBlob(blob, opt);
  let svg = await trace(image, optionsFromUi(opt));
  svg = fitSvg(svg, w0, h0, w, h);
  const paths = (svg.match(/<path\b/g) || []).length;
  return {
    svg,
    paths,
    ms: Math.round(performance.now() - t0),
    bytes: new TextEncoder().encode(svg).length,
  };
}