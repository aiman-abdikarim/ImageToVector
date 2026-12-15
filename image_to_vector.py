#!/usr/bin/env python3
"""
image_to_vector — конвертер растровых изображений (PNG/JPG/BMP/WebP...) в SVG.

Алгоритм:
  1. (опц.) шумоподавление — bilateral / median фильтр;
  2. квантование цветов k-means до N цветов (режим color)
     или бинаризация по порогу/Otsu (режим bw);
  3. для каждого цвета строится маска; маски укладываются «стопкой»
     (каждый слой включает пиксели всех слоёв выше), поэтому между
     соседними областями не остаётся щелей;
  4. контуры масок ищутся через cv2.findContours, упрощаются
     алгоритмом Рамера–Дугласа–Пекера и (опц.) сглаживаются
     квадратичными кривыми Безье;
  5. всё собирается в SVG с fill-rule="evenodd" (дыры поддерживаются).

Примеры:
  python image_to_vector.py photo.jpg                     # -> photo.svg, 16 цветов
  python image_to_vector.py logo.png -c 6 -o logo.svg
  python image_to_vector.py scan.png --mode bw --threshold 140
  python image_to_vector.py pic.png -c 32 --blur 5 --epsilon 0.8 --min-area 8
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Options:
    engine: str = "vtracer"      # vtracer | builtin
    mode: str = "color"          # color | bw
    colors: int | None = None    # число цветов (builtin: по умолч. 16; vtracer: None = без лимита)
    threshold: int | None = None  # порог для bw (None = Otsu)
    invert: bool = False         # bw: инвертировать
    blur: int = 0                # сила шумоподавления (0 = выкл)
    epsilon: float = 1.0         # точность упрощения контура, px
    min_area: float = 4.0        # отбрасывать пятна меньше, px^2
    smooth: bool = True          # сглаживать кривыми Безье
    corner: float = 50.0         # поворот (град.), после которого вершина — острый угол
    scale: float = 1.0           # предварительное масштабирование
    alpha_threshold: int = 128   # пиксели с alpha ниже — прозрачные
    background: bool = True      # рисовать самый частый цвет фоновым rect
    precision: int = 2           # знаков после запятой в координатах
    # --- только vtracer ---
    vt_clustering: str = "color-cluster"  # color-cluster | watershed
    vt_hierarchical: str = "stacked"      # stacked (слои стопкой) | cutout (мозаика без наложений)
    vt_curve: str = "spline"              # spline | polygon | pixel
    vt_speckle: int = 4                   # убрать пятна меньше N px (по стороне)
    vt_color_precision: int = 6           # бит на канал при кластеризации (1..8)
    vt_layer_difference: int = 16         # мин. разница цвета между слоями (градиенты)
    vt_length_threshold: float = 4.0      # мин. длина сегмента (3.5..10)
    vt_splice_threshold: int = 45         # угол, при котором сплайн разбивается
    vt_simplify: float = 0.0              # упрощение кривых, px (0 = выкл)
    vt_optimize: int = 1                  # 0 | 1 | 2 — оптимизация путей
    vt_adaptive: bool = False             # bw: адаптивный порог (неравномерное освещение)
    vt_watershed_detail: int = 128        # watershed: детализация


# --------------------------------------------------------------------------- #
# Загрузка и подготовка
# --------------------------------------------------------------------------- #
def load_image(src: Path | bytes) -> tuple[np.ndarray, np.ndarray]:
    """src — путь или байты файла. Возвращает (BGR uint8 HxWx3, альфа uint8 HxW)."""
    if isinstance(src, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Не удалось прочитать изображение" + ("" if isinstance(src, (bytes, bytearray)) else f": {src}"))
    if img.dtype != np.uint8:  # 16-битные PNG и т.п.
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, img.max()))
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = np.full(img.shape, 255, np.uint8)
    elif img.shape[2] == 4:
        bgr, alpha = img[:, :, :3].copy(), img[:, :, 3]
    else:
        bgr = img[:, :, :3]
        alpha = np.full(img.shape[:2], 255, np.uint8)
    return bgr, alpha


def preprocess(bgr: np.ndarray, alpha: np.ndarray, opt: Options):
    if opt.scale != 1.0:
        interp = cv2.INTER_CUBIC if opt.scale > 1 else cv2.INTER_AREA
        bgr = cv2.resize(bgr, None, fx=opt.scale, fy=opt.scale, interpolation=interp)
        alpha = cv2.resize(alpha, None, fx=opt.scale, fy=opt.scale, interpolation=cv2.INTER_LINEAR)
    if opt.blur > 0:
        k = opt.blur | 1  # нечётный
        bgr = cv2.bilateralFilter(bgr, k, 20 + opt.blur * 8, k)
        bgr = cv2.medianBlur(bgr, min(k, 5) | 1)
    opaque = alpha >= opt.alpha_threshold
    return bgr, opaque


# --------------------------------------------------------------------------- #
# Квантование
# --------------------------------------------------------------------------- #
def quantize_color(bgr: np.ndarray, opaque: np.ndarray, k: int):
    """k-means в пространстве Lab. Возвращает (labels HxW int, palette Kx3 BGR)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    mask = opaque.reshape(-1)
    pixels = lab[mask]
    if len(pixels) == 0:
        raise ValueError("Изображение полностью прозрачное")

    # Обучаемся на подвыборке — быстро даже для больших картинок.
    rng = np.random.default_rng(0)
    sample = pixels if len(pixels) <= 200_000 else pixels[rng.choice(len(pixels), 200_000, replace=False)]
    k = max(1, min(k, len(np.unique(sample.astype(np.uint8), axis=0))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    # Назначаем каждому пикселю ближайший центр (порциями — экономим память).
    labels_flat = np.full(lab.shape[0], -1, np.int32)
    idx = np.flatnonzero(mask)
    for s in range(0, len(idx), 500_000):
        chunk = lab[idx[s:s + 500_000]]
        d = ((chunk[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels_flat[idx[s:s + 500_000]] = d.argmin(1)

    palette = cv2.cvtColor(np.clip(centers, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    return labels_flat.reshape(bgr.shape[:2]), palette


def quantize_bw(bgr: np.ndarray, opaque: np.ndarray, threshold: int | None, invert: bool):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if threshold is None:
        threshold, _ = cv2.threshold(gray[opaque] if opaque.any() else gray, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray < threshold
    if invert:
        dark = ~dark
    labels = np.where(dark, 1, 0).astype(np.int32)  # 0 = белый, 1 = чёрный
    labels[~opaque] = -1
    palette = np.array([[255, 255, 255], [0, 0, 0]], np.uint8)
    return labels, palette


# --------------------------------------------------------------------------- #
# Трассировка
# --------------------------------------------------------------------------- #
def _fmt(v: float, p: int) -> str:
    s = f"{v:.{p}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def contour_to_path(pts: np.ndarray, smooth: bool, p: int, corner_deg: float = 50.0) -> str:
    """pts: Nx2. Замкнутый контур -> фрагмент d-атрибута SVG."""
    n = len(pts)
    if n < 3:
        return ""
    f = lambda x, y: f"{_fmt(x, p)} {_fmt(y, p)}"
    if not smooth or n < 4:
        return "M" + " L".join(f(x, y) for x, y in pts) + "Z"
    # Квадратичные Безье через середины рёбер: вершины становятся контрольными точками.
    # Вершины с резким поворотом (> corner_deg) остаются острыми углами.
    mids = (pts + np.roll(pts, -1, axis=0)) / 2.0
    v_in = pts - np.roll(pts, 1, axis=0)
    v_out = np.roll(pts, -1, axis=0) - pts
    cos = (v_in * v_out).sum(1) / (np.linalg.norm(v_in, axis=1) * np.linalg.norm(v_out, axis=1) + 1e-9)
    is_corner = cos < np.cos(np.radians(corner_deg))
    parts = [f"M{f(*mids[-1])}"]
    for i in range(n):
        if is_corner[i]:
            parts.append(f"L{f(*pts[i])}L{f(*mids[i])}")
        else:
            parts.append(f"Q{f(*pts[i])} {f(*mids[i])}")
    return "".join(parts) + "Z"


def trace_mask(mask: np.ndarray, opt: Options) -> str:
    """Бинарная маска -> строка d для <path> (все контуры, включая дыры)."""
    m = mask.astype(np.uint8) * 255
    # Отступ в 1px, чтобы контуры по краю изображения корректно замыкались.
    m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    d = []
    for c in contours:
        if abs(cv2.contourArea(c)) < opt.min_area:
            continue
        approx = cv2.approxPolyDP(c, opt.epsilon, True) if opt.epsilon > 0 else c
        pts = approx.reshape(-1, 2).astype(np.float64) - 1.0  # убираем отступ
        # findContours идёт по центрам пикселей — расширяем на полпикселя наружу.
        pts += 0.5
        seg = contour_to_path(pts / opt.scale, opt.smooth, opt.precision, opt.corner)
        if seg:
            d.append(seg)
    return "".join(d)


def remove_specks(labels: np.ndarray, min_area: float) -> np.ndarray:
    """Мелкие пятна (< min_area) перекрашиваем в цвет соседей (медианой)."""
    if min_area <= 1:
        return labels
    out = labels.copy()
    for lab in np.unique(labels):
        if lab < 0:
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats((labels == lab).astype(np.uint8), connectivity=4)
        small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_area) + 1
        if len(small):
            out[np.isin(cc, small)] = -2  # «дырка», заполним ниже
    holes = out == -2
    if holes.any():
        # Заполняем дырки ближайшим «нормальным» цветом через дилатацию.
        filled = out.copy()
        for _ in range(int(np.sqrt(min_area)) + 3):
            if not (filled == -2).any():
                break
            shifted = [np.roll(filled, s, a) for a in (0, 1) for s in (1, -1)]
            for sh in shifted:
                sel = (filled == -2) & (sh >= 0)
                filled[sel] = sh[sel]
        filled[filled == -2] = labels[filled == -2]
        out = filled
    return out


# --------------------------------------------------------------------------- #
# Сборка SVG
# --------------------------------------------------------------------------- #
def hex_color(bgr) -> str:
    b, g, r = (int(x) for x in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def vectorize(src: Path | bytes, opt: Options) -> str:
    if opt.engine == "vtracer":
        return vectorize_vtracer(src, opt)
    return vectorize_builtin(src, opt)


def vectorize_vtracer(src: Path | bytes, opt: Options) -> str:
    """Трассировка движком vtracer (visioncortex): иерархическая кластеризация + сплайны."""
    import vtracer

    bgr, alpha = load_image(src)
    h0, w0 = bgr.shape[:2]
    bgr, opaque = preprocess(bgr, alpha, opt)  # шумоподавление + масштаб
    h, w = bgr.shape[:2]

    bw = opt.mode == "bw"
    if bw:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if opt.invert:
            gray = 255 - gray
        if not opt.vt_adaptive:
            # Порог считаем сами (Otsu по умолчанию), vtracer получает готовую бинарку.
            thr = opt.threshold
            if thr is None:
                vals = gray[opaque] if opaque.any() else gray.ravel()
                thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            gray = np.where(gray < thr, 0, 255).astype(np.uint8)
        rgb = np.dstack([gray] * 3)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    a = np.where(opaque, 255, 0).astype(np.uint8)
    rgba = np.ascontiguousarray(np.dstack([rgb, a]))

    cfg = vtracer.Config(
        clustering="bw" if bw else opt.vt_clustering,
        hierarchical=opt.vt_hierarchical,
        mode=opt.vt_curve,
        filter_speckle=int(round(opt.vt_speckle * opt.scale)),
        color_precision=int(opt.vt_color_precision),
        layer_difference=int(opt.vt_layer_difference),
        corner_threshold=int(opt.corner),
        length_threshold=float(opt.vt_length_threshold),
        splice_threshold=int(opt.vt_splice_threshold),
        simplify=(opt.vt_simplify * opt.scale) if opt.vt_simplify > 0 else None,
        path_precision=int(opt.precision),
        max_colors=int(opt.colors) if (opt.colors and not bw) else None,
        optimize=int(opt.vt_optimize),
        binary_threshold=128,
        adaptive=bool(bw and opt.vt_adaptive),
        watershed_detail=int(opt.vt_watershed_detail),
    )
    svg = cfg.convert_pixels(rgba.tobytes(), w, h)
    # Корневой тег: исходный размер + viewBox в координатах трассировки (учёт --scale).
    root = (f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{w0}" height="{h0}" '
            f'viewBox="0 0 {w} {h}">')
    svg = re.sub(r"<svg\b[^>]*>", root, svg, count=1)
    return svg if svg.endswith("\n") else svg + "\n"


def vectorize_builtin(src: Path | bytes, opt: Options) -> str:
    bgr, alpha = load_image(src)
    h0, w0 = bgr.shape[:2]
    bgr, opaque = preprocess(bgr, alpha, opt)

    if opt.mode == "bw":
        labels, palette = quantize_bw(bgr, opaque, opt.threshold, opt.invert)
    else:
        labels, palette = quantize_color(bgr, opaque, opt.colors or 16)
    labels = remove_specks(labels, opt.min_area)

    # Порядок слоёв: от самого большого по площади (низ) к самому маленькому (верх).
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = ids[np.argsort(-counts)]

    body = []
    for i, lab in enumerate(order):
        color = hex_color(palette[lab])
        if i == 0 and opt.background and opaque.all():
            body.append(f'<rect width="{w0}" height="{h0}" fill="{color}"/>')
            continue
        # «Стопка»: слой включает свои пиксели + пиксели всех слоёв выше —
        # так верхние слои перекрывают нижние без щелей на стыках.
        stacked = np.isin(labels, order[i:])
        d = trace_mask(stacked, opt)
        if d:
            body.append(f'<path fill="{color}" fill-rule="evenodd" d="{d}"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w0}" height="{h0}" '
        f'viewBox="0 0 {w0} {h0}" shape-rendering="geometricPrecision">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Конвертация растрового изображения в векторный SVG.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="+", type=Path, help="входные файлы (png, jpg, bmp, webp, ...)")
    p.add_argument("-o", "--output", type=Path,
                   help="выходной .svg (для одного файла) или папка (для нескольких)")
    p.add_argument("-E", "--engine", choices=["vtracer", "builtin"], default="vtracer",
                   help="движок трассировки: vtracer (качественнее) или встроенный")
    p.add_argument("-m", "--mode", choices=["color", "bw"], default="color", help="цветной или ч/б режим")
    p.add_argument("-c", "--colors", type=int, default=None,
                   help="количество цветов (builtin: 16 по умолч.; vtracer: без лимита по умолч.)")
    p.add_argument("-t", "--threshold", type=int, default=None, help="порог 0..255 для bw (по умолчанию Otsu)")
    p.add_argument("--invert", action="store_true", help="bw: инвертировать")
    p.add_argument("-b", "--blur", type=int, default=0, help="шумоподавление перед трассировкой (0=выкл, 3..9)")
    p.add_argument("-e", "--epsilon", type=float, default=1.0,
                   help="допуск упрощения контура в px (меньше = точнее, больше = проще)")
    p.add_argument("-a", "--min-area", type=float, default=4.0, help="убрать пятна меньше N px²")
    p.add_argument("-s", "--scale", type=float, default=1.0,
                   help="увеличить картинку перед трассировкой (2..4 даёт более гладкие контуры у мелких изображений)")
    p.add_argument("--corner", type=float, default=50.0,
                   help="угол поворота в градусах, начиная с которого вершина остаётся острой")
    p.add_argument("--no-smooth", action="store_true", help="ломаные вместо кривых Безье")
    p.add_argument("--no-background", action="store_true", help="не заменять основной цвет на фоновый rect")
    p.add_argument("--precision", type=int, default=2, help="знаков после запятой в координатах")
    v = p.add_argument_group("vtracer")
    v.add_argument("--clustering", choices=["color-cluster", "watershed"], default="color-cluster")
    v.add_argument("--layers", choices=["stacked", "cutout"], default="stacked",
                   help="stacked — слои стопкой, cutout — мозаика без наложений")
    v.add_argument("--curve", choices=["spline", "polygon", "pixel"], default="spline", help="тип кривых")
    v.add_argument("--speckle", type=int, default=4, help="убрать пятна меньше N px")
    v.add_argument("--color-precision", type=int, default=6, help="точность цвета, бит на канал (1..8)")
    v.add_argument("--layer-diff", type=int, default=16, help="шаг градиента между слоями (меньше = больше слоёв)")
    v.add_argument("--length", type=float, default=4.0, help="мин. длина сегмента (3.5..10)")
    v.add_argument("--splice", type=int, default=45, help="угол разбиения сплайна")
    v.add_argument("--simplify", type=float, default=0.0, help="упрощение кривых, px (0 = выкл)")
    v.add_argument("--adaptive", action="store_true", help="bw: адаптивный порог")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    opt = Options(
        engine=a.engine, vt_clustering=a.clustering, vt_hierarchical=a.layers, vt_curve=a.curve,
        vt_speckle=a.speckle, vt_color_precision=a.color_precision, vt_layer_difference=a.layer_diff,
        vt_length_threshold=a.length, vt_splice_threshold=a.splice, vt_simplify=a.simplify,
        vt_adaptive=a.adaptive,
        mode=a.mode, colors=a.colors, threshold=a.threshold, invert=a.invert, blur=a.blur,
        epsilon=a.epsilon, min_area=a.min_area, smooth=not a.no_smooth, corner=a.corner, scale=a.scale,
        background=not a.no_background, precision=a.precision,
    )
    multi = len(a.inputs) > 1
    if multi and a.output and a.output.suffix.lower() == ".svg":
        print("Для нескольких файлов -o должен быть папкой", file=sys.stderr)
        return 2

    rc = 0
    for src in a.inputs:
        if multi or (a.output and a.output.is_dir()):
            out_dir = a.output or src.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / (src.stem + ".svg")
        else:
            dst = a.output or src.with_suffix(".svg")
        try:
            svg = vectorize(src, opt)
        except Exception as e:  # noqa: BLE001
            print(f"✗ {src}: {e}", file=sys.stderr)
            rc = 1
            continue
        dst.write_text(svg, encoding="utf-8")
        print(f"✓ {src} -> {dst} ({len(svg) / 1024:.1f} KB)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
