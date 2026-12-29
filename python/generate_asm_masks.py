# generate_asm_masks.py
# Python 3.10+
#
# Generates the 5 masks/fields we discussed for a 256x256 Angular Spectrum Method simulation:
#   1) Spiral phase mask + circular aperture (complex field, saved as .npy + preview PNGs)
#   2) Fresnel zone plate (binary amplitude mask PNG)
#   3) Sierpinski triangle (binary amplitude mask PNG)
#   4) Hexagon aperture with small defects/notches (binary amplitude mask PNG)
#   5) Radial spoke wheel / sunburst (binary amplitude mask PNG)
#
# Dependencies:
#   pip install numpy pillow
#
# Notes:
# - Binary masks are saved as 0/255 PNGs.
# - Spiral phase mask is saved as a complex64 .npy field (ASM-ready), plus amplitude/phase previews.
# - If your ASM expects the aperture centered with FFT conventions, you may still need fftshift/ifftshift.

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw


# -----------------------------
# Utilities
# -----------------------------

def _grid(n: int, center: Optional[tuple[float, float]] = None):
    if center is None:
        cx = (n - 1) / 2.0
        cy = (n - 1) / 2.0
    else:
        cx, cy = center
    y, x = np.indices((n, n), dtype=np.float64)
    x = x - cx
    y = y - cy
    return x, y


def save_binary_png(mask: np.ndarray, out_path: str | Path):
    """
    mask: bool or numeric array. Nonzero => white, zero => black.
    """
    arr = (mask > 0).astype(np.uint8) * 255
    Image.fromarray(arr, mode="L").save(out_path)


def save_grayscale_png(arr: np.ndarray, out_path: str | Path):
    """
    arr: float array; auto-normalized to [0,255].
    """
    arr = np.asarray(arr, dtype=np.float64)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx <= mn:
        out = np.zeros_like(arr, dtype=np.uint8)
    else:
        out = np.clip((arr - mn) / (mx - mn), 0, 1)
        out = (255.0 * out).astype(np.uint8)
    Image.fromarray(out, mode="L").save(out_path)


def save_phase_preview_png(field: np.ndarray, out_path: str | Path):
    """
    Visualize phase in [0, 2pi) as grayscale.
    """
    phase = np.angle(field)
    phase01 = (phase + np.pi) / (2 * np.pi)  # [-pi, pi] -> [0,1]
    phase_u8 = (np.clip(phase01, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(phase_u8, mode="L").save(out_path)


def save_amplitude_preview_png(field: np.ndarray, out_path: str | Path):
    amp = np.abs(field)
    save_grayscale_png(amp, out_path)


# -----------------------------
# 1) Spiral phase mask + circular aperture
# -----------------------------

def spiral_phase_mask(
    n: int = 256,
    radius: float = 96.0,
    topological_charge: int = 1,
    phase_offset: float = 0.0,
    center: Optional[tuple[float, float]] = None,
    binary_aperture: bool = True,
    soft_edge_px: float = 0.0,
) -> np.ndarray:
    """
    Returns complex field:
        U(x,y) = A(x,y) * exp(i * (l * theta + phase_offset))

    Parameters:
    - n: image size (n x n)
    - radius: circular aperture radius in pixels
    - topological_charge: l in exp(i*l*theta)
    - phase_offset: extra constant phase in radians
    - binary_aperture: if True, hard disk aperture
    - soft_edge_px: if >0 and binary_aperture=False, smooth radial rolloff width in pixels
    """
    x, y = _grid(n, center=center)
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)

    if binary_aperture:
        amp = (r <= radius).astype(np.float64)
    else:
        # smooth aperture edge (raised cosine-like transition)
        if soft_edge_px <= 0:
            soft_edge_px = 4.0
        amp = np.ones((n, n), dtype=np.float64)
        amp[r >= radius] = 0.0
        band = (r > (radius - soft_edge_px)) & (r < radius)
        t = (radius - r[band]) / soft_edge_px  # 0..1
        amp[band] = 0.5 - 0.5 * np.cos(np.pi * t)

    phase = topological_charge * theta + phase_offset
    field = amp * np.exp(1j * phase)
    return field.astype(np.complex64)


# -----------------------------
# 2) Fresnel zone plate (binary amplitude)
# -----------------------------

def fresnel_zone_plate(
    n: int = 256,
    wavelength_px: float = 2.0,
    focal_length_px: float = 120.0,
    radius: Optional[float] = 110.0,
    center: Optional[tuple[float, float]] = None,
    invert: bool = False,
    phase_style: bool = False,
):
    """
    Binary amplitude Fresnel zone plate (or 0/pi phase plate if phase_style=True).

    Uses zone rule based on:
        m = floor(r^2 / (lambda_px * f_px))
    alternating zones by parity of m.

    Parameters:
    - wavelength_px, focal_length_px: arbitrary pixel-domain design params.
      Only product lambda_px * focal_length_px strongly controls zone density.
    - radius: optional outer circular clip.
    - invert: swap transparent/opaque parity
    - phase_style: if True, returns int array {0,1} indicating 0/pi phase zones
                   (still can be saved as binary image for preview)
    """
    x, y = _grid(n, center=center)
    r2 = x * x + y * y

    denom = wavelength_px * focal_length_px
    if denom <= 0:
        raise ValueError("wavelength_px * focal_length_px must be > 0")

    zone_index = np.floor(r2 / denom).astype(np.int32)
    mask = (zone_index % 2 == 0)

    if invert:
        mask = ~mask

    if radius is not None:
        r = np.sqrt(r2)
        mask &= (r <= radius)

    if phase_style:
        # 0 and 1 represent phase zones {0, pi}
        return mask.astype(np.uint8)
    return mask.astype(np.uint8)


# -----------------------------
# 3) Sierpinski triangle (binary amplitude)
# -----------------------------

@dataclass
class Tri:
    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]


def _mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


def _draw_sierpinski_recursive(
    draw: ImageDraw.ImageDraw,
    tri: Tri,
    depth: int,
    fill_value: int = 255,
):
    if depth <= 0:
        draw.polygon([tri.p0, tri.p1, tri.p2], fill=fill_value)
        return

    m01 = _mid(tri.p0, tri.p1)
    m12 = _mid(tri.p1, tri.p2)
    m20 = _mid(tri.p2, tri.p0)

    _draw_sierpinski_recursive(draw, Tri(tri.p0, m01, m20), depth - 1, fill_value)
    _draw_sierpinski_recursive(draw, Tri(m01, tri.p1, m12), depth - 1, fill_value)
    _draw_sierpinski_recursive(draw, Tri(m20, m12, tri.p2), depth - 1, fill_value)


def sierpinski_triangle(
    n: int = 256,
    depth: int = 6,
    margin: int = 8,
    invert: bool = False,
    rotate_180: bool = False,
) -> np.ndarray:
    """
    Filled Sierpinski triangle rasterized recursively.

    Parameters:
    - depth: recursion depth (5-7 is good for 256)
    - margin: padding from image border
    - invert: black/white invert
    - rotate_180: flip orientation
    """
    bg = 255 if invert else 0
    fg = 0 if invert else 255

    img = Image.new("L", (n, n), color=bg)
    draw = ImageDraw.Draw(img)

    if not rotate_180:
        p0 = (n / 2, margin)              # top
        p1 = (margin, n - margin)         # bottom-left
        p2 = (n - margin, n - margin)     # bottom-right
    else:
        p0 = (margin, margin)
        p1 = (n - margin, margin)
        p2 = (n / 2, n - margin)

    _draw_sierpinski_recursive(draw, Tri(p0, p1, p2), depth, fill_value=fg)
    return np.array(img, dtype=np.uint8) > 0


# -----------------------------
# 4) Hexagon aperture with small defects/notches (binary amplitude)
# -----------------------------

def _regular_polygon_vertices(
    n_sides: int,
    radius: float,
    center: tuple[float, float],
    rotation_deg: float = 0.0,
):
    cx, cy = center
    rot = math.radians(rotation_deg)
    verts = []
    for k in range(n_sides):
        a = rot + 2 * math.pi * k / n_sides
        x = cx + radius * math.cos(a)
        y = cy + radius * math.sin(a)
        verts.append((x, y))
    return verts


def _sample_point_on_edge(a, b, t: float):
    return (a[0] * (1 - t) + b[0] * t, a[1] * (1 - t) + b[1] * t)


def hexagon_with_defects(
    n: int = 256,
    radius: float = 92.0,
    rotation_deg: float = 0.0,
    defect_count: int = 3,
    defect_radius: float = 8.0,
    defect_inset: float = 4.0,
    seed: int = 0,
    center: Optional[tuple[float, float]] = None,
    invert: bool = False,
) -> np.ndarray:
    """
    Filled hexagon with circular notch defects carved along edges.

    Parameters:
    - defect_count: number of notches
    - defect_radius: size of each notch (pixels)
    - defect_inset: how far notch center is shifted outward from edge midpoint
      (positive usually makes visible edge notches)
    - seed: deterministic randomness
    """
    if center is None:
        center = ((n - 1) / 2.0, (n - 1) / 2.0)

    bg = 255 if invert else 0
    fg = 0 if invert else 255

    img = Image.new("L", (n, n), color=bg)
    draw = ImageDraw.Draw(img)

    verts = _regular_polygon_vertices(
        n_sides=6,
        radius=radius,
        center=center,
        rotation_deg=rotation_deg,
    )
    draw.polygon(verts, fill=fg)

    rng = np.random.default_rng(seed)

    # Carve circular notches near random edges
    cx, cy = center
    for _ in range(defect_count):
        edge_idx = int(rng.integers(0, 6))
        a = verts[edge_idx]
        b = verts[(edge_idx + 1) % 6]

        # avoid vertices; place notch somewhere along edge
        t = float(rng.uniform(0.2, 0.8))
        px, py = _sample_point_on_edge(a, b, t)

        # outward normal (approx): from center to edge point
        vx = px - cx
        vy = py - cy
        norm = math.hypot(vx, vy) + 1e-12
        nx = vx / norm
        ny = vy / norm

        notch_cx = px + defect_inset * nx
        notch_cy = py + defect_inset * ny

        x0 = notch_cx - defect_radius
        y0 = notch_cy - defect_radius
        x1 = notch_cx + defect_radius
        y1 = notch_cy + defect_radius

        draw.ellipse([x0, y0, x1, y1], fill=bg)

    return np.array(img, dtype=np.uint8) > 0


# -----------------------------
# 5) Radial spoke wheel / sunburst (binary amplitude)
# -----------------------------

def radial_spoke_wheel(
    n: int = 256,
    spokes: int = 24,
    duty_cycle: float = 0.5,
    inner_radius: float = 0.0,
    outer_radius: float = 110.0,
    rotation_deg: float = 0.0,
    center: Optional[tuple[float, float]] = None,
    invert: bool = False,
) -> np.ndarray:
    """
    Alternating transparent/opaque angular wedges in an annulus.

    Parameters:
    - spokes: number of bright spokes
    - duty_cycle: fraction (0,1] of each angular period that is "on"
    - inner_radius: central hole radius
    - outer_radius: outer clip radius
    - rotation_deg: rotate wheel
    """
    if spokes <= 0:
        raise ValueError("spokes must be > 0")
    if not (0.0 < duty_cycle <= 1.0):
        raise ValueError("duty_cycle must be in (0, 1]")

    x, y = _grid(n, center=center)
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x) + math.radians(rotation_deg)

    # Map theta into [0, 2pi)
    theta = np.mod(theta, 2 * np.pi)

    period = 2 * np.pi / spokes
    phase = np.mod(theta, period)
    angular_on = phase < (duty_cycle * period)

    radial_on = (r >= inner_radius) & (r <= outer_radius)
    mask = angular_on & radial_on

    if invert:
        mask = ~mask

    return mask


# -----------------------------
# CLI
# -----------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Generate 256x256 ASM masks/fields.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # spiral
    s = sub.add_parser("spiral", help="Spiral phase mask + circular aperture (complex field)")
    s.add_argument("--n", type=int, default=256)
    s.add_argument("--radius", type=float, default=96.0)
    s.add_argument("--charge", type=int, default=2, help="topological charge l")
    s.add_argument("--phase-offset", type=float, default=0.0)
    s.add_argument("--soft-aperture", action="store_true")
    s.add_argument("--soft-edge-px", type=float, default=4.0)
    s.add_argument("--out", type=str, default="spiral_field.npy")
    s.add_argument("--amp-preview", type=str, default="spiral_amp.png")
    s.add_argument("--phase-preview", type=str, default="spiral_phase.png")

    # zone plate
    z = sub.add_parser("zoneplate", help="Fresnel zone plate (binary)")
    z.add_argument("--n", type=int, default=256)
    z.add_argument("--wavelength-px", type=float, default=2.0)
    z.add_argument("--focal-length-px", type=float, default=120.0)
    z.add_argument("--radius", type=float, default=110.0)
    z.add_argument("--invert", action="store_true")
    z.add_argument("--out", type=str, default="zoneplate.png")

    # sierpinski
    t = sub.add_parser("sierpinski", help="Sierpinski triangle (binary)")
    t.add_argument("--n", type=int, default=256)
    t.add_argument("--depth", type=int, default=6)
    t.add_argument("--margin", type=int, default=8)
    t.add_argument("--invert", action="store_true")
    t.add_argument("--rotate-180", action="store_true")
    t.add_argument("--out", type=str, default="sierpinski.png")

    # hexagon
    h = sub.add_parser("hexagon", help="Hexagon aperture with notch defects (binary)")
    h.add_argument("--n", type=int, default=256)
    h.add_argument("--radius", type=float, default=92.0)
    h.add_argument("--rotation-deg", type=float, default=0.0)
    h.add_argument("--defect-count", type=int, default=4)
    h.add_argument("--defect-radius", type=float, default=8.0)
    h.add_argument("--defect-inset", type=float, default=4.0)
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--invert", action="store_true")
    h.add_argument("--out", type=str, default="hexagon_defects.png")

    # spokes
    w = sub.add_parser("spokes", help="Radial spoke wheel / sunburst (binary)")
    w.add_argument("--n", type=int, default=256)
    w.add_argument("--spokes", type=int, default=24)
    w.add_argument("--duty-cycle", type=float, default=0.5)
    w.add_argument("--inner-radius", type=float, default=0.0)
    w.add_argument("--outer-radius", type=float, default=110.0)
    w.add_argument("--rotation-deg", type=float, default=0.0)
    w.add_argument("--invert", action="store_true")
    w.add_argument("--out", type=str, default="spokes.png")

    # batch demo
    b = sub.add_parser("batch-demo", help="Generate a demo set of all five")
    b.add_argument("--n", type=int, default=256)
    b.add_argument("--outdir", type=str, default="asm_masks_demo")

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "spiral":
        field = spiral_phase_mask(
            n=args.n,
            radius=args.radius,
            topological_charge=args.charge,
            phase_offset=args.phase_offset,
            binary_aperture=(not args.soft_aperture),
            soft_edge_px=args.soft_edge_px,
        )
        np.save(args.out, field.astype(np.complex64))
        save_amplitude_preview_png(field, args.amp_preview)
        save_phase_preview_png(field, args.phase_preview)
        print(f"Saved complex field: {args.out}")
        print(f"Saved amplitude preview: {args.amp_preview}")
        print(f"Saved phase preview: {args.phase_preview}")
        return

    if args.cmd == "zoneplate":
        mask = fresnel_zone_plate(
            n=args.n,
            wavelength_px=args.wavelength_px,
            focal_length_px=args.focal_length_px,
            radius=args.radius,
            invert=args.invert,
        )
        save_binary_png(mask, args.out)
        print(f"Saved: {args.out}")
        return

    if args.cmd == "sierpinski":
        mask = sierpinski_triangle(
            n=args.n,
            depth=args.depth,
            margin=args.margin,
            invert=args.invert,
            rotate_180=args.rotate_180,
        )
        save_binary_png(mask, args.out)
        print(f"Saved: {args.out}")
        return

    if args.cmd == "hexagon":
        mask = hexagon_with_defects(
            n=args.n,
            radius=args.radius,
            rotation_deg=args.rotation_deg,
            defect_count=args.defect_count,
            defect_radius=args.defect_radius,
            defect_inset=args.defect_inset,
            seed=args.seed,
            invert=args.invert,
        )
        save_binary_png(mask, args.out)
        print(f"Saved: {args.out}")
        return

    if args.cmd == "spokes":
        mask = radial_spoke_wheel(
            n=args.n,
            spokes=args.spokes,
            duty_cycle=args.duty_cycle,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius,
            rotation_deg=args.rotation_deg,
            invert=args.invert,
        )
        save_binary_png(mask, args.out)
        print(f"Saved: {args.out}")
        return

    if args.cmd == "batch-demo":
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        n = args.n

        # 1) spiral phase mask (complex)
        field = spiral_phase_mask(n=n, radius=96, topological_charge=2)
        np.save(outdir / "spiral_field_l2.npy", field)
        save_amplitude_preview_png(field, outdir / "spiral_amp_l2.png")
        save_phase_preview_png(field, outdir / "spiral_phase_l2.png")

        # 2) zone plate
        save_binary_png(
            fresnel_zone_plate(n=n, wavelength_px=2.0, focal_length_px=120.0, radius=110),
            outdir / "zoneplate.png",
        )

        # 3) Sierpinski
        save_binary_png(
            sierpinski_triangle(n=n, depth=6, margin=8),
            outdir / "sierpinski_d6.png",
        )

        # 4) hexagon with defects
        save_binary_png(
            hexagon_with_defects(n=n, radius=92, defect_count=4, defect_radius=8, defect_inset=4, seed=1),
            outdir / "hexagon_defects.png",
        )

        # 5) spoke wheel
        save_binary_png(
            radial_spoke_wheel(n=n, spokes=24, duty_cycle=0.5, inner_radius=0, outer_radius=110),
            outdir / "spokes_24.png",
        )

        print(f"Saved demo set to: {outdir}")
        return


if __name__ == "__main__":
    main()
