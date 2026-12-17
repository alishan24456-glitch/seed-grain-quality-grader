#!/usr/bin/env python3
"""
Seed / grain quality grader -- colour-class grading of grain or
seed sample zones from one camera view, with a GOOD / CHECK /
REJECT-like grade board.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Sample zones -- configurable rectangles over the grain
      (--zones "A:150,500,520,700;B:..." in the 1280x720 working
      frame; the defaults suit the demo footage: rice pile,
      speckled beans, lentils).
    * Colour classes per zone, from HSV pixels:
          PALE    low saturation, bright   (rice-like / foreign
                                            pale material)
          GOLDEN  warm hue, saturated      (healthy golden grain)
          DARK    very low value           (dark / damaged-like,
                                            shadow, speckles)
          OTHER   everything else
      plus Canny edge density as a kernel-texture proxy (fine
      grain reads higher than coarse grain at the same distance).
    * Grade per zone from the smoothed class shares:
          GOOD         dark < 18% and expected class >= 45%
          CHECK        dark < 30% and expected class >= 30%
          REJECT-like  dark >= 30% or expected class < 30%
      The expected (healthy) class is per zone (--expected
      "A:PALE,B:GOLDEN,C:GOLDEN"): pale rice and golden wheat
      have opposite healthy colours, and foreign material of
      the other colour pulls the expected share down.
      A grade change needs 2 s of persistence. The batch grade
      is the worst zone grade. Live board with per-zone class
      bars, a timestamped event log and an end-of-run summary
      next to the output video.

Honest limits -- read before trusting a grade:
    * This is a COLOUR/SIZE FLAG for a human, not a lab grade.
      It cannot see moisture, internal damage, germination or
      variety, and "dark" includes shadow and natural speckling
      (the demo beans are naturally speckled).
    * Shares are of VISIBLE pixels in the zone: bowl rims,
      scoops and hands inside a zone count too. Place zones on
      grain only, keep the camera fixed, and keep lighting even.
    * Thresholds are starting points for one grain under one
      light -- recalibrate per product (a pale rice and a golden
      wheat have opposite "healthy" colours; the dominant-class
      rule handles both, the dark rule does not change).

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered kernel trays: tray B gains
                dark kernels, tray C gains pale foreign kernels
                -- fed through the SAME HSV class/grade logic,
                judged only from rendered pixels; it never reads
                the simulation's ground truth. Internal logic
                check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python seed_grain_quality_grader.py --source pick
    python seed_grain_quality_grader.py
    python seed_grain_quality_grader.py --source 0
    python seed_grain_quality_grader.py --source grain.mp4 --loop --out demo.mp4
    python seed_grain_quality_grader.py --simulate --duration 40 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
GRADE_COLOURS = {"GOOD": (60, 200, 60), "CHECK": (0, 180, 255),
                 "REJECT-like": (40, 40, 230)}
GRADE_ORDER = {"GOOD": 0, "CHECK": 1, "REJECT-like": 2}
CLASS_COLOURS = {"PALE": (220, 230, 240), "GOLDEN": (40, 180, 230),
                 "DARK": (70, 60, 60), "OTHER": (150, 150, 150)}
# demo footage: A rice pile, B speckled beans, C lentils
DEFAULT_ZONES = "A:80,500,480,705;B:300,270,680,410;C:820,600,1270,710"
DEFAULT_EXPECTED = "A:PALE,B:GOLDEN,C:GOLDEN"


def parse_zones(text):
    zones = {}
    for part in text.split(";"):
        name, coords = part.split(":")
        zones[name.strip()] = tuple(int(v) for v in coords.split(","))
    return zones


def zone_classes(frame, zones):
    """Per-zone (class shares %, edge density %)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 60, 160)
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1].astype(int)
    v = hsv[:, :, 2].astype(int)
    pale = (s < 70) & (v > 170)
    golden = (h >= 8) & (h <= 35) & (s > 70) & (v > 90)
    dark = v < 80
    out = {}
    for name, (x0, y0, x1, y1) in zones.items():
        sl = (slice(y0, y1), slice(x0, x1))
        p = 100.0 * float(pale[sl].mean())
        g = 100.0 * float(golden[sl].mean())
        d = 100.0 * float(dark[sl].mean())
        other = max(0.0, 100.0 - p - g - d)
        edge = 100.0 * float((edges[sl] > 0).mean())
        out[name] = ({"PALE": p, "GOLDEN": g, "DARK": d,
                      "OTHER": other}, edge)
    return out


class ZoneState:
    def __init__(self, expected="GOLDEN"):
        self.expected = expected
        self.ema = None            # smoothed class shares
        self.edge_ema = None
        self.grade = None
        self.pending = None
        self.pending_since = 0.0
        self.time_in_grade = {g: 0.0 for g in GRADE_COLOURS}
        self.max_dark = 0.0

    def raw_grade(self, shares):
        exp = shares[self.expected]
        if shares["DARK"] >= 30 or exp < 30:
            return "REJECT-like"
        if shares["DARK"] < 18 and exp >= 45:
            return "GOOD"
        return "CHECK"

    def update(self, name, signals, t, dt, events):
        shares, edge = signals
        if self.ema is None:
            self.ema = dict(shares)
            self.edge_ema = edge
        else:
            for k in self.ema:
                self.ema[k] = 0.9 * self.ema[k] + 0.1 * shares[k]
            self.edge_ema = 0.9 * self.edge_ema + 0.1 * edge
        self.max_dark = max(self.max_dark, self.ema["DARK"])
        g = self.raw_grade(self.ema)
        if self.grade is None:
            self.grade = g
            events.append((t, f"zone {name} initial grade {g} "
                              f"(pale {self.ema['PALE']:.0f}% golden "
                              f"{self.ema['GOLDEN']:.0f}% dark "
                              f"{self.ema['DARK']:.0f}%)"))
        elif g != self.grade:
            if self.pending != g:
                self.pending, self.pending_since = g, t
            elif t - self.pending_since >= 2.0:
                events.append((t, f"zone {name} {self.grade} -> {g} "
                                  f"(dark {self.ema['DARK']:.0f}%, "
                                  f"pale {self.ema['PALE']:.0f}%, "
                                  f"golden {self.ema['GOLDEN']:.0f}%)"))
                self.grade, self.pending = g, None
        else:
            self.pending = None
        self.time_in_grade[self.grade] += dt


def render_sim(t):
    """Rendered kernel trays; B gains dark kernels, C gains pale
    foreign kernels, then both are cleaned. Pixels only."""
    img = np.full((WORK_H, WORK_W, 3), (88, 90, 94), np.uint8)
    trays = [(80, 500, 480, 705), (300, 270, 680, 410),
             (820, 600, 1270, 710)]

    def ramp(t, t0, t1, a, b):
        if t <= t0:
            return a
        if t >= t1:
            return b
        return a + (b - a) * (t - t0) / (t1 - t0)

    # fraction of kernels swapped to the "bad" colour per tray
    bad = [0.0,
           ramp(t, 30, 38, ramp(t, 8, 20, 0.0, 0.85), 0.0),
           ramp(t, 32, 40, ramp(t, 12, 24, 0.0, 0.8), 0.0)]
    bad_colour = [None, (35, 32, 30), (235, 238, 240)]  # dark, pale
    rng = np.random.default_rng(7)
    beds = [(140, 140, 140)] * 3  # neutral tray bed (OTHER)
    for ti, ((x0, y0, x1, y1), frac, badc) in enumerate(
            zip(trays, bad, bad_colour)):
        cv2.rectangle(img, (x0 - 12, y0 - 12), (x1 + 12, y1 + 12),
                      (55, 58, 62), -1)
        # grain bed between kernels (golden, like the kernels)
        cv2.rectangle(img, (x0, y0), (x1, y1), beds[ti], -1)
        kernels = []
        for yy in range(y0 + 12, y1 - 6, 22):
            for xx in range(x0 + 14, x1 - 6, 30):
                kernels.append((xx + int(rng.integers(-6, 7)),
                                yy + int(rng.integers(-5, 6)),
                                int(rng.integers(0, 180))))
        order = rng.permutation(len(kernels))
        n_bad = int(round(frac * len(kernels)))
        bad_idx = set(order[:n_bad].tolist())
        for i, (xx, yy, ang) in enumerate(kernels):
            if i in bad_idx and badc is not None:
                col = badc
            elif ti == 0:   # healthy pale (rice-like) kernel
                shade = int(rng.integers(215, 245))
                col = (shade - 12, shade - 6, shade)
            else:   # healthy golden kernel, slight shade variety
                shade = int(rng.integers(150, 205))
                col = (40, shade - 45, shade)
            cv2.ellipse(img, (xx, yy), (16, 9), ang, 0, 360, col, -1)
            cv2.ellipse(img, (xx, yy), (16, 9), ang, 0, 360,
                        (60, 70, 90), 1)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)
    cv2.putText(img, "A healthy   B dark kernels appear   "
                     "C pale foreign kernels appear",
                (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (220, 220, 220), 1)
    return img


def draw_canvas(frame, zones, states, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for name, (x0, y0, x1, y1) in zones.items():
        st = states[name]
        col = GRADE_COLOURS.get(st.grade, (200, 200, 200))
        cv2.rectangle(small, (int(x0 * sx), int(y0 * sy)),
                      (int(x1 * sx), int(y1 * sy)), col, 2)
        label = f"{name} {st.grade or '...'} dark {(st.ema or {}).get('DARK', 0):.0f}%"
        ly = max(0, int(y0 * sy) - 28)
        cv2.rectangle(small, (int(x0 * sx), ly),
                      (int(x0 * sx) + 270, ly + 26), (20, 20, 20), -1)
        cv2.putText(small, label, (int(x0 * sx) + 6, ly + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "GRAIN GRADE", (px, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    y = 104
    worst = "GOOD"
    for name in zones:
        st = states[name]
        if GRADE_ORDER.get(st.grade, 0) > GRADE_ORDER[worst]:
            worst = st.grade
        col = GRADE_COLOURS.get(st.grade, (200, 200, 200))
        cv2.putText(canvas, f"ZONE {name}  {st.grade or '...'}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.64, col, 2)
        ema = st.ema or {k: 0 for k in CLASS_COLOURS}
        cv2.putText(canvas,
                    f"pale {ema['PALE']:.0f}  golden {ema['GOLDEN']:.0f}  "
                    f"dark {ema['DARK']:.0f}  edge {st.edge_ema or 0:.0f}%",
                    (px, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (220, 220, 220), 1)
        # stacked class bar
        bx = px
        for cls in ("PALE", "GOLDEN", "DARK", "OTHER"):
            w = int(260 * ema[cls] / 100.0)
            if w > 0:
                cv2.rectangle(canvas, (bx, y + 36), (bx + w, y + 50),
                              CLASS_COLOURS[cls], -1)
            bx += w
        cv2.rectangle(canvas, (px, y + 36), (px + 260, y + 50),
                      (120, 120, 120), 1)
        y += 84
    cv2.putText(canvas, f"BATCH {worst}", (px, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                GRADE_COLOURS[worst], 2)
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Colour-class flag for a human - not a lab "
                        "grade. Dark includes shadow and natural "
                        "speckling.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "GOOD dark<18% + expected>=45% | CHECK "
                        "dark<30% + expected>=30% | REJECT-like else",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    if worst == "REJECT-like":
        cv2.rectangle(canvas, (0, 0), (VIDEO_W, 44), (30, 30, 200), -1)
        cv2.putText(canvas, "REJECT-LIKE ZONE - CHECK BATCH",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--zones", default=DEFAULT_ZONES,
                    help="'A:x0,y0,x1,y1;B:...' in 1280x720 frame")
    ap.add_argument("--expected", default=DEFAULT_EXPECTED,
                    help="'A:PALE,B:GOLDEN' healthy class per zone")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    zones = parse_zones(args.zones)
    expected = {}
    for part in args.expected.split(","):
        nm, cls = part.split(":")
        expected[nm.strip()] = cls.strip().upper()

    cap = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        title = ("Seed / grain quality grader - "
                 f"{os.path.basename(str(src))}")

    states = {name: ZoneState(expected.get(name, "GOLDEN"))
              for name in zones}
    events = []
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    rounds = loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    events.append((t, f"video loop {loops} (source "
                                      f"restarted)"))
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            rounds += 1
            signals = zone_classes(frame, zones)
            for name in zones:
                states[name].update(name, signals[name], t,
                                    3.0 / FPS, events)
        canvas = draw_canvas(frame, zones, states, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Seed Grain Quality Grader", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}", f"analysis rounds: {rounds}",
             f"video loops: {loops}"]
    worst = "GOOD"
    for name in zones:
        st = states[name]
        if GRADE_ORDER.get(st.grade, 0) > GRADE_ORDER[worst]:
            worst = st.grade
        ema = st.ema or {}
        lines.append(
            f"zone {name}: final {st.grade} pale {ema.get('PALE', 0):.1f}% "
            f"golden {ema.get('GOLDEN', 0):.1f}% dark "
            f"{ema.get('DARK', 0):.1f}% other {ema.get('OTHER', 0):.1f}% "
            f"edge {st.edge_ema or 0:.1f}%, max dark {st.max_dark:.1f}%, "
            f"time " + ", ".join(
                f"{k} {v:.1f}s" for k, v in st.time_in_grade.items()))
    lines.append(f"batch grade (worst zone): {worst}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
