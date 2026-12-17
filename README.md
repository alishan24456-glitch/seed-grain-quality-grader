# Seed / Grain Quality Grader

Colour-class grading of grain or seed sample zones from one
camera view — pale, golden and dark shares per zone, with a
GOOD / CHECK / REJECT-like grade board. Pure OpenCV/NumPy
pixels, no model file.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Sample zones** — configurable rectangles over the grain
  (`--zones "A:80,500,480,705;B:..."` in the 1280×720 working
  frame; the defaults suit the demo footage: rice pile,
  speckled beans, lentils).
- **Colour classes** per zone, from HSV pixels:
  **PALE** (low saturation, bright — rice-like or pale foreign
  material), **GOLDEN** (warm hue, saturated — healthy golden
  grain), **DARK** (very low value — dark/damaged-like,
  shadow, speckles) and **OTHER**, plus Canny edge density as
  a kernel-texture proxy (fine grain reads higher than coarse
  grain at the same distance).
- **Grade** per zone from the smoothed shares, against the
  zone's expected healthy class
  (`--expected "A:PALE,B:GOLDEN,C:GOLDEN"` — pale rice and
  golden wheat have opposite healthy colours, and foreign
  material of the other colour pulls the expected share down):
  **GOOD** dark < 18% and expected ≥ 45%;
  **CHECK** dark < 30% and expected ≥ 30%;
  **REJECT-like** otherwise. A grade change needs 2 s of
  persistence; the batch grade is the worst zone.
- Live board with per-zone class bars, a timestamped event log
  and an end-of-run summary next to the output video.

Typical use: a fixed camera over sample trays or a grading
belt that flags "this batch looks dark / mixed — check it" for
a human, between lab tests.

## Demo (honest note)

The demo video is this code running in **real mode** on fresh
free-licence stock footage (Mixkit 12579, "Presentation of
rice, beans and other legumes" — a slow pan over bowls of
rice, speckled beans and lentils; the stable 15–27 s segment
looped to 30 s, downloaded for this build and never used by
any earlier project). Result: 900 frames, 300 analysis rounds.
Zone A (rice) **GOOD** the whole run (final pale 48.7%,
golden 41.8%, dark 7.4%); zone B (beans) **GOOD** the whole
run (golden 83.5%, dark 8.4% — the natural speckling);
zone C (lentils) **CHECK → GOOD** in each loop (starts at
dark 23% from shadow between kernels, settles to golden
85.4%, dark 10.8%). Batch grade **GOOD** at the end, no
REJECT-like zone — the honest result on clean produce.
Frames were inspected at 6 s and 20 s.

Degradation was verified in **simulation mode only** (rendered
kernel trays, same HSV class/grade logic judged from pixels):
42 s — tray B gains dark kernels → CHECK at 13.0 s →
REJECT-like at 17.1 s (max dark 44.0%) → cleaned → GOOD at
39.6 s; tray C gains pale foreign kernels → CHECK at 18.1 s →
REJECT-like at 22.1 s (golden share falls to 22%) → GOOD at
40.8 s; tray A stayed GOOD throughout. The simulation is an
internal logic check, never presented as the demo.

## Honest limits

- This is a **colour flag for a human, not a lab grade**. It
  cannot see moisture, internal damage, germination or
  variety, and "dark" includes shadow and natural speckling.
- Shares are of **visible pixels in the zone**: bowl rims,
  scoops and hands inside a zone count too (the demo rice zone
  includes the wooden scoop, which reads golden). Place zones
  on grain only, keep the camera fixed, keep lighting even.
- Thresholds are starting points for one grain under one
  light — recalibrate the expected class and limits per
  product before trusting a grade.

## Run it

```bat
pip install -r requirements.txt
python seed_grain_quality_grader.py --source pick
python seed_grain_quality_grader.py
python seed_grain_quality_grader.py --source 0
python seed_grain_quality_grader.py --source grain.mp4 --loop --out demo.mp4
python seed_grain_quality_grader.py --simulate --duration 42 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are written
next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
