"""Fig. 1: (a) time design around shock onset, (b) flow of admissions, from the cohort scripts and the label flow."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "output"
DEATHS = sys.argv[1] if len(sys.argv) > 1 else "zero"
SUFFIX = "_deaths_excluded" if DEATHS == "exclude" else ""
INK, MUTED, LINE, FILL = "#1f1f1f", "#6b6b6b", "#9c9c9c", "#f2f2f2"
ACCENT = "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})

MAIN = [("AmsterdamUMCdb v1.5.0", "23,106 admissions (20,109 patients)"),
        ("ICU admissions", "18,386 (16,518)"),
        ("ICU admissions ≥ 6 h", "18,128 (16,313)"),
        ("Vasopressor-dependent shock", "8,142 (7,463)"),
        ("Analysed at the 12 h landmark",
         "4,651 admissions (4,402 patients)\nAKI 1,681 | no AKI 2,970" if DEATHS == "exclude"
         else "4,746 admissions (4,496 patients)\nAKI 1,681 | no AKI 3,065")]
EXCL = [["Not an Intensive Care stay: 4,720"],
        ["ICU stay < 6 h: 258"],
        ["No qualifying vasopressor record: 9,656", "No vasopressor episode ≥ 1 h: 330"],
        ["No kidney record: 63",
         "AKI from t0 − 7 d to t0 + 12 h, or no stage: 3,033",
         "Died before t0 + 12 h: 203",
         "Left the ICU before t0 + 12 h: 97"]
        + (["Died without AKI in (t0 + 12 h, t0 + 72 h]: 95"] if DEATHS == "exclude" else [])]

fig = plt.figure(figsize=(4.8, 5.6))
a = fig.add_axes([0.06, 0.835, 0.90, 0.145])
b = fig.add_axes([0.0, 0.0, 1.0, 0.745])

# (a) time design: hours from shock onset
for i, h in enumerate([3, 6, 9, 12]):
    y = 3.2 - i * 0.55
    a.add_patch(FancyBboxPatch((0, y), h, 0.32, boxstyle="round,pad=0,rounding_size=0.12",
                               fc=ACCENT, ec="none", alpha=0.35 + 0.15 * i))
    a.text(13.2, y + 0.16, f"[t0, t0 + {h} h)", va="center", color=INK)
a.add_patch(FancyBboxPatch((12, 0.2), 60, 0.55, boxstyle="round,pad=0,rounding_size=0.12", fc=FILL, ec=LINE, lw=0.6))
a.text(42, 0.475, "outcome window (t0 + 12 h, t0 + 72 h]: KDIGO AKI, any stage", ha="center", va="center", color=INK)
a.axvline(0, color=INK, lw=1.0)
a.axvline(12, color=INK, lw=1.0, ls="--")
a.text(29, 2.35, "observation windows (predictors)\nlandmark: alive, in the ICU and\nAKI-free since t0 − 7 d",
       ha="left", va="center", color=MUTED, fontsize=6.5, linespacing=1.3)
a.set_xlim(-2, 74)
a.set_ylim(0, 3.7)
a.set_yticks([])
a.set_xticks([0, 12, 24, 48, 72], ["t0\n(shock onset)", "t0 + 12 h\n(landmark)", "24 h", "48 h", "t0 + 72 h"])
for s in ("top", "right", "left"):
    a.spines[s].set_visible(False)
a.spines["bottom"].set_color(MUTED)
a.tick_params(colors=MUTED, length=2)
a.text(-2, 3.7, "a", fontweight="bold", fontsize=9, va="top", color=INK)

# (b) flow
b.set_xlim(0, 1)
b.set_ylim(0, 1)
b.axis("off")
b.text(0.02, 0.995, "b", fontweight="bold", fontsize=9, va="top", color=INK)
xm, wm, hm = 0.03, 0.39, 0.085
ys = [0.90, 0.72, 0.56, 0.38, 0.08]
for (title, sub), y in zip(MAIN, ys):
    hb = hm + (0.03 if "\n" in sub else 0)
    b.add_patch(FancyBboxPatch((xm, y), wm, hb, boxstyle="round,pad=0.004,rounding_size=0.01",
                               fc=FILL if y != ys[-1] else "#e1ecfa", ec=LINE, lw=0.6))
    b.text(xm + wm / 2, y + hb - 0.022, title, ha="center", va="top", fontweight="bold", color=INK)
    b.text(xm + wm / 2, y + hb - 0.048, sub, ha="center", va="top", color=INK, linespacing=1.3)
for (y0, y1) in zip(ys[:-1], ys[1:]):
    top = y1 + hm + (0.03 if y1 == ys[-1] else 0)
    b.annotate("", xy=(xm + wm / 2, top + 0.004), xytext=(xm + wm / 2, y0 - 0.004),
               arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, mutation_scale=7))
xe, we = 0.46, 0.53
for lines, y0, y1 in zip(EXCL, ys[:-1], ys[1:]):
    mid = (y0 + y1 + hm) / 2
    he = 0.032 * len(lines) + 0.02
    ye = mid - he / 2
    b.add_patch(FancyBboxPatch((xe, ye), we, he, boxstyle="round,pad=0.004,rounding_size=0.01",
                               fc="white", ec=LINE, lw=0.6))
    for k, t in enumerate(lines):
        b.text(xe + 0.012, ye + he - 0.018 - 0.032 * k, t, va="top", color=INK, fontsize=6.5)
    b.annotate("", xy=(xe - 0.004, mid), xytext=(xm + wm / 2, mid),
               arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, mutation_scale=7))
note = "" if DEATHS == "exclude" else "\nNo AKI includes the 95 deaths without AKI in (t0 + 12 h, t0 + 72 h]."
b.text(0.02, 0.005, "Admissions (patients). Counts below 20 are not shown." + note, color=MUTED, fontsize=6.5)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / f"fig1_timeline_flow{SUFFIX}.pdf")
fig.savefig(OUT / f"fig1_timeline_flow{SUFFIX}.png", dpi=300)
