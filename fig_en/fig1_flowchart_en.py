# -*- coding: utf-8 -*-
"""Fig 1 EN: enrolment flowchart"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

fig, ax = plt.subplots(figsize=(9.6, 9))
ax.set_xlim(0, 10.4); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, w, h, text, fc="#deebf7", fs=10):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                 boxstyle="round,pad=0.08", fc=fc, ec="#084594", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=18, color="#084594", lw=1.4))

box(4.9, 9.3, 6.4, 0.9, "Hospitalised endocrinology database\n(updated 2026-10-20)\nn = 4,364")
box(4.9, 7.5, 6.4, 0.9, "Newly diagnosed, treatment-naïve T2DM\n(diabetes duration ≤ 1 month)\nn = 410")
box(4.9, 5.7, 6.4, 0.9, "Complete five-point OGTT\n(glucose + insulin + C-peptide)\nn = 368 (89.8%)")
box(4.9, 3.9, 6.4, 0.9, "After exclusions\n(GADA-positive and incomplete\nclustering variables)\nn = 339", "#d9f0d3")
box(4.9, 1.9, 7.0, 1.3,
    "K-means clustering (k = 4)\nSIDD-like 39 | SIRD/MOD-like 81\nHyperglycaemic 115 | MD-like 104", "#fee8c8")

arrow(4.9, 8.85, 4.9, 7.95)
arrow(4.9, 7.05, 4.9, 6.15)
arrow(4.9, 5.25, 4.9, 4.35)
arrow(4.9, 3.45, 4.9, 2.55)

# exclusion boxes (right)
box(9.3, 7.5, 1.9, 1.5, "Excluded:\nno diabetes or\nduration > 1 mo\n(n = 3,954)", "#f7f7f7", fs=8)
box(9.3, 5.7, 1.9, 1.2, "Excluded:\nincomplete\nOGTT (n = 42)", "#f7f7f7", fs=8)
box(9.3, 3.9, 1.9, 1.6, "Excluded:\nGADA-positive\n(n = 1);\nincomplete\nclustering\nvariables (n = 28)", "#f7f7f7", fs=8)
arrow(8.1, 7.5, 8.4, 7.5); arrow(8.1, 5.7, 8.4, 5.7); arrow(8.1, 3.9, 8.4, 3.9)

ax.set_title("Fig. 1  Study enrolment flowchart", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(r"D:\投稿\总院数据库\总院数据库\fig1_flowchart_EN.png", dpi=300, bbox_inches="tight")
print("saved: fig1_flowchart_EN.png")
