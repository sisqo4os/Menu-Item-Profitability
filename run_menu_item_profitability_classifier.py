#!/usr/bin/env python3
# =========================================================
# Model  902: Menu Item Profitability Classifier
# Domain : Food & Hospitality
# File   : menu_item_profitability_classifier.onnx
# Output : profit_score
# =========================================================
# Classifies menu items as high or low margin contributors using cost and sales signals.
#
# Input features (shape [1, 5]):
#   [0] food_cost_inv                  — 1 - food_cost/menu_price
#   [1] order_frequency_norm           — Orders per week / 50
#   [2] prep_time_inv                  — 1 - prep_minutes/30
#   [3] waste_rate_inv                 — 1 - waste_fraction
#   [4] upsell_attach                  — Upsell attachment rate 0–1
#
# Score < 0.5 → LOW MARGIN ⚠️
# Score ≥ 0.5 → HIGH MARGIN ✅
#
# Run : py run_menu_item_profitability_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "menu_item_profitability_classifier.onnx")

print(f"\nLoading menu_item_profitability_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH MARGIN ✅" if score >= 0.5 else "LOW MARGIN ⚠️"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Menu Item Profitability Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Bestselling efficient item", "values": [0.7, 0.9, 0.8, 0.9, 0.7], "expected": "HIGH MARGIN"},
    {"label": "Complex low-seller", "values": [0.3, 0.1, 0.2, 0.3, 0.1], "expected": "LOW MARGIN"},
    {"label": "Popular but costly", "values": [0.4, 0.8, 0.5, 0.6, 0.5], "expected": "LOW MARGIN"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: food_cost_inv, order_frequency_norm, prep_time_inv, waste_rate_inv, upsell_attach\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
