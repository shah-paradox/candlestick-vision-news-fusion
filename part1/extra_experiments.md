# Extra Part 1 experiments (backlog)

These run in a separate notebook, `part1/part1_extra.ipynb`, so the submitted `part1_vision.ipynb` is not changed.
Each experiment reuses the Part 1 setup: same charts and labels, same time split, YOLOv8n from scratch,
60 epochs, SGD lr0=0.01, batch 32, seed 42, `amp=False`, ultralytics 8.3.40, Kaggle T4.
The baseline to compare against is **Run C** (chart-safe augmentation): test mAP50 0.785, mAP50-95 0.763.

Status: `planned` → `ready` (code written) → `run` (results filled in).

---

## E1 — Run D: rebalance the rare classes
- **Status:** planned
- **Question:** Does showing the model more of the rare patterns (Hammer, Shooting Star, Morning Star,
  Evening Star) raise their recall/mAP without hurting the common ones?
- **Change vs Run C:** repeat the training images that contain at least one rare-class box (for example
  ×2–3; exact factor to decide) in the train list. Everything else is identical to Run C.
- **Caveat:** repeated images also repeat their Doji/Engulfing boxes, so the class ratio improves only
  partly. Report the box counts per class before and after.
- **Not used:** copy-paste augmentation, because it breaks price continuity and the trend context.
- **Metrics:** per-class P / R / mAP50 / mAP50-95 on test, Run C vs Run D side by side; overall val and test
  mAP. Main metric = mean mAP50-95 over the 4 rare classes.
- **Cost:** about 70 min on a T4.
- **Results:** _to fill in_

---

<!-- Add new experiments below using the same template. -->
