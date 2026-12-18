"""Diagnostic: per-class gate scores on held-out data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import collect, split_records  # noqa: E402
from verify_final import TFLiteModel  # noqa: E402

data = Path(r"C:\TEMP\opencode\data")
out = Path(r"C:\TEMP\opencode\model_out")
gate = TFLiteModel(out / "avocado_gate.tflite", 160)
_, _, av_test = split_records(collect(data / "fruits-360"))
p_av = np.array([gate.predict(r["path"])[0] for r in av_test])
np.save(out / "gate_scores_av_test.npy", p_av)
res = {}
other = data / "fruits-360-other" / "Test"
allp = []
for cls in sorted(other.iterdir()):
    ps = np.array([gate.predict(str(f))[0] for f in sorted(cls.glob("*.jpg"))])
    allp.append(ps)
    res[cls.name] = (len(ps), float(ps.mean()), float(np.median(ps)),
                     float((ps >= 0.215).mean()), float((ps >= 0.5).mean()))
neg = np.concatenate(allp)
np.save(out / "gate_scores_other_test.npy", neg)
print("AVOCADO test: mean %.3f  >=0.215 %.4f  >=0.5 %.4f  >=0.7 %.4f" % (
    p_av.mean(), (p_av >= 0.215).mean(), (p_av >= 0.5).mean(), (p_av >= 0.7).mean()))
print("%-24s %5s %6s %6s %7s %7s" % ("class", "n", "mean", "med", ">=.215", ">=.5"))
for k, v in res.items():
    print("%-24s %5d %6.3f %6.3f %7.3f %7.3f" % (k, v[0], v[1], v[2], v[3], v[4]))
for t in (0.215, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    print("t=%.3f recall_av=%.4f FPR_other=%.4f" % (t, (p_av >= t).mean(), (neg >= t).mean()))
