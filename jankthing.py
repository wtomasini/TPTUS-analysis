import numpy as np
from refgen.data_io import load_average_trace
from refgen.spline_math import build_penalty
from pathlib import Path
import json

csv = Path("outputs/pigformalin/baseline-air/2026-12-11_01787def_12:17:41_baseline-air_WT_production.csv")
header = json.loads(csv.with_name(csv.stem + "_meta.json").read_text())
x_idx, x_time, y_avg, or_avg, freq = load_average_trace(csv, header)

xk = x_time.astype(float)  # drop_or=False uses the full time grid
K = build_penalty(xk)
eigvals = np.linalg.eigvalsh(K)
print("K min eig:", eigvals.min(), "max eig:", eigvals.max())
print("K symmetry error:", np.max(np.abs(K - K.T)))
print("K diagonal min:", np.diag(K).min())

# now check A for lam at the top of the grid
lam = 1e2
A = np.eye(len(xk)) + lam * K
eigvals_A = np.linalg.eigvalsh(A)
print("A min eig at lam=1e2:", eigvals_A.min())