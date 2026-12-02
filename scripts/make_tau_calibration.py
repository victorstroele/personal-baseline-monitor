"""Generate src/pbdetect/tau_calibration.json (history-size calibration of the point threshold).

No real data is used. For each history size h (7..60) draw i.i.d. standard normal histories and one new
value, compute z = (new - median) / (1.4826 * MAD) and take, for each nominal tau, the (1 - alpha) quantile
of |z| with alpha = 2 * (1 - Phi(tau)). The curve over h is then made non-increasing (isotonic regression,
pool adjacent violators) to remove simulation noise. Takes about six minutes on two cores.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def iso_dec(v):
    blocks = [[x, 1] for x in v]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for value, count in blocks:
        out.extend([value] * count)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "src/pbdetect/tau_calibration.json"))
    p.add_argument("--n-draws", type=int, default=3_000_000)
    p.add_argument("--chunk", type=int, default=250_000)
    p.add_argument("--seed", type=int, default=20261202)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    taus = [2.0, 2.5, 3.0, 3.5, 4.0]
    alpha = [math.erfc(t / math.sqrt(2)) for t in taus]
    tab = {t: [] for t in taus}
    for h in range(7, 61):
        zs = []
        for _ in range(a.n_draws // a.chunk):
            hist = rng.standard_normal((a.chunk, h), dtype=np.float32)
            x = rng.standard_normal(a.chunk, dtype=np.float32)
            m = np.median(hist, axis=1)
            d = np.median(np.abs(hist - m[:, None]), axis=1)
            zs.append(np.abs((x - m) / (1.4826 * d)))
        z = np.concatenate(zs)
        for t, al in zip(taus, alpha):
            tab[t].append(float(np.quantile(z, 1 - al)))
    out = {"h_min": 7, "h_max": 60, "nominal_taus": taus, "n_draws": a.n_draws, "seed": a.seed,
           "raw": {str(t): tab[t] for t in taus}, "tau": {str(t): iso_dec(tab[t]) for t in taus}}
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
