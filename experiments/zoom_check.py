#!/usr/bin/env python3
"""Offline check of the zoom tool's coordinate mapping (harness_real.zoom_crop), no simulator.

    python zoom_check.py [--out file.json]

A synthetic side-by-side stereo frame (640 x 240, left eye 320 x 240, like the simulated ZED mini) gets small bright
dots at known left-eye pixels; the right eye gets dots elsewhere (they must never show up). For many crop centres
(edges included) and scales 2, 3 and 4, every dot inside a crop is found by its brightness centroid in the crop, mapped
back with the bounds the tool reports, and compared with where it was drawn, in left-eye pixels and in the picture
fractions locate takes (pixel = fraction x (size - 1)).
"""
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import harness_real as HR  # noqa: E402


def main():
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    W, H = 320, 240
    frame = np.zeros((H, 2 * W, 3), np.uint8)
    dots = [(12.0, 9.0), (60.0, 200.0), (161.0, 119.0), (250.0, 40.0), (305.0, 228.0), (100.0, 100.0)]
    for x, y in dots:                                   # 3 x 3 dots centred on the pixel
        frame[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = 255
        frame[int(y) - 1:int(y) + 2, W + int(W - 1 - x) - 1:W + int(W - 1 - x) + 2, 0] = 255   # right-eye decoys
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, 'frame.png')
    Image.fromarray(frame).save(src)
    errs, n_found, cases = [], 0, 0
    for scale in (2, 3, 4):
        for cu in np.linspace(0.0, 1.0, 9):
            for cv in np.linspace(0.0, 1.0, 7):
                cases += 1
                dst = os.path.join(tmp, f'c_{scale}_{cu:.2f}_{cv:.2f}.png')
                u0, v0, u1, v1 = HR.zoom_crop(src, [cu, cv], scale, dst)
                im = np.asarray(Image.open(dst).convert('RGB'), float)
                hh, ww = im.shape[:2]
                for x, y in dots:
                    fu, fv = x / (W - 1), y / (H - 1)
                    if not (u0 + 0.01 < fu < u1 - 0.01 and v0 + 0.01 < fv < v1 - 0.01):
                        continue
                    a, b = (fu - u0) / (u1 - u0) * (ww - 1), (fv - v0) / (v1 - v0) * (hh - 1)
                    r = int(max(ww, hh) / 40)
                    ys, xs = np.mgrid[max(0, int(b) - r):min(hh, int(b) + r), max(0, int(a) - r):min(ww, int(a) + r)]
                    wgt = im[ys, xs, 1] * (im[ys, xs, 1] > 128)          # green channel: grid lines are yellow/cyan,
                    wgt = wgt * (im[ys, xs, 2] > 128) * (im[ys, xs, 0] > 128)   # the dots are white
                    if wgt.sum() == 0:
                        continue
                    ca, cb = (xs * wgt).sum() / wgt.sum(), (ys * wgt).sum() / wgt.sum()
                    gu = u0 + ca / (ww - 1) * (u1 - u0)
                    gv = v0 + cb / (hh - 1) * (v1 - v0)
                    errs.append(float(np.hypot((gu - fu) * (W - 1), (gv - fv) * (H - 1))))
                    n_found += 1
    rep = {'cases': cases, 'dots_checked': n_found, 'max_error_px': round(max(errs), 3), 'mean_error_px': round(float(np.mean(errs)), 3),
           'max_error_fraction': round(max(errs) / (W - 1), 5), 'pass': bool(errs) and max(errs) < 0.5}
    print(json.dumps(rep))
    if out:
        with open(out, 'w') as f:
            json.dump(rep, f, indent=1)
    return 0 if rep['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
