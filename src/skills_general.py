"""General skills of the real-robot harness (phase 3, 2026-12-08): no scene constants, everything measured at run time.

Simulation only (web environment). Every robot action and every measurement goes through the lab's 12 tools on the
simulator (/tool, mode real); nothing here reads the simulator's ground truth.

The key piece is HeadModel: a projection of the head camera fitted from the lab's own locate() readings (a grid of
pixels, fitted with DLT, outliers dropped, reprojection error checked). It can be rerun on any robot with a calibrated
locate. With it a skill turns any 3D point into a pixel and measures it, so the skills can measure the base of a cup,
the target region of a placement (support height, flatness, free space), obstacles along a carry and under the hand,
and where a cup actually stands after a placement, all inside the skill and without model turns.

Robot constants (gripper geometry and the lab's limits) are imported from harness_real; scene facts live in the scene
card (scene_cards/<name>/card.md), which the skills never read.
"""
import json
import math
import os
import time

import numpy as np

import paths  # noqa: E402
HEAD_CACHE = os.path.join(paths.DATA, 'head_projection_cache.json')   # one fit per camera session
HEAD_CHECK_MIN = 5                                        # check pixels that must still agree


# ------------------------------------------------------------------------------------------------ head projection
class HeadModel:
    """3x4 projection from robot-frame points to head-picture fractions (u right, v down), fitted by DLT."""

    GRID_U = tuple(round(0.04 + 0.92 * i / 17, 4) for i in range(18))
    GRID_V = tuple(round(0.06 + 0.9 * i / 11, 4) for i in range(12))
    MAX_ERR = 0.004            # mean reprojection error allowed, in picture fractions (about 1.3 px at 320 px)

    def __init__(self):
        self.P, self.err, self.n = None, None, 0
        self.table = None      # (a, b, c): the table plane z = a x + b y + c, from the same locate points
        self.table_n = 0

    @staticmethod
    def _dlt(uv, X):
        uv, X = np.asarray(uv, float), np.asarray(X, float)
        mu, su = uv.mean(0), uv.std() + 1e-12
        mX, sX = X.mean(0), X.std() + 1e-12
        T = np.array([[1 / su, 0, -mu[0] / su], [0, 1 / su, -mu[1] / su], [0, 0, 1]])
        U = np.array([[1 / sX, 0, 0, -mX[0] / sX], [0, 1 / sX, 0, -mX[1] / sX], [0, 0, 1 / sX, -mX[2] / sX],
                      [0, 0, 0, 1]])
        un = (uv - mu) / su
        Xn = (X - mX) / sX
        A = []
        for (u, v), (x, y, z) in zip(un, Xn):
            A.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
            A.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
        _u, _s, vt = np.linalg.svd(np.array(A))
        Pn = vt[-1].reshape(3, 4)
        P = np.linalg.inv(T) @ Pn @ U
        return P / np.linalg.norm(P[2, :3])

    def project(self, X):
        """Picture fractions of robot-frame points (N x 3), and whether each lies in front of the camera."""
        X = np.atleast_2d(np.asarray(X, float))
        h = (self.P @ np.c_[X, np.ones(len(X))].T).T
        front = h[:, 2] > 0
        uv = h[:, :2] / h[:, 2:3]
        return uv, front

    def fit(self, uv, X):
        """DLT with outlier removal (points whose depth pixel hit an edge read the surface behind)."""
        uv, X = np.asarray(uv, float), np.asarray(X, float)
        keep = np.ones(len(uv), bool)
        for _ in range(4):
            if keep.sum() < 8:
                return False
            self.P = self._dlt(uv[keep], X[keep])
            if np.median((self.P @ np.c_[X[keep], np.ones(int(keep.sum()))].T)[2]) < 0:
                self.P = -self.P        # the SVD's sign is arbitrary; measured points lie in front of the camera
            p, _f = self.project(X)
            e = np.linalg.norm(p - uv, axis=1)
            med = float(np.median(e[keep]))
            new = e < max(3 * med, 0.002)
            if (new == keep).all():
                break
            keep = new
        self.err = float(np.mean(e[keep]))
        self.n = int(keep.sum())
        return self.err <= self.MAX_ERR

    def calibrate(self, locate):
        """locate(points) -> list of xyz or None (the lab's tool, at most 8 points a call). Fits the projection and,
        from the same points, the table: the horizontal plane that carries the most measured points among the low
        ones (plain table is refused by stereo, but shadows, edges and object bases on it are measured)."""
        grid = [[u, v] for v in self.GRID_V for u in self.GRID_U]
        uv, X = [], []
        for i in range(0, len(grid), 8):
            for p, m in zip(grid[i:i + 8], locate(grid[i:i + 8])):
                if m is not None:
                    uv.append(p)
                    X.append(m)
        ok = len(uv) >= 8 and self.fit(uv, X)
        self.fit_table(X)
        used_px = []
        if ok:
            p, _f = self.project(X)
            used_px = [q for q, e in zip(uv, np.linalg.norm(p - np.asarray(uv), axis=1)) if e < 2 * self.MAX_ERR]
        return ok, {'points': len(uv), 'used': self.n, 'used_px': used_px,
                    'mean_error': None if self.err is None else round(self.err, 5),
                    'table_points': self.table_n,
                    'table_z_at_centre': None if self.table is None else round(self.table_z(0.45, 0.0), 4)}

    def fit_table(self, X, tol=0.004):
        """The support plane: among horizontal planes through the measured points, the one with the most points within
        tol whose points spread over at least 20 cm; then a least-squares plane through them."""
        X = np.asarray(X, float)
        if len(X) < 6:
            return
        best = None
        for z in np.unique(np.round(X[:, 2], 3)):
            inl = X[np.abs(X[:, 2] - z) < tol]
            spread = np.ptp(inl[:, :2], axis=0).max() if len(inl) > 1 else 0.0
            if len(inl) >= 5 and spread > 0.2 and (best is None or len(inl) > len(best)):
                best = inl
        if best is None:
            return
        A = np.c_[best[:, 0], best[:, 1], np.ones(len(best))]
        self.table = tuple(float(v) for v in np.linalg.lstsq(A, best[:, 2], rcond=None)[0])
        self.table_n = int(len(best))

    def table_z(self, x, y):
        a, b, c = self.table
        return a * x + b * y + c


def circle_fit(xy, tol=0.0025, rmin=0.012, rmax=0.06, tries=1500):
    """Circle through 2D points by RANSAC (most points within tol), then least squares on its inliers. A mug's handle
    lies at the rim's height but off the circle, so it ends up among the outliers. Returns centre, radius, inlier
    mask."""
    P = np.asarray(xy, float)
    n = len(P)
    if n < 4:
        return None, None, None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(tries):
        i, j, k = rng.choice(n, 3, replace=False)
        A = np.array([[2 * (P[j] - P[i])[0], 2 * (P[j] - P[i])[1]], [2 * (P[k] - P[i])[0], 2 * (P[k] - P[i])[1]]])
        if abs(np.linalg.det(A)) < 1e-10:
            continue
        b = np.array([P[j] @ P[j] - P[i] @ P[i], P[k] @ P[k] - P[i] @ P[i]])
        c = np.linalg.solve(A, b)
        r = float(np.linalg.norm(P[i] - c))
        if not rmin < r < rmax:
            continue
        inl = np.abs(np.linalg.norm(P - c, axis=1) - r) < tol
        if best is None or inl.sum() > best[2].sum():
            best = (c, r, inl)
    if best is None or best[2].sum() < 4:
        return None, None, None
    Q = P[best[2]]
    A = np.c_[2 * Q, np.ones(len(Q))]
    sol = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
    c = sol[:2]
    r = math.sqrt(max(1e-12, sol[2] + c @ c))
    inl = np.abs(np.linalg.norm(P - c, axis=1) - r) < tol
    return c, r, inl


def circle_fit_r(xy, r, near, tol=0.003):
    """Centre of a circle of known radius r through 2D points that may cover only a short arc (a held cup whose near
    rim is hidden by the hand): every pair of points gives two centres, the one nearer to `near` is kept, the centre
    with the most points within tol wins, then a few Gauss-Newton steps. Returns centre, inlier count."""
    P = np.asarray(xy, float)
    near = np.asarray(near, float)
    best = None
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            m, dv = (P[i] + P[j]) / 2, P[j] - P[i]
            L = float(np.linalg.norm(dv))
            if L < 0.004 or L > 2 * r:
                continue
            hgt = math.sqrt(max(0.0, r * r - (L / 2) ** 2))
            nrm = np.array([-dv[1], dv[0]]) / L
            c = min((m + hgt * nrm, m - hgt * nrm), key=lambda q: float(np.linalg.norm(q - near)))
            k = int((np.abs(np.linalg.norm(P - c, axis=1) - r) < tol).sum())
            if best is None or k > best[1]:
                best = (c, k)
    if best is None or best[1] < 5:       # 3 points on a short arc gave a centre 2 cm off (practice P01)
        return None, 0
    c = best[0]
    inl = P[np.abs(np.linalg.norm(P - c, axis=1) - r) < tol]
    for _ in range(10):
        dvec = c - inl
        dist = np.linalg.norm(dvec, axis=1)
        J = dvec / dist[:, None]
        res = dist - r
        c = c - np.linalg.lstsq(J, res, rcond=None)[0]
    return c, int(len(inl))


def plane_fit(pts):
    """Least-squares plane through 3D points: centre, unit normal (pointing to +x when ambiguous), rms distance."""
    P = np.asarray(pts, float)
    c = P.mean(0)
    _u, s, vt = np.linalg.svd(P - c)
    n = vt[-1]
    if n[0] > 0:            # the faces the robot presses look back at it (-x)
        n = -n
    rms = float(s[-1] / math.sqrt(len(P)))
    return c, n / np.linalg.norm(n), rms


# ------------------------------------------------------------------------------------------------ robot constants
# Gripper geometry and lab behaviour only (see the list of scene constants in DOCS/README_zh.md). calibrate_gripper.py measures them on
# any OpenArm: `geometry` from the URDF and the openarm_description collision meshes (body 3.2 cm below and 4.5 cm
# above the grasp point, fingertips 6.0 cm beyond it), `grasp` the cup's place in the hand (PAD) with the head camera.
GRIP_MAX_WIDTH_M = 0.080       # widest object the open fingers take (the 7.6 cm paper cup was picked)
PAD_HALF_M = 0.012             # half the height of a finger pad: the grasp stays this far from rim and base
GRASP_FRACTION = 0.55          # grasp height as a fraction of the measured height, above the base
HAND_BELOW_GP_M = 0.045        # lowest point of the hand below the grasp point with the fingers level (the hand met a
                               # 9 cm cup top 4.3 cm below the grasp point, 2026-12-07)
HAND_BACK_M = 0.14             # the hand and wrist reach this far behind the grasp point along the fingers
HAND_HALF_W_M = 0.045          # half the width of the hand
BODY_BELOW_GP_M = 0.032        # in a level side grasp the gripper body (from the grasp point to 7 cm behind it) reaches
                               # 3.2 cm below the grasp point and the fingers 2.75 cm (pinch_gripper collision meshes of
                               # openarm_description: ee_base_link x -0.032..+0.045 with the URDF offset, fingers
                               # +-0.0275; the ee x axis points up in that grasp). A grasp lower than this above the
                               # support pushes the body into it (cream mug grasped at 2.8 cm: the advance stopped short
                               # in practice layouts P04 and P05)
HAND_ABOVE_GP_M = 0.08         # what is measured higher than this above the grasp point passes over the hand (the top
                               # of the gripper plus 3 cm): the machine's head over its drip tray is not in the way
CLEAR_M = 0.03                 # margin above any measured obstacle while carrying
FREE_MARGIN_M = 0.015          # free space required around a footprint
FLAT_TOL_M = 0.01              # a support is flat when its samples lie within this height band
PLACE_TOL_M = 0.02             # default tolerance of a placement (measured afterwards)
UPRIGHT_TOL_M = 0.012          # rim points of an upright cup lie within this of the expected rim height
MAX_ATTEMPTS = 2               # placements per target before the skill stops and reports
NUDGE_BUDGET = 3               # low-level moves allowed after a failed skill, before the next skill call
PUSH_PAST_M = 0.015            # a press goes this far past the measured face (travel limit)
PRESS_STANDOFF_M = 0.05        # the fingertips start this far in front of the face
CHANGE_WIN = (0.18, 0.12)      # half size of the picture window (fractions) compared before and after a press
CHANGE_MIN = 6                 # pixels that changed by more than CHANGE_LEVEL in that window
CHANGE_LEVEL = 40
PRESS_CONE_DEG = (10, 20, 30)  # push directions tried around the measured face normal, 8 around each cone
EARLY_CONTACT_CM = 0.5         # a push that ends more than PRESS_NORMAL_CM + this short met something before the button
PARK_MIN_SHARE = 0.05          # an empty arm hiding more than this share of the work area's sight lines is parked
PARK_SPEED_CM_S = 15           # parking moves both arms at once at the lab's top speed (15 cm/s, used by no other move)
REACH_M = 0.70                 # work area: table points within this distance of a shoulder (robot constant)
PARK_AFTER_SKILL_SHARE = 0.15  # after a skill an empty arm is parked only when it hides more than this
ARM_R_M = 0.06                 # the arm's links and hand reach this far from the line through their origins (URDF);
                               # an arm whose links come this close to a line of sight blocks it
# Spots where an arm leaves the head picture: offsets from the arm's own shoulder joint (forward, outward, up), the
# lab's IK decides the posture. The candidate nearest the hand whose links block none of the sight lines is used.
# Robot constants: the head camera sits above and between the shoulders, so a hand pulled back beside its shoulder is
# outside the picture (checked from the URDF and the fitted head projection at run time, not assumed).
OBSERVE_DX = (0.20, 0.14, 0.26)
OBSERVE_DY_OUT = (0.20, 0.12, 0.28)
OBSERVE_DZ = (0.10, 0.02, 0.18)
OBSERVE_SPEED_CM_S = 12
IN_HAND_MIN_POINTS = 8         # rim points needed to trust where the cup sits in the hand: fits on 3 and 5 points of a
                               # short arc (the hand hides the near rim) were 2 cm off (practice P01); 11 and 13 points
                               # agreed with the nominal 4.8 cm within 0.1 cm. Offsets beyond 1.5 cm are not trusted
                               # either; a placement that misses is measured and re-done instead
# Release: the fingers open fully. A partial opening (+0.2 beyond the grip) dragged the cream mug 9 cm on the back-off
# (practice P13, 2026-12-08); the full opening reaches 4.6 cm to the side (calibrate_gripper.py geometry), inside the
# hand clearance checked at the target (HAND_HALF_W_M 4.5 cm + 0.5 cm).
OBSERVE_SPEED_HOLDING_CM_S = 5 # a hand that holds a cup moves aside this slowly


def seg_dist(P, A, B):
    """Distances from the points P (n x 3) to the segment A-B."""
    P = np.atleast_2d(np.asarray(P, float))
    AB = np.asarray(B, float) - np.asarray(A, float)
    t = np.clip(((P - A) @ AB) / max(1e-12, float(AB @ AB)), 0.0, 1.0)
    return np.linalg.norm(P - (A + t[:, None] * AB), axis=1)


def polyline_samples(P, step=0.01):
    """Points every step along a polyline."""
    out = [np.asarray(P[0], float)]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


def camera_centre(P):
    _u, _s, vt = np.linalg.svd(P)
    c = vt[-1]
    return c[:3] / c[3]


def horizontal_unit(v):
    v = np.array([v[0], v[1], 0.0], float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


# ------------------------------------------------------------------------------------------------ general skills
import harness_real as HR  # noqa: E402  (harness_real imports this module only inside HarnessSession)


class GeneralSkills(HR.Skills):
    """Measured skills. State kept for the session: the head projection, the ready pose seen, what each hand holds
    (measured size and grasp height), and the placement attempts per target."""

    def __init__(self, sim):
        super().__init__(sim)
        self.head = HeadModel()
        self.head_info = None
        self.ready = {}
        self.attempts = {}
        self.placed = []            # cups the skills set down: measured axis, rim and base height, radius, height
        self.parked = set()         # arms parked out of the head picture (they go back to ready before a skill)

    # ---------------------------------------------------------------- measurement
    def locate_list(self, pts):
        out = []
        for i in range(0, len(pts), 8):
            chunk = pts[i:i + 8]
            m, _t = self.measure(chunk)
            m = list(m) + [None] * (len(chunk) - len(m))
            out += [None if x is None else np.asarray(x, float) for x in m]
        return out

    def ensure_head(self, log):
        """The head projection: from the cache of this camera session when one locate call at its check pixels still
        agrees with it (any surface along a pixel's ray projects back to that pixel, so moved objects do not matter),
        else fitted from the 216-point grid (27 calls) and cached."""
        if self.head.P is not None:
            return True
        if self._head_from_cache(log):
            return True
        ok, info = self.head.calibrate(self.locate_list)
        self.head_info = info
        log.append(f"head camera projection fitted from {info['used']} of {info['points']} locate points "
                   f"(mean error {info['mean_error']})")
        if not ok:
            self.head.P = None
            return False
        self._head_to_cache(info)
        return True

    def _head_from_cache(self, log):
        try:
            with open(HEAD_CACHE) as f:
                c = json.load(f)
            P = np.array(c['P'], float)
            px = [list(map(float, q)) for q in c['check_px']][:8]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        self.head.P = P
        got = self.locate_list(px)
        errs = []
        for q, m in zip(px, got):
            if m is not None:
                uv, front = self.head.project(np.asarray(m)[None])
                errs.append(float(np.linalg.norm(uv[0] - np.asarray(q))) if front[0] else 1.0)
        good = len(errs) >= HEAD_CHECK_MIN and float(np.median(errs)) < HeadModel.MAX_ERR
        if not good:
            self.head.P = None
            log.append(f'cached head projection failed its check ({len(errs)} of {len(px)} points measured, median '
                       f'error {float(np.median(errs)) if errs else None}); fitting it again')
            return False
        self.head.table = tuple(c['table']) if c.get('table') else None
        self.head.err, self.head.n = c.get('err'), c.get('n', 0)
        self.head_info = {'cached': True, 'checked_points': len(errs), 'median_error': round(float(np.median(errs)), 5)}
        log.append(f'head camera projection from the cache of this camera session, checked at {len(errs)} of '
                   f'{len(px)} pixels (median error {np.median(errs):.4f})')
        return True

    def _head_to_cache(self, info):
        """Store the projection with 8 well spread grid pixels that measured (farthest-point choice) as its check."""
        pix = [np.asarray(q, float) for q in (info.get('used_px') or [])]
        if self.head.P is None or len(pix) < 8:
            return
        chosen = [pix[0]]
        while len(chosen) < 8:
            chosen.append(max(pix, key=lambda q: min(float(np.linalg.norm(q - c)) for c in chosen)))
        try:
            os.makedirs(os.path.dirname(HEAD_CACHE), exist_ok=True)
            with open(HEAD_CACHE, 'w') as f:
                json.dump({'P': self.head.P.tolist(), 'table': list(self.head.table) if self.head.table else None,
                           'err': self.head.err, 'n': self.head.n, 'check_px': [q.round(4).tolist() for q in chosen],
                           'written': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=1)
        except OSError:
            pass

    def measure_at(self, X):
        """Measure what the head camera sees at the pixels of the robot-frame points X (whatever surface is there).
        None where the point is off the picture, behind the camera, or locate refuses."""
        X = np.atleast_2d(np.asarray(X, float))
        uv, front = self.head.project(X)
        pts = [[round(float(u), 4), round(float(v), 4)] for u, v in uv]
        use = [bool(f) and 0.02 <= p[0] <= 0.98 and 0.02 <= p[1] <= 0.98 for p, f in zip(pts, front)]
        got = iter(self.locate_list([p for p, k in zip(pts, use) if k]))
        return [next(got) if k else None for k in use]

    def view_dir(self, xy):
        """Horizontal unit vector from the head camera toward a point."""
        c = camera_centre(self.head.P)
        return horizontal_unit(np.array([xy[0] - c[0], xy[1] - c[1]]))

    def rim_circle(self, guess, rim_z, reach=0.054):
        """The rim of a standing cup: points on a polar grid around guess at the rim height that measure at that height
        (the inside and the table lie lower), with a circle fitted through them. Returns centre, radius, points."""
        a = np.array([guess[0], guess[1], rim_z - 0.002])
        radii = np.arange(0.006, reach + 1e-6, 0.008)
        pts = [a + np.array([r * math.cos(t), r * math.sin(t), 0.0])
               for r in radii for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        allm = [m for m in self.measure_at(pts) if m is not None and np.linalg.norm(m[:2] - a[:2]) < reach + 0.016]
        got = [m for m in allm if abs(m[2] - rim_z) < 0.006]
        self.last_handle = None
        self.last_rim_z = None
        self.last_rim_pts = []
        if len(got) < 5 and len(allm) >= 5:     # the rim is the top of a cup: try the band around the highest
            z_top = float(np.percentile([m[2] for m in allm], 90))     # measured points if it lies close by
            if abs(z_top - rim_z) < 0.015:
                rim_z = z_top
                got = [m for m in allm if abs(m[2] - rim_z) < 0.006]
        self.last_rim_pts = got
        if len(got) < 5:
            return None, None, len(got)
        c, r, inl = circle_fit([m[:2] for m in got])
        if c is None:
            return None, None, len(got)
        self.last_rim_z = float(np.median([m[2] for m, k in zip(got, inl) if k]))
        # the handle: points just outside the rim (4 to 35 mm) from the rim height down to 3 cm below it (a handle's
        # top often sits a little under the rim); the cup's own wall lies at the rim radius and is left out
        out = [m[:2] - c for m in allm if rim_z - 0.03 < m[2] < rim_z + 0.006
               and r + 0.004 < np.linalg.norm(m[:2] - c) < r + 0.035]
        if len(out) >= 2:
            ang = np.array([math.atan2(o[1], o[0]) for o in out])
            best = max(range(len(ang)), key=lambda i: int((np.abs(np.angle(np.exp(1j * (ang - ang[i])))) < 0.7).sum()))
            near = [o for o, t in zip(out, ang) if abs(np.angle(np.exp(1j * (t - ang[best])))) < 0.7]
            if len(near) >= 2:                 # a cluster in one direction (40 deg), not scattered noise
                d = np.mean(near, axis=0)
                self.last_handle = d / max(1e-9, np.linalg.norm(d))
        return c, float(r), int(inl.sum())

    def support_under(self, axis, radius, rim_z):
        """Height of the support under a standing cup: the lowest points measured on its wall or right at its foot
        (searched down the front of the cup and at its sides, within 1 cm outside the wall: a surface further out can
        be a lower one, e.g. the table in front of a drip tray), or else the table plane at that place."""
        v = self.view_dir(axis)
        perp = np.array([-v[1], v[0], 0.0])
        a = np.array([axis[0], axis[1], 0.0])
        pts = []
        floor = self.head.table_z(axis[0], axis[1]) - 0.01 if self.head.table is not None else rim_z - 0.14
        for k in range(1, 15):
            z = rim_z - 0.01 * k
            if z < floor:                  # below the table plane nothing can stand: no need to measure there
                break
            for off in (-radius * v, radius * 0.7 * perp - radius * 0.7 * v, -radius * 0.7 * perp - radius * 0.7 * v):
                pts.append(a + off + np.array([0.0, 0.0, z]))
        got = [m for m in self.measure_at(pts) if m is not None
               and radius - 0.008 < np.linalg.norm(m[:2] - a[:2]) < radius + 0.010 and m[2] < rim_z - 0.015]
        table = self.head.table_z(axis[0], axis[1]) if self.head.table is not None else None
        if got:
            zs = sorted(float(m[2]) for m in got)
            z = zs[min(1, len(zs) - 1)]                      # the second lowest: one stray edge pixel does not count
            if table is None or z > table - 0.005:
                return z, f'{len(got)} base points'
        if table is not None:
            return table, 'table plane'
        return None, 'nothing measured'

    def cup_at(self, axis, radius, rim_z, base_z):
        """Measure a cup expected to stand at axis: its rim points at the expected height. Returns a dict with the
        measured axis, rim height, whether it is upright, and how many rim points were seen."""
        v = self.view_dir(axis)
        perp = np.array([-v[1], v[0], 0.0])
        a = np.array([axis[0], axis[1], rim_z - 0.003])
        left, right, front = self.measure_at([a + radius * perp, a - radius * perp, a - radius * v])
        seen = [m for m in (left, right, front) if m is not None]
        near = [m for m in seen if abs(m[2] - rim_z) < UPRIGHT_TOL_M and np.linalg.norm(m[:2] - a[:2]) < radius + 0.02]
        out = {'rim_points': len(near), 'seen': len(seen)}
        if any(left is m for m in near) and any(right is m for m in near):
            ax = (left[:2] + right[:2]) / 2
            out.update(axis=ax, rim_z=float((left[2] + right[2]) / 2), upright=abs(left[2] - right[2]) < UPRIGHT_TOL_M)
        elif front is not None and any(front is m for m in near):
            out.update(axis=front[:2] + radius * v[:2], rim_z=float(front[2]), upright=True)
        else:
            out.update(axis=None, rim_z=None, upright=False)
        return out

    def known_object(self, axis):
        for o in self.placed:
            if np.linalg.norm(np.asarray(o['axis'][:2]) - np.asarray(axis[:2])) < 0.03:
                return o
        return None

    # ---------------------------------------------------------------- the robot's own arms in the head picture
    @staticmethod
    def arm_points(arm, q):
        """Origins of the arm's links from the lab's URDF model (shoulder, elbow, wrist, hand) and its grasp point."""
        p, _R, T = HR.L.ROBOT.tcp(arm, list(q))
        names = [f'openarm_{arm}_link{i}' for i in (2, 3, 4, 5, 6)] + [f'openarm_{arm}_ee_base_link']
        return np.array([T[n][:3, 3] for n in names] + [p])

    @staticmethod
    def arm_q(st, arm, key='joints_deg'):
        a = st['arms'][arm]
        return [math.radians(a[key][f'joint{i}']) for i in range(1, 8)]

    def sight_blocked(self, S, X):
        """How many sight lines from the head camera to the points X pass within ARM_R_M of the arm samples S (the
        last 2 cm before each point do not count: the hand may stand next to what it handles)."""
        C = camera_centre(self.head.P)
        n = 0
        for x in np.atleast_2d(np.asarray(X, float)):
            v = x - C
            L = float(np.linalg.norm(v))
            if L > 0.05 and seg_dist(S, C, C + v * (L - 0.02) / L).min() < ARM_R_M:
                n += 1
        return n

    def blocking(self, X, st, arms=('left', 'right')):
        """{arm: number of the sight lines to X its links block}, from the measured joint angles."""
        out = {}
        for arm in arms:
            k = self.sight_blocked(polyline_samples(self.arm_points(arm, self.arm_q(st, arm))), X)
            if k:
                out[arm] = k
        return out

    def on_arm(self, pts, st):
        """Arms on whose links a measured point lies (within ARM_R_M + 2 cm of the line through their origins)."""
        P = [np.asarray(p, float) for p in pts if p is not None]
        out = []
        for arm in ('left', 'right'):
            S = polyline_samples(self.arm_points(arm, self.arm_q(st, arm)))
            if any(np.linalg.norm(S - p, axis=1).min() < ARM_R_M + 0.02 for p in P):
                out.append(arm)
        return out

    def off_arms(self, pts, st=None):
        """The measured points that lie on neither arm (nor on what a hand holds): obstacles are things in the
        scene, not the robot."""
        st = st or self.state()
        S = [polyline_samples(self.arm_points(a, self.arm_q(st, a))) for a in ('left', 'right')]
        return [p for p in pts if p is not None and all(np.linalg.norm(s - p, axis=1).min() >= ARM_R_M + 0.02 for s in S)]

    def behind(self, pts, d=0.10):
        """Points d beyond measured points along their sight lines (a sight line to them passes the measured
        surface)."""
        C = camera_centre(self.head.P)
        return [C + (p - C) * (np.linalg.norm(p - C) + d) / np.linalg.norm(p - C) for p in pts if p is not None]

    def observe_spot(self, arm, X, st):
        """Spots beside the arm's own shoulder that the lab's planner reaches in a straight line from the hand (planned
        offline with the lab's own trajectory.plan, keeping the hand's orientation) and where no link of this arm blocks
        the sight lines to X. Nearest to the hand first, at most 3."""
        a = st['arms'][arm]
        q0 = list(self.arm_q(st, arm, 'goal_deg'))           # the lab's planner starts from the goal
        lo = np.radians([a['limits_deg'][f'joint{i}'][0] for i in range(1, 8)])
        hi = np.radians([a['limits_deg'][f'joint{i}'][1] for i in range(1, 8)])
        vmax = float(st.get('max_joint_speed_rad_s') or 1.5)
        p0, _R0, T = HR.L.ROBOT.tcp(arm, q0)
        sh = T[f'openarm_{arm}_link2'][:3, 3]
        s = 1.0 if sh[1] >= 0 else -1.0
        cands = [sh + np.array([dx, s * dy, dz]) for dx in OBSERVE_DX for dy in OBSERVE_DY_OUT for dz in OBSERVE_DZ]
        cands.sort(key=lambda c: float(np.linalg.norm(c - p0)))
        out = []
        for c in cands:
            try:
                plan = HR.L.trajectory.plan(HR.L.ROBOT, arm, q0, lo, hi, [{'xyz': [float(v) for v in c]}],
                                            OBSERVE_SPEED_CM_S / 100.0, vmax, None)
            except HR.L.trajectory.PlanError:
                continue
            q = plan['ticks'][-1][0] if plan['ticks'] else q0
            if self.sight_blocked(polyline_samples(self.arm_points(arm, q)), X) == 0:
                out.append(c)
                if len(out) == 3:
                    break
        return out

    def plan_ok(self, arm, st, waypoints, speed=0.08):
        """Whether the lab's planner (its own trajectory.plan, run offline from the arm's goal) accepts the waypoints
        ({'xyz': [...], 'rpy_deg': [...] relative to the start orientation})."""
        a = st['arms'][arm]
        lo = np.radians([a['limits_deg'][f'joint{i}'][0] for i in range(1, 8)])
        hi = np.radians([a['limits_deg'][f'joint{i}'][1] for i in range(1, 8)])
        try:
            HR.L.trajectory.plan(HR.L.ROBOT, arm, list(self.arm_q(st, arm, 'goal_deg')), lo, hi, waypoints, speed,
                                 float(st.get('max_joint_speed_rad_s') or 1.5), None)
            return True
        except HR.L.trajectory.PlanError:
            return False

    def clear_view(self, X, log, arms=('left', 'right'), st=None, min_blocked=1):
        """An arm whose links stand between the head camera and at least min_blocked of the points X moves aside to a
        spot beside its shoulder (a straight line the lab's planner accepts). Returns the arms moved. Skills measure
        first and call this only when the measurement failed, or before a measurement that must see a whole region."""
        st = st or self.state()
        moved = []
        blk = {k: v for k, v in self.blocking(X, st, arms).items() if v >= min_blocked}
        for arm in sorted(blk, key=lambda k: -blk[k]):
            done = False
            for spot in self.observe_spot(arm, X, st):
                holding = bool((st['arms'][arm].get('gripper') or {}).get('holding'))
                _r, txt, js = self.T('execute_trajectory', arm=arm, waypoints=[{'xyz_m': [float(v) for v in spot]}],
                                     speed_cm_s=OBSERVE_SPEED_HOLDING_CM_S if holding else OBSERVE_SPEED_CM_S,
                                     look_after=False)
                res = self.result(js, arm) or txt
                log.append(f'the {arm} arm stood between the head camera and {blk[arm]} of {len(X)} points; moved '
                           f'aside to ({spot[0]:.2f}, {spot[1]:.2f}, {spot[2]:.2f}) m: {res[:70]}')
                if not HR.refused(txt):
                    done = True
                    break
            if done:
                moved.append(arm)
                st = self.state()
            else:
                log.append(f'the {arm} arm stands between the head camera and {blk[arm]} of {len(X)} points; no spot '
                           'beside its shoulder clears them')
        return moved

    def ray_at(self, point):
        """Camera centre and unit direction of the line of sight through a head-picture point."""
        C = camera_centre(self.head.P)
        d = np.linalg.solve(self.head.P[:, :3], np.array([point[0], point[1], 1.0]))
        d = d / np.linalg.norm(d)
        if d @ (np.linalg.solve(self.head.P[:, :3], np.array([0.5, 0.5, 1.0]))) < 0:
            d = -d
        return C, d

    def point_on_face(self, point, log):
        """A point locate cannot measure (outside the right eye's picture, or a plain patch): the face plane is fitted
        through points measured beside it, further inside the picture (to its right, up to 0.12 picture widths, three
        rows), and the point's line of sight is cut with that plane. Returns the point and the face normal (toward the
        camera), or None, None."""
        px = [[point[0] + du, point[1] + dv] for du in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12) for dv in (-0.02, 0.0, 0.02)]
        px = [q for q in px if 0.02 <= q[0] <= 0.98 and 0.02 <= q[1] <= 0.98]
        got = [m for m in self.locate_list(px) if m is not None]
        if len(got) < 4:
            log.append(f'button point not measurable; only {len(got)} points measured beside it')
            return None, None
        P = np.asarray(got)
        best = None
        rng = np.random.default_rng(0)
        for _ in range(200):                 # the plane that carries the most of them within 3 mm
            idx = rng.choice(len(P), 3, replace=False)
            nn = np.cross(P[idx[1]] - P[idx[0]], P[idx[2]] - P[idx[0]])
            if np.linalg.norm(nn) < 1e-9:
                continue
            nn = nn / np.linalg.norm(nn)
            inl = np.abs((P - P[idx[0]]) @ nn) < 0.003
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 4:
            log.append('button point not measurable; the points beside it lie on no common face')
            return None, None
        c, nrm, rms = plane_fit(P[best])
        C, d = self.ray_at(point)
        if nrm @ (C - c) < 0:
            nrm = -nrm
        den = float(nrm @ d)
        if abs(den) < 0.2:
            log.append('button point not measurable; the face is seen too obliquely')
            return None, None
        B = C + float(nrm @ (c - C)) / den * d
        if np.min(np.linalg.norm(P[best] - B, axis=1)) > 0.12:
            log.append('button point not measurable; the face beside it is too far from its line of sight')
            return None, None
        log.append(f'button point outside what locate measures: taken on the face plane fitted at {int(best.sum())} '
                   f'points beside it (rms {rms * 1000:.1f} mm), normal ({nrm[0]:.2f}, {nrm[1]:.2f}, {nrm[2]:.2f})')
        return B, nrm

    @staticmethod
    def ring(centre, z, radius, n=8):
        return [np.array([centre[0] + radius * math.cos(t), centre[1] + radius * math.sin(t), z])
                for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]

    # ---------------------------------------------------------------- skill_pick
    def pick(self, points, arm=None, cup=None, lift_cm=6.0, axis_xyz=None):
        log = []
        if not self.ensure_head(log):
            return False, ('NOT DONE: the head camera projection could not be fitted from locate (too few measurable '
                           'points in the head picture).'), log, None
        radius = None
        if axis_xyz is not None:
            try:
                axis, rim_z = np.array([float(axis_xyz[0]), float(axis_xyz[1])]), float(axis_xyz[2])
            except (TypeError, ValueError, IndexError):
                return False, 'NOT DONE: axis_xyz_m must be [x, y, rim height] in metres', log, None
        else:
            if not isinstance(points, list) or not 2 <= len(points) <= 3 or not all(
                    isinstance(p, (list, tuple)) and len(p) == 2 for p in points):
                return False, ('NOT DONE: give 2 or 3 points on the rim in the head picture: its left end, its right '
                               'end and, if you can, its front point (nearest the robot)'), log, None
            meas = self.locate_list([list(map(float, p)) for p in points])
            got = [m for m in meas if m is not None]
            log.append(f'locate: {len(got)} of {len(points)} rim points measured')
            if not got:
                return False, ('NOT DONE: locate measured none of the rim points. Mark points on the top edge of the '
                               'rim, not on the background.'), log, None
            st = self.state()
            if self.on_arm(got, st) and self.clear_view(self.behind(got), log, st=st):
                meas = self.locate_list([list(map(float, p)) for p in points])     # the same pixels, arm out of the way
                got = [m for m in meas if m is not None]
                log.append(f'locate again: {len(got)} of {len(points)} rim points measured')
                if not got:
                    return False, ('NOT DONE: with the arm out of the way, locate measured none of the rim points. '
                                   'Look at the head picture again and mark the rim.'), log, None
            top = max(m[2] for m in got)
            rim = [m for m in got if m[2] > top - 0.01]            # points lower than the top are not on the rim
            rim_z = float(np.mean([m[2] for m in rim]))
            axis = np.mean([m[:2] for m in rim], axis=0)
            axis = axis + 0.02 * self.view_dir(axis)[:2]           # the visible rim points lie on its near half
        c, r, n_rim = self.rim_circle(axis, rim_z)
        if c is None and self.clear_view(self.ring(axis, rim_z, 0.04) + [np.array([axis[0], axis[1], rim_z])], log):
            c, r, n_rim = self.rim_circle(axis, rim_z)          # an arm hid the rim: measured again
        if c is None:
            return False, (f'NOT DONE: no cup rim was found at z {rim_z:.3f} m around that point ({n_rim} rim points '
                           'measured). Point at the top edge of the rim (left end, right end, front point).'), log, None
        axis, radius = c, r
        log.append(f'rim circle from {n_rim} measured rim points: centre ({axis[0]:.3f}, {axis[1]:.3f}) m, radius '
                   f'{radius * 100:.1f} cm')
        base_z, how = self.support_under(axis, radius, rim_z)
        if base_z is None:
            return False, ('NOT DONE: neither the base of the cup nor the table around it could be measured.'), log, None
        n = how
        h = rim_z - base_z
        log.append(f'cup measured: axis ({axis[0]:.3f}, {axis[1]:.3f}) m, rim z {rim_z:.3f} m, base z {base_z:.3f} m '
                   f'({n}), height {h * 100:.1f} cm, width {2 * radius * 100:.1f} cm')
        if h < 2 * PAD_HALF_M + 0.01:
            return False, (f'NOT DONE: the rim points are only {h * 100:.1f} cm above where the cup stands. They are '
                           'probably on the side of the cup or on the table. Point at the top edge of the rim: its '
                           'left end, its right end and its front point. Nothing moved.'), log, None
        if 2 * radius > GRIP_MAX_WIDTH_M:
            return False, (f'NOT DONE: the cup is {2 * radius * 100:.1f} cm wide; the fingers open to '
                           f'{GRIP_MAX_WIDTH_M * 100:.0f} cm. Nothing moved.'), log, None
        # mid height, but high enough that the gripper body (3.2 cm below the grasp point, behind it) clears the
        # surface the cup stands on, and low enough that the pads stay under the rim
        above = min(max(GRASP_FRACTION * h, BODY_BELOW_GP_M + 0.004, PAD_HALF_M + 0.004), h - PAD_HALF_M - 0.004)
        grip_z = base_z + above
        yaws = list(HR.APPROACH_YAWS)
        if self.last_handle is not None:       # keep the handle away from the fingers and from the palm
            hd = self.last_handle

            def score(yaw):
                d = HR.horizontal(yaw)[:2]
                perp = np.array([-d[1], d[0]])
                return abs(hd @ perp) + 0.5 * max(0.0, -(hd @ d))
            yaws.sort(key=score)
            log.append(f'handle toward ({hd[0]:.2f}, {hd[1]:.2f}); approach angles tried in the order {yaws}')
        # the hand's way in: nothing standing in the strip it sweeps (fingers, palm and wrist, from the pre-grasp
        # point to the grasp), the cup and its handle (3.5 cm beyond the rim) left out; the first two clear angles in
        # the order above are used
        clear, blocked = [], []
        strips = []
        for yaw in yaws:
            d = HR.horizontal(yaw)
            g = np.array([axis[0], axis[1], base_z]) - HR.PAD * d
            strips.append((g, g - (HR.PRE_BACK + HAND_BACK_M) * d, HAND_HALF_W_M + 0.005))
        found = self.strips_obstacles(strips, base_z)          # all approach angles in one measurement
        for yaw, obst in zip(yaws, found):
            hit = [m for m in obst if np.linalg.norm(m[:2] - axis) > radius + 0.035 and m[2] < grip_z + HAND_ABOVE_GP_M]
            if hit:
                blocked.append(yaw)
                log.append(f'approach yaw {yaw:+.0f}: something up to {(max(m[2] for m in hit) - base_z) * 100:.1f} cm '
                           'tall stands where the hand would come in')
            else:
                clear.append(yaw)
                if len(clear) == 2:
                    break
        if not clear:
            return False, ('NOT DONE: from every approach angle the hand would sweep through something standing next to '
                           'the cup (measured). Nothing moved; move that object away first.'), log, None
        yaws = clear + [y for y in yaws if y not in clear and y not in blocked]
        use = arm if arm in ('left', 'right') else ('left' if axis[1] >= 0 else 'right')
        if use in self.parked and not self._go_ready(use, log):   # skills start from the ready posture
            return False, self.BLOCKED_READY, log, use
        ok, text, glog, arm = self._grasp(axis, grip_z + HR.GRIP_BELOW_TOP, {'radius': radius, 'height': h}, arm,
                                          lift_cm, log, base_z, yaws, via=True)
        if arm in self.held:
            self.held[arm].update(radius=radius, height=h, grip_above_bottom=above, offset=(HR.PAD, 0.0))
        if ok and any(('stopped_short' in x or 'blocked' in x) for x in glog):   # the grasp met something: where
            above = self._in_hand(arm, h, radius, above, glog) or above         # does the cup sit in the hand?
        if ok:
            text += (f'. Measured: height {h * 100:.1f} cm, width {2 * radius * 100:.1f} cm, rim at z {rim_z:.3f} m; '
                     f'held {above * 100:.1f} cm above its base')
        return ok, text, glog, arm

    def _in_hand(self, arm, h, radius, above0, log):
        """After the lift: where the cup sits in the hand, from its rim measured again (a grasp that met something or
        slipped holds the cup off the fingers' centre). Stored with the held cup as the axis offset from the grasp
        point along and across the fingers and the grasp height above its base, which skill_place uses."""
        st = self.state()
        gp = np.array(st['arms'][arm]['grasp_point_m'], float)
        d = horizontal_unit(-HR.hand_R(arm, st)[:, 2])
        perp = np.array([-d[1], d[0], 0.0])
        z_exp = gp[2] + (h - above0)                     # the rim, if the cup sits where it was grasped
        guess = gp[:2] + HR.PAD * d[:2]
        c, r, n = self.rim_circle(guess, z_exp, reach=0.06)
        if c is None or abs(r - radius) > 0.008 or self.last_rim_z is None:
            pts = getattr(self, 'last_rim_pts', []) or []
            c, n = circle_fit_r([m[:2] for m in pts], radius, guess) if len(pts) >= 5 else (None, 0)
            if c is None:                       # the hand hides the near half of the rim: the known radius helps
                log.append(f'in the hand: the rim was not measurable ({len(pts)} points at its height); the cup is '
                           f'taken to sit {HR.PAD * 100:.1f} cm ahead of the grasp point')
                return None
            self.last_rim_z = float(np.median([m[2] for m in pts]))
        off = c - gp[:2]
        a, b = float(off @ d[:2]), float(off @ perp[:2])
        above = float(gp[2] - (self.last_rim_z - h))
        if n < IN_HAND_MIN_POINTS or not (abs(a - HR.PAD) < 0.015 and abs(b) < 0.015 and 0.0 < above < h):
            log.append(f'in the hand: rim reading not trusted ({n} rim points; axis {a * 100:.1f} cm ahead, '
                       f'{b * 100:+.1f} cm aside, grasp {above * 100:.1f} cm above the base); the cup is taken to sit '
                       f'{HR.PAD * 100:.1f} cm ahead of the grasp point')
            return None
        self.held[arm].update(offset=(a, b), grip_above_bottom=above)
        log.append(f'in the hand (rim measured again at {n} points): the cup axis sits {a * 100:.1f} cm ahead of the '
                   f'grasp point and {b * 100:+.1f} cm to its side, grasped {above * 100:.1f} cm above its base')
        return above

    # ---------------------------------------------------------------- regions
    def ray_to_table(self, point):
        """Where the line of sight through a head-picture point meets the table plane (for plain table, which locate
        cannot measure)."""
        if self.head.table is None:
            return None
        C = camera_centre(self.head.P)
        d = np.linalg.solve(self.head.P[:, :3], np.array([point[0], point[1], 1.0]))
        a, b, c = self.head.table
        n = np.array([-a, -b, 1.0])                   # the plane: n . X = c
        den = n @ d
        if abs(den) < 1e-9:
            return None
        lam = (c - n @ C) / den
        return C + lam * d if lam > 0 else None

    def region(self, centre, z_hint, radius, ring=None):
        """Measure a disk around centre at the expected support height: support samples (near z_hint), obstacle
        points (higher than the support by 1 cm or more, inside the disk) and drop points (lower: an edge)."""
        ring = ring or (radius + FREE_MARGIN_M)
        c = np.array([centre[0], centre[1], z_hint])
        pts = [c] + [c + np.array([r * math.cos(t), r * math.sin(t), 0.0])
                     for r in (0.5 * ring, ring) for t in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
        got = self.off_arms(self.measure_at(pts))
        inside = [m for m in got if np.linalg.norm(m[:2] - c[:2]) <= ring + 0.005]
        support = [m for m in inside if abs(m[2] - z_hint) < FLAT_TOL_M]
        sz = float(np.median([m[2] for m in support])) if support else z_hint
        obst = [m for m in inside if m[2] > sz + 0.01]
        drop = [m for m in inside if m[2] < sz - 0.01 and np.linalg.norm(m[:2] - c[:2]) <= radius]
        flat = (np.ptp([m[2] for m in support]) <= FLAT_TOL_M) if len(support) > 1 else True
        return {'support_z': sz, 'support_n': len(support), 'obstacles': obst, 'drops': drop, 'flat': bool(flat),
                'seen': len(got)}

    def strip_obstacles(self, a, b, half_w, z_base, exclude=None, exclude_r=0.0):
        """Measured points higher than z_base + 1 cm in the band of half width half_w along the segment a -> b
        (robot frame, xy), seen at the support height. Points near exclude (the holding hand) are ignored."""
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        L = max(1e-6, np.linalg.norm(b - a))
        u = (b - a) / L
        perp = np.array([-u[1], u[0]])
        pts = []
        for s in np.arange(0.0, L + 1e-6, 0.03):
            for w in (-half_w, 0.0, half_w):
                p = a + s * u + w * perp
                pts.append([p[0], p[1], z_base])
        out = []
        for m in self.off_arms(self.measure_at(pts)):
            if m[2] < z_base + 0.01:
                continue
            rel = m[:2] - a
            along, across = rel @ u, abs(rel @ perp)
            if -0.01 <= along <= L + 0.01 and across <= half_w + 0.005:
                if exclude is not None and np.linalg.norm(m - np.asarray(exclude)) < exclude_r:
                    continue
                out.append(m)
        return out

    def strips_obstacles(self, strips, z_base, exclude=None, exclude_r=0.0):
        """strip_obstacles for several strips (a, b, half_w) from ONE measurement: the sample points of all strips,
        points within 1.5 cm of one already taken dropped, measured together (8 a call), then each strip keeps the
        measured points inside it. Returns one obstacle list per strip."""
        pts = []
        for a, b, half_w in strips:
            a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
            L = max(1e-6, float(np.linalg.norm(b - a)))
            u = (b - a) / L
            perp = np.array([-u[1], u[0]])
            for s_ in np.arange(0.0, L + 1e-6, 0.03):
                for w in (-half_w, 0.0, half_w):
                    q = a + s_ * u + w * perp
                    if all(np.linalg.norm(q - np.asarray(o[:2])) > 0.015 for o in pts):
                        pts.append([q[0], q[1], z_base])
        meas = [m for m in self.off_arms(self.measure_at(pts)) if m[2] >= z_base + 0.01
                and not (exclude is not None and np.linalg.norm(m - np.asarray(exclude)) < exclude_r)]
        out = []
        for a, b, half_w in strips:
            a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
            L = max(1e-6, float(np.linalg.norm(b - a)))
            u = (b - a) / L
            perp = np.array([-u[1], u[0]])
            keep = []
            for m in meas:
                rel = m[:2] - a
                if -0.01 <= rel @ u <= L + 0.01 and abs(rel @ perp) <= half_w + 0.005:
                    keep.append(m)
            out.append(keep)
        return out

    def note_attempt(self, key, ok):
        n = self.attempts.get(key, 0) + (0 if ok else 1)
        self.attempts[key] = n
        return n

    # ---------------------------------------------------------------- skill_place
    def _target_from_points(self, points, log):
        meas = self.locate_list([list(map(float, p)) for p in points])
        pts = []
        for p, m in zip(points, meas):
            if m is None:
                m = self.ray_to_table(p)                 # plain table: where the line of sight meets the table plane
                if m is not None:
                    log.append(f'point {p} on plain surface: taken on the table plane at z {m[2]:.3f} m')
            if m is not None:
                pts.append(m)
        if not pts:
            return None, None
        return np.mean([m[:2] for m in pts], axis=0), float(np.median([m[2] for m in pts]))

    def place(self, points=None, arm=None, retreat='back', target_xyz=None, tol_cm=None):
        log = []
        if not self.ensure_head(log):
            return False, 'NOT DONE: the head camera projection could not be fitted from locate.', log, arm
        st = self.state()
        if arm not in ('left', 'right'):
            arm = next((a for a in ('left', 'right') if st['arms'][a]['gripper'].get('holding')), None)
        if arm is None:
            return False, 'NOT DONE: no hand holds anything (HOLDING); pick the cup first.', log, None
        cup = self.held.get(arm)
        if not cup or 'radius' not in cup:
            return False, ('NOT DONE: the size of the held cup is unknown (it was not picked with skill_pick); pick it '
                           'with skill_pick first.'), log, arm
        r, h, gab = cup['radius'], cup['height'], cup['grip_above_bottom']
        o_a, o_b = cup.get('offset') or (HR.PAD, 0.0)

        def ahead(d):            # the cup axis relative to the grasp point, for the fingers pointing along d
            return o_a * d + o_b * np.array([-d[1], d[0], 0.0])
        tol = float(tol_cm) / 100.0 if tol_cm else PLACE_TOL_M
        if target_xyz is not None:
            try:
                target, z_hint = np.array([float(target_xyz[0]), float(target_xyz[1])]), float(target_xyz[2])
            except (TypeError, ValueError, IndexError):
                return False, 'NOT DONE: target_xyz_m must be [x, y, z of the surface] in metres', log, arm
        else:
            if not isinstance(points, list) or not 1 <= len(points) <= 4:
                return False, 'NOT DONE: give 1 to 4 points on the surface where the cup should stand, or target_xyz_m', log, arm
            target, z_hint = self._target_from_points(points, log)
            if target is None:
                return False, 'NOT DONE: none of the target points could be measured.', log, arm
        key = (round(target[0] / 0.02), round(target[1] / 0.02))
        if self.attempts.get(key, 0) >= MAX_ATTEMPTS:
            return False, (f'NOT DONE: {MAX_ATTEMPTS} placements at this target failed already. Stop and report what '
                           'the cameras show; do not nudge the cup with single moves.'), log, arm
        # 1. the target region: support, flat, free, no edge under the footprint (shifted up to 3 cm if needed).
        #    Measured first; only when nothing of the support can be measured does an arm in the way move aside (a
        #    holding arm slowly) and the region is measured again. Points on the arms are dropped either way.
        cand, reg, cleared, k = np.array(target, float), None, False, 0
        while k < 3:
            reg = self.region(cand, z_hint, r)
            if reg['support_n'] == 0 and self.head.table is not None:
                tz = self.head.table_z(cand[0], cand[1])
                if abs(tz - z_hint) < FLAT_TOL_M:       # plain table: locate refuses it, the fitted plane stands in
                    reg['support_z'], reg['plain_table'] = tz, True
            if reg['support_n'] == 0 and not reg.get('plain_table'):
                if not cleared and self.clear_view(self.ring(cand, z_hint, r + FREE_MARGIN_M) + [np.r_[cand, z_hint]],
                                                   log):
                    cleared, st = True, self.state()
                    continue                            # measured again with the arm aside
                return False, ('NOT DONE: nothing of the surface at the target could be measured (locate refused every '
                               'point there, and it is not the table). Nothing moved; the cup is still held. Mark '
                               'points on a part of that surface with some texture, or choose another spot.'), log, arm
            k += 1
            if reg['flat'] and not reg['obstacles'] and not reg['drops']:
                break
            push = np.zeros(2)
            if reg['obstacles']:
                push += cand - np.mean([m[:2] for m in reg['obstacles']], axis=0)
            if reg['drops']:
                push -= np.mean([m[:2] for m in reg['drops']], axis=0) - cand
            if np.linalg.norm(push) < 1e-6:
                break
            cand = cand + 0.015 * push / np.linalg.norm(push)
        if reg['obstacles'] or reg['drops'] or not reg['flat']:
            what = []
            if reg['obstacles']:
                top = max(m[2] for m in reg['obstacles']) - reg['support_z']
                what.append(f'something up to {top * 100:.1f} cm tall stands within {(r + FREE_MARGIN_M) * 100:.1f} cm')
            if reg['drops']:
                what.append("the surface ends under the cup's footprint (an edge)")
            if not reg['flat']:
                what.append('the surface is not flat')
            return False, ('NOT DONE: the target region is not usable: ' + '; '.join(what) + '. Nothing moved; the cup '
                           'is still held. Choose another spot.'), log, arm
        shifted = float(np.linalg.norm(cand - target))
        if shifted > 1e-6:
            log.append(f'target shifted {shifted * 100:.1f} cm to a free, flat spot')
        target, sz = cand, reg['support_z']
        how = ('the fitted table plane (plain table)' if reg.get('plain_table') else
               f"measured at {reg['support_n']} points")
        log.append(f"target ({target[0]:.3f}, {target[1]:.3f}) m, support z {sz:.3f} m from {how}, free within "
                   f"{(r + FREE_MARGIN_M) * 100:.1f} cm")
        # 2. hand clearance at the target, for the approach angles
        R0 = HR.hand_R(arm, st)
        d_now = horizontal_unit(-R0[:, 2])
        yaw_now = math.degrees(math.atan2(d_now[1], d_now[0]))
        gp_now = np.array(st['arms'][arm]['grasp_point_m'])
        release_z = sz + gab + 0.005
        clear_yaws = []
        dyaws = (0.0, 20.0, -20.0, 35.0, -35.0)
        strips = []
        for dyaw in dyaws:
            d = HR.horizontal(yaw_now + dyaw)
            g = np.r_[target, 0.0] - ahead(d)
            strips.append((g, g - HAND_BACK_M * d, HAND_HALF_W_M))
        for dyaw, obst in zip(dyaws, self.strips_obstacles(strips, sz, gp_now, 0.12)):   # one measurement
            hit = [m for m in obst if release_z - HAND_BELOW_GP_M - 0.005 < m[2] < release_z + HAND_ABOVE_GP_M]
            if not hit:
                clear_yaws.append(dyaw)
        if not clear_yaws:
            return False, ('NOT DONE: from every approach angle the hand would come down on something next to the '
                           'target (measured under the hand). Nothing moved; move that object first or choose another '
                           'spot.'), log, arm
        # 3. carry height from what lies along the way (cup band and hand band)
        cup_now = gp_now[:2] + ahead(d_now)[:2]
        along, hand_way = self.strips_obstacles(
            [(cup_now, target, r + 0.01),
             (gp_now, np.r_[target, 0.0] - ahead(HR.horizontal(yaw_now + clear_yaws[0])), HAND_HALF_W_M)],
            sz, gp_now, 0.15)                                    # cup band and hand band in one measurement
        top_cup = max([m[2] for m in along] + [sz])
        top_hand = max([m[2] for m in hand_way] + [sz])
        hover_z = max(top_cup + gab + CLEAR_M, top_hand + HAND_BELOW_GP_M + CLEAR_M, release_z + 0.02)
        log.append(f'carry height: grasp point at z {hover_z:.3f} m (highest thing on the way {(top_cup - sz) * 100:.1f} '
                   f'cm under the cup, {(top_hand - sz) * 100:.1f} cm under the hand, {len(along) + len(hand_way)} points)')
        # 4. carry: every way is planned first with the lab's own planner (offline, nothing moves), and only a way the
        #    planner accepts is driven; the turned ones turn the hand while rising 4 cm at 2 cm/s (a fast turn throws
        #    the cup out)
        done, res_txt, d = False, '', d_now
        for dyaw in clear_yaws:
            d = HR.horizontal(yaw_now + dyaw)
            rpy = None if dyaw == 0 else HR.rpy_between(R0, HR.target_R(R0, d))
            g = np.r_[target, hover_z] - ahead(d)
            rot = {'rpy_deg': rpy} if rpy is not None else {}
            lift_xyz = [float(gp_now[0]), float(gp_now[1]), float(max(gp_now[2], hover_z) + 0.04)]
            first = [{'xyz': lift_xyz, **rot}] if rpy is not None else []
            start_z = lift_xyz[2] if rpy is not None else float(gp_now[2])
            top = max(start_z, float(g[2])) + 0.03
            direct = self.plan_ok(arm, st, first + [{'xyz': [float(v) for v in g], **rot}])
            upfirst = direct or self.plan_ok(arm, st, first + [{'xyz': [lift_xyz[0], lift_xyz[1], top], **rot},
                                                              {'xyz': [float(v) for v in g], **rot}])
            if not upfirst:
                log.append(f'carry (yaw {dyaw:+.0f}): the lab planner refuses every way there (planned before moving)')
                continue
            if rpy is not None:
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', lift_xyz)), 2, rpy)
                log.append(f'turn the hand {dyaw:+.0f} deg while rising: {res_txt[:90]}')
                if not ok:
                    continue
                if 'HOLDING' not in res_txt:
                    self.held.pop(arm, None)
                    return False, 'NOT DONE: the cup slipped out while the hand turned (gripper closed on nothing).', log, arm
                st = self.state()
                R0 = HR.hand_R(arm, st)
                gp_now = np.array(st['arms'][arm]['grasp_point_m'])
                rpy = None
            if direct:
                speed = 5 if math.dist(gp_now, g) > HR.LONG_CARRY_M else HR.SPEED['carry']
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', g)), speed)
                log.append(f'carry (yaw {dyaw:+.0f}): {res_txt[:110]}')
                if ok:
                    done = True
                    break
            _r, txt, js = self.T('execute_trajectory', arm=arm, waypoints=[
                {'xyz_m': [float(gp_now[0]), float(gp_now[1]), float(max(gp_now[2], g[2]) + 0.03)]},
                {'xyz_m': [float(v) for v in g]}], speed_cm_s=HR.SPEED['carry'])
            res_txt = self.result(js, arm) or txt
            log.append(f'carry up first (yaw {dyaw:+.0f}): {res_txt[:110]}')
            if not HR.refused(txt):
                done = True
                break
        if not done:
            other = 'right' if arm == 'left' else 'left'
            return False, (f'NOT DONE: the {arm} arm cannot carry the cup there (the lab planner refuses every way: out '
                           f'of reach or near a singularity); the cup is still held. If the target lies on the other '
                           f'side of the robot, set the cup down where both arms reach and pick it again with '
                           f'arm="{other}".'), log, arm
        if 'HOLDING' not in res_txt:
            self.held.pop(arm, None)
            return False, 'NOT DONE: the cup was lost on the way (gripper closed on nothing).', log, arm
        # 5. set down, release, back off and lift out of the camera's view
        ok, res_txt, _ = self.move(arm, {'z': release_z}, HR.SPEED['lower'])
        log.append(f'lower: {res_txt[:110]}')
        self.T('set_gripper', arm=arm, open_fraction=1.0, look_after=False)
        self.T('move_grasp_point', arm=arm, dz_cm=7.0, frame='gripper')
        self.move(arm, {'z': float(self.state()['arms'][arm]['grasp_point_m'][2]) + 0.06}, HR.SPEED['retreat'])
        if retreat == 'ready':
            self._go_ready(arm, log)
        self.held.pop(arm, None)
        # 6. measure where the cup stands: its rim at the target, else anywhere within 8 cm of it (arms out of the
        #    head camera's way first)
        def look_for_cup():
            seen = self.cup_at(target, r, sz + h, sz)
            if seen['axis'] is None:
                c2, r2, n2 = self.rim_circle(target, sz + h, reach=0.08)
                if c2 is not None and abs(r2 - r) < 0.008:
                    seen = {'axis': c2, 'rim_z': sz + h, 'upright': True, 'rim_points': n2, 'seen': n2}
            return seen
        seen = look_for_cup()
        if seen['axis'] is None and self.clear_view(self.ring(target, sz + h - 0.003, r) + [np.r_[target, sz + h]], log):
            seen = look_for_cup()                       # an arm hid the cup: measured again with the arm aside
        if seen['axis'] is None:
            n = self.note_attempt(key, False)
            return False, (f'NOT DONE: after letting go, no upright cup rim was found within 8 cm of the target at the '
                           f'height an upright cup would have. It probably tipped over. Look at the head picture. '
                           f'Attempt {n} of {MAX_ATTEMPTS}.'), log, arm
        err = float(np.linalg.norm(seen['axis'] - target))
        rec = {'axis': seen['axis'], 'rim_z': seen['rim_z'], 'base_z': sz, 'radius': r, 'height': h}
        self.placed = [o for o in self.placed if np.linalg.norm(np.asarray(o['axis']) - seen['axis']) > 0.03] + [rec]
        where = (f"measured afterwards: the cup stands {'upright' if seen['upright'] else 'TILTED'} at "
                 f"[{seen['axis'][0]:.3f}, {seen['axis'][1]:.3f}] m, rim at z {seen['rim_z']:.3f} m, {err * 100:.1f} cm "
                 f"from the target" + (f" (the target was moved {shifted * 100:.1f} cm from the asked spot to a free, "
                                       f"flat spot)" if shifted > 1e-6 else ''))
        if err > tol or not seen['upright']:
            n = self.note_attempt(key, False)
            nxt = ('Re-pick it with skill_pick(axis_xyz_m) and place it again with skill_place.' if n < MAX_ATTEMPTS
                   else 'Stop and report; no more attempts at this target.')
            return False, (f'NOT DONE: placement missed ({where}; tolerance {tol * 100:.1f} cm). Attempt {n} of '
                           f'{MAX_ATTEMPTS}. {nxt} Do not nudge it with single moves.'), log, arm
        self.note_attempt(key, True)
        return True, (f'placed: {where}. For skill_pick use axis_xyz_m = [{seen["axis"][0]:.3f}, {seen["axis"][1]:.3f}, '
                      f'{seen["rim_z"]:.3f}].'), log, arm

    # ---------------------------------------------------------------- skill_press
    def head_picture(self):
        lres = self.sim.tool('look', {'slots': [1], 'max_width': 320})
        return next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)

    @staticmethod
    def picture_change(before, after, centre):
        """Pixels near centre (picture fractions) whose colour changed: a light, a display or a moving part. Colour
        (chroma) is compared rather than brightness, so a grey hand that moved by a pixel does not count."""
        try:
            from PIL import Image
            a = np.asarray(Image.open(before).convert('RGB'), dtype=np.int16)
            b = np.asarray(Image.open(after).convert('RGB'), dtype=np.int16)
        except Exception:
            return None
        if a.shape != b.shape:
            return None
        h, w, _ = a.shape
        u0, v0 = centre
        x0, x1 = int(max(0, (u0 - CHANGE_WIN[0]) * w)), int(min(w, (u0 + CHANGE_WIN[0]) * w))
        y0, y1 = int(max(0, (v0 - CHANGE_WIN[1]) * h)), int(min(h, (v0 + CHANGE_WIN[1]) * h))
        A, B = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        ca = np.stack([A[..., 0] - A[..., 1], A[..., 1] - A[..., 2]], -1)
        cb = np.stack([B[..., 0] - B[..., 1], B[..., 1] - B[..., 2]], -1)
        d = np.abs(ca - cb).max(-1)
        return int((d > CHANGE_LEVEL).sum())

    def _back_along(self, arm, log, n, total_cm, lag_cm=0.0):
        """Back off along the face normal n (the push reversed, robot frame) in steps; v8's rule for blocked steps."""
        done, lag = 0.0, float(lag_cm)
        while done < total_cm - 1e-6:
            step = min(HR.PRESS_BACK_STEP_CM, total_cm - done)
            dx, dy, dz = (n * step).tolist()
            _r, txt, js = self.T('move_grasp_point', arm=arm, dx_cm=round(dx, 3), dy_cm=round(dy, 3), dz_cm=round(dz, 3),
                                 look_after=False)
            verdict = self.result(js, arm) or txt
            log.append(f'back {step:.1f} cm along the face normal: {verdict[:80]}')
            if HR.refused(txt):
                return done > 0
            expected = max(0.0, lag - step)
            lag = HR.tracking_cm(verdict)
            if 'stopped_short' in verdict and lag > expected + 1.0:
                self._relieve(arm, log)
                return False
            done += step
        return True

    def _go_ready(self, arm, log):
        """The ready pose, safely: a hand below its shoulder first backs off toward the robot and rises in a straight
        line the lab's planner accepts (go_to_pose moves the joints and can sweep the hand through the machine:
        llm_pass_p3b H14, where the arm was stopped 14.6 cm short and the next move broke the simulation). A move that
        ends stopped_short ends the motion: the setpoint goes back to the measured joints. Returns False then."""
        a = ((self.state() or {}).get('arms') or {}).get(arm) or {}
        gp, ax = np.array(a.get('grasp_point_m') or [9, 9, 9]), np.array(a.get('gripper_down_axis') or [0, 0, 0])
        rec = self.ready.get(arm)
        if rec is not None and np.linalg.norm(gp - rec[0]) < 0.02 and float(ax @ rec[1]) > 0.985 * np.linalg.norm(ax):
            log.append('the arm is at the ready pose')
            return True
        st = self.state()
        shoulder_z = float(self.arm_points(arm, self.arm_q(st, arm))[0][2])
        if gp[2] < shoulder_z + 0.02:
            d = horizontal_unit(-HR.hand_R(arm, st)[:, 2])
            for dxy, dz in ((0.06, 0.08), (0.0, 0.08), (0.06, 0.0)):
                tgt = gp - dxy * d + np.array([0.0, 0.0, dz])
                if self.plan_ok(arm, st, [{'xyz': [float(v) for v in tgt]}]):
                    ok, res, _ = self.move(arm, dict(zip('xyz', tgt)), HR.SPEED['retreat'])
                    log.append(f'back {dxy * 100:.0f} cm and up {dz * 100:.0f} cm before the ready pose: {res[:70]}')
                    if 'stopped_short' in res:
                        self._relieve(arm, log)
                        return False
                    break
        _r, txt, js = self.T('go_to_pose', arm=arm, name='ready', look_after=False)
        res = self.result(js, arm) or txt
        log.append(f'ready pose: {res[:80]}')
        if 'stopped_short' in res:
            self._relieve(arm, log)
            return False
        a = ((self.state() or {}).get('arms') or {}).get(arm) or {}
        if a.get('grasp_point_m') and a.get('gripper_down_axis'):          # remember what ready looks like
            ax = np.array(a['gripper_down_axis'], float)
            self.ready[arm] = (np.array(a['grasp_point_m'], float), ax / max(1e-9, np.linalg.norm(ax)))
        self.parked.discard(arm)
        return True

    BLOCKED_READY = ('NOT DONE: the arm met something on its way to the ready pose and stopped there (its setpoint was '
                     'moved to where it is). Back it off along the fingers in small steps (move_grasp_point dz_cm 2, '
                     'frame gripper) and look at the pictures before the next skill.')

    # ---------------------------------------------------------------- clear view for the agent
    def work_area(self):
        """Sight-line targets of the work area: where rays of a 16 x 12 pixel grid over the head picture meet the
        fitted table plane, within REACH_M of either shoulder (URDF), raised 6 cm (cup height)."""
        if self.head.P is None or self.head.table is None:
            return []
        st = self.state()
        shoulders = [self.arm_points(a, self.arm_q(st, a))[0] for a in ('left', 'right')]
        pts = []
        for u in np.linspace(0.04, 0.96, 16):
            for v in np.linspace(0.10, 0.96, 12):
                X = self.ray_to_table([u, v])
                if X is not None and min(float(np.linalg.norm(X[:2] - sh[:2])) for sh in shoulders) <= REACH_M:
                    pts.append(X + np.array([0.0, 0.0, 0.06]))
        return pts

    def park_spot(self, arm, X, st):
        """The spot beside the arm's shoulder (OBSERVE grid) that hides the fewest work-area sight lines, among those
        the lab's planner reaches in a straight line; nearest to the hand on ties. Returns spot, share."""
        a = st['arms'][arm]
        q0 = list(self.arm_q(st, arm, 'goal_deg'))
        lo = np.radians([a['limits_deg'][f'joint{i}'][0] for i in range(1, 8)])
        hi = np.radians([a['limits_deg'][f'joint{i}'][1] for i in range(1, 8)])
        vmax = float(st.get('max_joint_speed_rad_s') or 1.5)
        p0, _R0, T = HR.L.ROBOT.tcp(arm, q0)
        sh = T[f'openarm_{arm}_link2'][:3, 3]
        s = 1.0 if sh[1] >= 0 else -1.0
        cands = [sh + np.array([dx, s * dy, dz]) for dx in OBSERVE_DX for dy in OBSERVE_DY_OUT for dz in OBSERVE_DZ]
        cands.sort(key=lambda c: float(np.linalg.norm(c - p0)))
        best = (None, 2.0)
        for c in cands:
            try:
                plan = HR.L.trajectory.plan(HR.L.ROBOT, arm, q0, lo, hi, [{'xyz': [float(v) for v in c]}],
                                            PARK_SPEED_CM_S / 100.0, vmax, None)
            except HR.L.trajectory.PlanError:
                continue
            q = plan['ticks'][-1][0] if plan['ticks'] else q0
            share = self.sight_blocked(polyline_samples(self.arm_points(arm, q)), X) / max(1, len(X))
            if share < best[1] - 1e-9:
                best = (c, share)
            if share == 0.0:
                break
        return best

    def park_arms(self, log, min_share=None):
        """Clear view for the agent's pictures: an EMPTY arm whose links hide more than PARK_MIN_SHARE of the work
        area's sight lines in the head picture moves to the park spot that hides the least. Nothing moves when the
        arms hide nothing. Returns the arms moved."""
        if not self.ensure_head(log):
            return []
        X = self.work_area()
        if len(X) < 10:
            return []
        st = self.state()
        targets, notes = {}, []
        for arm in ('left', 'right'):
            if (st['arms'][arm].get('gripper') or {}).get('holding'):
                continue
            share = self.sight_blocked(polyline_samples(self.arm_points(arm, self.arm_q(st, arm))), X) / len(X)
            if share <= (PARK_MIN_SHARE if min_share is None else min_share):
                continue
            spot, best = self.park_spot(arm, X, st)
            if spot is None or best > share - 0.02:
                log.append(f'the {arm} arm hides {share:.0%} of the work area in the head picture; no reachable spot '
                           'beside its shoulder hides less')
                continue
            targets[arm] = {'x': float(spot[0]), 'y': float(spot[1]), 'z': float(spot[2])}
            notes.append(f'the {arm} arm hid {share:.0%} of the work area in the head picture; parked beside its '
                         f'shoulder at ({spot[0]:.2f}, {spot[1]:.2f}, {spot[2]:.2f}) m, where it hides {best:.0%}')
        if not targets:
            return []
        _r, txt, js = self.T('move_to', **targets, speed_cm_s=PARK_SPEED_CM_S)   # both arms at once
        res = '; '.join(f'{a}: ' + (self.result(js, a) or txt)[:50] for a in targets)
        log.append('; '.join(notes) + f' ({res})')
        if HR.refused(txt):
            return []
        for a in targets:
            self.ready.pop(a, None)
            self.parked.add(a)
        return list(targets)

    def press(self, point, offset_cm=None, max_presses=HR.PRESS_MAX):
        log, arm = [], 'left'
        max_presses = max(1, min(int(max_presses or HR.PRESS_MAX), HR.PRESS_MAX))
        if not (isinstance(point, (list, tuple)) and len(point) == 2):
            return False, 'NOT DONE: give one point [x, y] on the button in the head picture.', log, arm
        if not self.ensure_head(log):
            return False, 'NOT DONE: the head camera projection could not be fitted from locate.', log, arm
        # the face around the point and its normal (measured first: an arm at its ready pose can hide the button)
        du, dv = 0.012, 0.016
        ring = [[point[0] + du, point[1]], [point[0] - du, point[1]], [point[0], point[1] + dv], [point[0], point[1] - dv]]
        meas = self.locate_list([list(map(float, point))] + ring)
        if meas[0] is not None:
            st = self.state()
            if self.on_arm([meas[0]], st) and self.clear_view(self.behind([meas[0]]), log, st=st):
                meas = self.locate_list([list(map(float, point))] + ring)     # the same pixels, arm out of the way
        face_n = None
        if meas[0] is None:                 # e.g. outside the right eye's picture: the ray through the point on the
            B, face_n = self.point_on_face(point, log)  # face plane measured further inside the picture
            if B is None:
                return False, ('NOT DONE: locate could not measure the button point, and the face around it could not '
                               'be measured either.'), log, arm
            meas = [B] + [None] * len(ring)
        B = meas[0]
        arm = 'left' if B[1] >= 0 else 'right'          # each arm serves its own side of the robot
        if not self._go_ready(arm, log):            # from the ready pose (safely): a press from a parked pose put the
            return False, self.BLOCKED_READY, log, arm   # arm in an odd posture and it got caught (practice P08)
        self.clear_view([B], log, arms=('right' if arm == 'left' else 'left',))   # the other arm off the button's view
        C = camera_centre(self.head.P)
        face = [m for m in meas if m is not None and np.linalg.norm(m - B) < 0.03]
        if face_n is not None:
            n = face_n
        elif len(face) >= 3:
            _c, n, rms = plane_fit(face)
            if n @ (C - B) < 0:
                n = -n
            log.append(f'face measured at {len(face)} points, normal ({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f}), rms {rms * 1000:.1f} mm')
        else:
            n = horizontal_unit(C - B)
            log.append('face normal not measurable; pushing along the line of sight')
        if offset_cm:
            B = B + np.asarray(offset_cm, float) / 100.0
        tangent = horizontal_unit(np.cross([0.0, 0.0, 1.0], n))
        uv, _f = self.head.project([B])
        centre = (float(uv[0][0]), float(uv[0][1]))
        self.T('set_gripper', arm=arm, open_fraction=0.0, look_after=False)
        st = self.state()
        R0 = HR.hand_R(arm, st)
        spots = [np.zeros(3), tangent * HR.PRESS_STEP, -tangent * HR.PRESS_STEP][:max_presses]
        # Aim model: the fingers point along the push direction p, so the closed fingertips (HR.TIP = 6.0 cm beyond the
        # grasp point, calibrate_gripper.py geometry) lead and touch the face first, at the aimed point. Push
        # directions: -n, then cones of 10, 20 and 30 deg around it (8 each). Each one is planned offline with the
        # lab's planner (approach with the turn, then the push) and only an accepted one is driven.
        cands = [-n]
        e1 = horizontal_unit(np.cross([0.0, 0.0, 1.0], n))
        e2 = np.cross(-n, e1)
        for cone in PRESS_CONE_DEG:
            for az in range(0, 360, 45):
                a, b = math.radians(cone), math.radians(az)
                p = math.cos(a) * (-n) + math.sin(a) * (math.cos(b) * e1 + math.sin(b) * e2)
                cands.append(p / np.linalg.norm(p))

        def pre_of(target, p):
            return target - (HR.TIP + PRESS_STANDOFF_M) * p

        def plan(target):
            """The first push direction (nearest the normal) whose approach and push the lab planner accepts, with the
            deepest accepted push: 1.5, 1.0 or 0.5 cm past the face along the normal (0.5 cm past already moves the
            2 mm button; the planner often refuses the deepest one at the edge of the workspace)."""
            for p in cands:
                c = max(0.5, float(-n @ p))
                rpy = HR.rpy_between(R0, HR.target_R(R0, p))
                pre = pre_of(target, p)
                for past in (PUSH_PAST_M, 0.010, 0.005):
                    L = PRESS_STANDOFF_M + past / c
                    if self.plan_ok(arm, st, [{'xyz': [float(v) for v in pre], 'rpy_deg': rpy},
                                              {'xyz': [float(v) for v in pre + L * p], 'rpy_deg': rpy}]):
                        return p, rpy, L
            return None, None, None

        pose_p, n_press, push_L = None, 0, None
        for spot in spots:
            target = B + spot
            if pose_p is None:
                p, rpy, push_L = plan(target)
                if p is None:
                    self._go_ready(arm, log)
                    return False, ('NOT DONE: the lab planner reaches the button from none of the 25 push directions '
                                   'around its face normal (out of reach). Nothing moved.'), log, arm
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(-n @ p)))))
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre_of(target, p))), HR.SPEED['approach'], rpy)
                log.append(f'in front, fingers along the push ({ang:.0f} deg off the face normal): {res_txt[:80]}')
                pose_p = p
            else:
                p = pose_p
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre_of(target, p))), HR.SPEED['approach'])
                log.append(f'to the next spot: {res_txt[:80]}')
            if ok and 'stopped_short' in res_txt:
                if not self._back_along(arm, log, -p, PRESS_STANDOFF_M * 100, HR.tracking_cm(res_txt)):
                    return False, self.CAUGHT, log, arm
                return False, ('NOT DONE: the hand touched the machine before reaching the button; it backed off. '
                               'Check the point.'), log, arm
            if not ok:
                continue
            before = self.head_picture()
            L = push_L
            dx, dy, dz = (p * L * 100).tolist()
            _r, txt, js = self.T('move_grasp_point', arm=arm, dx_cm=round(dx, 3), dy_cm=round(dy, 3), dz_cm=round(dz, 3),
                                 look_after=False)
            if HR.refused(txt):
                log.append(f'push refused: {txt[:80]}')
                continue
            verdict = self.result(js, arm) or txt
            pushed = L * 100
            n_press += 1
            lag = HR.tracking_cm(verdict)
            log.append(f'press {n_press}: pushed {pushed:.1f} cm along the fingers: {verdict[:80]}')
            if 'stopped_short' in verdict and HR.PRESS_NORMAL_CM + EARLY_CONTACT_CM < lag <= HR.PRESS_JAM_CM:
                # the hand met something well before the face (normal contact ends at most PRESS_NORMAL_CM short):
                # back off what it travelled, stop pushing, no more spots (llm_pass_p3b H12 went on pressing and the
                # hand got caught)
                self._back_along(arm, log, -p, max(0.5, pushed - lag) + 1.0, lag)
                self._relieve(arm, log)
                self._go_ready(arm, log)
                return False, (f'NOT DONE: the hand met something about {lag - HR.PRESS_NORMAL_CM:.1f} cm before the '
                               'button at this point, backed off and pressed no further. Check the point (zoom on the '
                               'head picture), then press again.'), log, arm
            if lag > HR.PRESS_JAM_CM:
                if self._back_along(arm, log, -p, pushed + 1.0, lag):
                    self._relieve(arm, log)
                return False, self.CAUGHT, log, arm
            if not self._back_along(arm, log, -p, pushed, lag):
                return False, self.CAUGHT, log, arm
            after = self.head_picture()
            changed = self.picture_change(before, after, centre) if before and after else None
            log.append(f'picture near the button: {changed} pixels changed colour')
            if changed is not None and changed >= CHANGE_MIN:
                return True, (f'pressed: the picture near the button changed after press {n_press} ({changed} pixels '
                              'changed colour). Check the machine in the head picture.'), log, arm
        return False, (f'NOT DONE: {n_press} presses, nothing near the button changed in the picture; the arm backed off '
                       'from the machine. Check the point against the scene card and the head picture (zoom).'), log, arm
