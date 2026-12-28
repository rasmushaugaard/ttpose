"""Independent check of the JSON files written by the authors' scripts, against the paper."""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

LEVELS = ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]
# Fig. 2, read by eye: mm and degrees
FIG2 = {
    "bound": ([0.0264, 0.076, 0.245, 0.82, 3.03], [0.0276, 0.078, 0.240, 1.19, 2.76]),
    "99": ([0.0080, 0.0239, 0.080, 0.242, 0.86], [0.0079, 0.0231, 0.079, 0.237, 1.28]),
    "95": ([0.0064, 0.0189, 0.063, 0.191, 0.663], [0.0062, 0.0182, 0.060, 0.182, 0.713]),
}
# Sec. IV-B.3: bound mm, bound deg, 99 % mm, 99 % deg
PEOPLE = {
    "student_1": (3.5, 2.7, 0.80, 0.73),
    "student_2": (2.7, 1.6, 0.81, 0.50),
    "student_3": (3.1, 3.9, 0.83, 0.99),
    "expert": (1.6, 1.2, 0.39, 0.26),
}


def angle_deg(a, b):
    c = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1) / 2
    s = np.linalg.norm(np.asarray(a) - np.asarray(b)) / (2 * np.sqrt(2))
    return np.degrees(2 * np.arcsin(min(1.0, s))) if c > 0 else np.degrees(np.arccos(max(-1.0, c)))


def dist_mm(a, b):
    return 1e3 * np.linalg.norm(np.ravel(a) - np.ravel(b))


def sizes(res):
    conf = {round(c["conf"] * 100): c for c in res["confidence_regions"]}
    out = {"bound": (1e3 * res["bound"]["dist"], np.degrees(res["bound"]["angle"]))}
    for k in (99, 95):
        out[str(k)] = (1e3 * conf[k]["distance"], np.degrees(conf[k]["angle"]))
    return out


def simulation(data):
    ratios, inside, below99, below_bs = [], 0, 0, 0
    print("level     quantity  pos_mm (paper)      rot_deg (paper)")
    for i, level in enumerate(LEVELS):
        res = json.loads((data / f"logo_err_{level}.json").read_text())
        r_gt, t_gt = res["true_pose"]
        size = sizes(res)
        for name, val in size.items():
            ref = FIG2[name][0][i], FIG2[name][1][i]
            ratios += [val[0] / ref[0], val[1] / ref[1]]
            print(f"{level}  {name:>8}  {val[0]:.4f} ({ref[0]})  {val[1]:.4f} ({ref[1]})")
        err = dist_mm(res["expected_pose"][1], t_gt), angle_deg(res["expected_pose"][0], r_gt)
        cen = dist_mm(res["bound_center"][1], t_gt), angle_deg(res["bound_center"][0], r_gt)
        ok = cen[0] <= size["bound"][0] and cen[1] <= size["bound"][1]
        inside += ok
        below99 += err[0] <= size["99"][0] and err[1] <= size["99"][1]
        below_bs += err[0] < 1e3 * float(level) and err[0] < size["bound"][0] and err[1] < size["bound"][1]
        print(f"{level}  err of expected pose {err[0]:.4f} mm {err[1]:.4f} deg; "
              f"truth to bound centre {cen[0]:.4f} mm {cen[1]:.4f} deg, inside bound: {ok}")
    fac = np.exp(np.abs(np.log(ratios)))
    print(f"truth in bound {inside}/5, error below sample error and bound {below_bs}/5, below 99 % region {below99}/5")
    print(f"values within a factor 1.5: {(fac <= 1.5).sum()}/30, worst factor {fac.max():.2f}")
    checks = [
        ("true pose inside the bound in 5 of 5 cases", inside == 5),
        ("error below the sample error and the bound in 5 of 5 cases", below_bs == 5),
        ("error below the 99 % region in at least 4 of 5 cases", below99 >= 4),
        ("sizes of Fig. 2: at least 24 of 30 within a factor 1.5", (fac <= 1.5).sum() >= 24),
        ("sizes of Fig. 2: all 30 within a factor 2.5", fac.max() <= 2.5),
    ]
    return checks


def real(data):
    bounds_ok, conf_ok, poses = True, True, []
    for name, ref in PEOPLE.items():
        res = json.loads((data / f"{name}.json").read_text())
        size = sizes(res)
        val = (*size["bound"], *size["99"])
        rel = [v / r - 1 for v, r in zip(val, ref)]
        bounds_ok &= max(map(abs, rel[:2])) <= 0.10
        conf_ok &= max(map(abs, rel[2:])) <= 0.15
        poses.append(res["expected_pose"])
        print(f"{name}: bound {val[0]:.2f} mm {val[1]:.2f} deg, 99 % {val[2]:.2f} mm {val[3]:.2f} deg; paper {ref}")
    pairs = [(i, j) for i in range(4) for j in range(i)]
    print(f"expected poses, largest pairwise difference: "
          f"{max(dist_mm(poses[i][1], poses[j][1]) for i, j in pairs):.2f} mm, "
          f"{max(angle_deg(poses[i][0], poses[j][0]) for i, j in pairs):.2f} deg (paper: within 0.87 mm, 0.74 deg)")
    checks = [
        ("real data: bounds of the four people within 10 % of the paper", bounds_ok),
        ("real data: 99 % regions of the four people within 15 % of the paper", conf_ok),
    ]
    return checks, poses


def common_pose(data, starts):
    """Smallest possible worst distance (local search, four starts) of the points of each person, and of all together."""
    from ttpose.utils import Mesh  # same sphere-centred mesh frame as the results

    mesh = Mesh.sphere_centered(trimesh.load_mesh(data / "meshes/matlab_logo_minkowski.ply"))
    print(f"radius of the mesh: {1e3 * mesh.radius:.1f} mm")
    groups = {n: np.load(data / f"samples/{n}.npy").astype(float) for n in PEOPLE}
    groups["all four"] = np.concatenate(list(groups.values()))

    def distances(x, pts, start):
        """x: offset in mm and in 0.01 rad from the start pose; result in mm"""
        rot = np.asarray(start[0]) @ Rotation.from_rotvec(x[3:6] * 1e-2).as_matrix()
        local = (pts - np.ravel(start[1]) - x[:3] * 1e-3) @ rot
        return 1e3 * mesh.raycasting_scene.compute_distance(local.astype(np.float32)).numpy()

    for name, pts in groups.items():
        best = np.inf
        for start in starts:
            x = np.zeros(7)
            for _ in range(5):
                x[6] = distances(x, pts, start).max()
                best = min(best, x[6])
                # minimise the limit x[6] such that every distance stays below it
                x = minimize(lambda v: v[6], x, method="SLSQP", options={"maxiter": 200, "eps": 1e-3},
                             constraints={"type": "ineq", "fun": lambda v: v[6] - distances(v, pts, start)}).x
            best = min(best, distances(x, pts, start).max())
        print(f"{name}: {len(pts)} points fit one pose within {best:.3f} mm (limit assumed by the paper: 1 mm)")


def main():
    data = Path(sys.argv[1]) / "data"
    checks = simulation(data)
    real_checks, poses = real(data)
    checks += real_checks
    common_pose(data, poses)
    print("\ncriteria (fixed before the first run):")
    for text, ok in checks:
        print(f"[demo] {'PASS' if ok else 'FAIL'}  {text}")
    print(f"[demo] RESULT: {'PASS' if all(ok for _, ok in checks) else 'FAIL'}")


if __name__ == "__main__":
    main()
