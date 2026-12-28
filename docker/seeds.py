"""Fig. 2 for several random seeds: the authors' command of run_simulation_exp.sh with another --seed each time.

usage: seeds.py OUT_DIR SEED [SEED ...]    (run it in experiments/; about 1 minute and 8 GB of memory per case)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

LEVELS = ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]
# Fig. 2 of the paper, read from the vector graphics; one value per level, mm and degrees
FIG2 = {
    "bound mm": [0.0262, 0.0753, 0.2435, 0.815, 3.038],
    "99 % mm": [0.0080, 0.0238, 0.0797, 0.2402, 0.866],
    "95 % mm": [0.0063, 0.0189, 0.0628, 0.1892, 0.660],
    "error mm": [0.0028, 0.0087, 0.0292, 0.0848, 0.249],
    "bound deg": [0.0275, 0.0778, 0.241, 1.191, 2.788],
    "99 % deg": [0.0078, 0.0232, 0.0781, 0.2352, 1.295],
    "95 % deg": [0.0061, 0.0181, 0.0600, 0.1822, 0.715],
    "error deg": [0.0025, 0.0075, 0.0253, 0.0759, 0.246],
}


def run(out, seed, level):
    path = out / f"s{seed}_{level}.json"
    if not path.exists():
        subprocess.run([sys.executable, "-m", "ttpose.run", "data/meshes/matlab_logo.ply",
                        "--sampling", "uni:1000 > fps:10", "--sample-err-max", level, "--max-pose-bins", "1e7",
                        "--save-path", str(path), "--seed", str(seed), "--quiet"], check=True)
    return json.loads(path.read_text())


def angle(a, b):
    return Rotation.from_matrix(np.asarray(a).T @ np.asarray(b)).magnitude()


def values(res):
    """Sizes and errors in the order of FIG2, and whether the true pose is inside the bound."""
    (r_gt, t_gt), (r, t), (r_c, t_c) = (res[k] for k in ("true_pose", "expected_pose", "bound_center"))
    conf = {round(100 * c["conf"]): c for c in res["confidence_regions"]}
    dist = [np.linalg.norm(np.ravel(x) - np.ravel(t_gt)) for x in (t, t_c)]
    pos = [res["bound"]["dist"], conf[99]["distance"], conf[95]["distance"], dist[0]]
    rot = [res["bound"]["angle"], conf[99]["angle"], conf[95]["angle"], angle(r_gt, r)]
    inside = dist[1] <= pos[0] and angle(r_gt, r_c) <= rot[0]
    return [1e3 * v for v in pos] + [np.degrees(v) for v in rot], inside


def main():
    out, seeds = Path(sys.argv[1]).resolve(), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    data, inside = [], 0
    for seed in seeds:
        rows = [values(run(out, seed, level)) for level in LEVELS]
        data.append([v for v, _ in rows])
        inside += sum(ok for _, ok in rows)
        print(f"seed {seed} done", flush=True)
    data = np.asarray(data)  # (seeds, levels, quantities)
    paper = np.asarray(list(FIG2.values())).T  # (levels, quantities)
    size = [q for q, name in enumerate(FIG2) if not name.startswith("error")]
    factor = np.exp(np.abs(np.log(data / paper)))[:, :, size]
    for seed, f in zip(seeds, factor):
        print(f"seed {seed}: {(f <= 1.5).sum()} of {f.size} sizes within a factor 1.5 of Fig. 2, worst factor {f.max():.2f}")
    print(f"true pose inside the bound: {inside} of {len(seeds) * len(LEVELS)}")
    print("quantity   level   paper    min      median   max      paper inside [min, max]; smaller seeds")
    count = 0
    for q, name in enumerate(FIG2):
        for i, level in enumerate(LEVELS):
            v = data[:, i, q]
            ok = v.min() <= paper[i, q] <= v.max()
            count += ok
            print(f"{name:10} {level}  {paper[i, q]:<8.4f} {v.min():<8.4f} {np.median(v):<8.4f} {v.max():<8.4f} "
                  f"{'yes' if ok else 'NO'}; {(v < paper[i, q]).sum()} of {len(seeds)}")
    print(f"values of Fig. 2 inside the range of these seeds: {count} of {8 * len(LEVELS)}")


if __name__ == "__main__":
    main()
