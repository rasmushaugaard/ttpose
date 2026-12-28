"""Is the true pose really inside the returned pose set? The authors' run.py is executed unchanged with runpy."""
import json
import runpy
import sys
import time

import numpy as np
from ttpose import rotation_grid

LIMIT_S = 1800


def angles(rots, ref):
    chord = np.linalg.norm(rots.astype(float) - np.asarray(ref, float), axis=(-2, -1)) / (2 * np.sqrt(2))
    return 2 * np.arcsin(np.clip(chord, 0, 1))


def in_set(pose_set, r_gt, t_gt):
    """One cell must contain both the position (cube) and the rotation (angular radius of the cell)."""
    half = np.diag(pose_set.grid_frame.numpy()).astype(float) / 2 ** (pose_set.r_pos + 1)
    pos_ok = (np.abs(pose_set.world_t_obj[..., 0].astype(float) - np.ravel(t_gt)) <= half + 1e-6).all(axis=1)
    rot_ok = angles(pose_set.world_R_obj_unique, r_gt) <= pose_set.rot_discretization_angle_err_unique + 1e-5
    return bool((pos_ok & rot_ok[pose_set.rot_idx_unique_inv.numpy()]).any())


def case(mesh, level, seed, bins):
    sys.argv = ["run", mesh, "--sample-err-max", level, "--max-pose-bins", bins, "--seed", str(seed), "--quiet"]
    start = time.time()
    g = runpy.run_module("ttpose.run", run_name="__main__")
    ps, res = g["pose_set"], g["result_dict"]
    r_gt, t_gt = g["world_R_obj_gt"], g["world_t_obj_gt"]
    out = {"mesh": mesh, "level": level, "seed": seed, "bins": bins, "cells": ps.n, "seconds": time.time() - start}
    out["bound_mm_deg"] = [1e3 * float(res["bound"]["dist"]), float(np.degrees(res["bound"]["angle"]))]
    r_c, t_c = (np.asarray(v) for v in res["bound_center"])
    out["in_ball"] = bool(np.linalg.norm(t_c - t_gt) <= res["bound"]["dist"]
                          and angles(r_c[None], r_gt)[0] <= res["bound"]["angle"])
    out["in_set"] = in_set(ps, r_gt, t_gt)
    # the premise of the guarantee, in the authors' mesh frame
    local = (g["sample_pts_world"].T.astype(float) - t_gt[:, 0]) @ r_gt.astype(float)
    out["max_sample_err"] = float(g["mesh"].raycasting_scene.compute_distance(local.astype(np.float32)).numpy().max())
    if mesh == "cube":
        out["syms_in_set"] = sum(in_set(ps, r_gt @ s[:3, :3], t_gt) for s in g["syms"])
        out["syms"] = len(g["syms"])
    r_e, t_e = (np.asarray(v) for v in res["expected_pose"])
    e_t, e_r = np.linalg.norm(t_e - t_gt), angles(r_e[None], r_gt)[0]
    out["err_mm_deg"] = [1e3 * float(e_t), float(np.degrees(e_r))]
    out["in_conf_pos"] = [bool(e_t <= c["distance"]) for c in res["confidence_regions"]]
    out["in_conf_rot"] = [bool(e_r <= c["angle"]) for c in res["confidence_regions"]]
    return out


def grid_coverage(n=2000, depth=7, seed=0):
    """Prune only by 'rotation within the cell's radius', the tightest case. Count rotations that lose all cells."""
    from scipy.spatial.transform import Rotation

    lost = []
    for r_true in Rotation.random(n, random_state=seed).as_matrix():
        idx = np.arange(72)
        for r in range(depth + 1):
            if r:
                idx = (idx[:, None] * 8 + np.arange(8)).ravel()
            keep = angles(rotation_grid.generate_healpix_grid_sparse(idx, r), r_true) <= (
                rotation_grid.max_grid_angle_dist_from_pix(idx, r) + 1e-6)
            idx = idx[keep]
            if not len(idx):
                lost.append(r)
                break
    return {"n": n, "depth": depth, "lost_at_level": lost}


def main(group, out_path):
    logo = "data/meshes/matlab_logo.ply"
    if group == "paper":
        cases = [(logo, lv, 1, "1e7") for lv in ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3")]
    else:
        cases = []
        for s in range(20):
            cases += [(logo, lv, 101 + s, "1e6") for lv in ("1e-4", "3e-4", "1e-3")]
            cases += [(m, "3e-4", 101 + s, "1e6") for m in ("cube", "cone", "cyl") if s < 10]
    start, done = time.time(), []
    for c in cases:
        if time.time() - start > LIMIT_S:
            print("time limit reached")
            break
        done.append(case(*c))
        print(json.dumps(done[-1]))
    coverage = grid_coverage() if group != "paper" else {"n": 0, "lost_at_level": []}
    with open(out_path, "w") as f:
        json.dump({"cases": done, "grid_coverage": coverage}, f, indent=1)
    for name, sel in (("authors' 5 cases", [d for d in done if d["bins"] == "1e7"]),
                      ("extra logo", [d for d in done if d["bins"] == "1e6" and d["mesh"] == logo]),
                      ("cube/cone/cyl", [d for d in done if d["mesh"] != logo])):
        if not sel:
            continue
        print(f"{name}: in bound {sum(d['in_ball'] for d in sel)}/{len(sel)}, "
              f"in pose set {sum(d['in_set'] for d in sel)}/{len(sel)}, conf. regions 95/99 % contain the truth: "
              f"pos {np.sum([d['in_conf_pos'] for d in sel], axis=0)}, rot {np.sum([d['in_conf_rot'] for d in sel], axis=0)}")
    for lv in ("1e-4", "3e-4", "1e-3"):
        sel = [d["bound_mm_deg"] for d in done if d["mesh"] == logo and d["level"] == lv]
        if sel:
            print(f"logo bound at {lv}: min/median/max mm, deg:", np.percentile(sel, [0, 50, 100], axis=0).round(3).T.tolist())
    print("cube symmetric poses in set:", sum(d.get("syms_in_set", 0) for d in done), "/", sum(d.get("syms", 0) for d in done))
    print("rotation grid coverage:", {**coverage, "lost_at_level": np.bincount(coverage["lost_at_level"]).tolist()
                                      if coverage["lost_at_level"] else 0})
    ok = bool(done) and all(d["in_ball"] and d["in_set"] for d in done)
    print(f"[containment] RESULT: {'PASS' if ok else 'FAIL'} ({len(done)} of {len(cases)} cases run)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
