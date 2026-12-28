---
venue: ICRA
year: 2024
repo: rasmushaugaard__ttpose
url: https://github.com/rasmushaugaard/ttpose
commit: 32673ab
paper: Fixture calibration with guaranteed bounds from a few correspondence-free surface points
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/requirements.txt, docker/run_demo.sh, docker/evaluate.py, docker/containment.py, docker/seeds.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (fixture meshes and the real touch points of four people)
demo: "the authors' simulation and real-data experiment scripts, then our own comparison with the paper"
run_command: docker build -t osrr/rasmushaugaard__ttpose:demo . && mkdir -p out && docker run --rm --init --cpus=2 --memory=18g --user "$(id -u):$(id -g)" -v "$PWD/out":/output osrr/rasmushaugaard__ttpose:demo
result: partial
result_detail: "true pose inside the returned bound and pose set in 5/5 of the authors' simulated cases and 69/69 extra ones; real-data bounds of all four people within 4 % of the paper; not matched: Fig. 2 sizes (1.6 to 6.5 times larger with the published seed) and the expert's 99 % region (37 % larger)"
fixes: "no Dockerfile upstream, added a CPU image; ur_rtde (robot only) left out; analyze_real_exp.py also run on a copy without the data set 'video', which is not in the repository"
image_size: 3.36 GB
build_minutes: 4
work_minutes: 124
date: "2026-12-28"
---

## Summary

The main claim held in every test: the true pose was always inside the region that the method returns. The bounds on the
real touch data match the paper. The label is `partial` because two groups of numbers miss the tolerances we fixed
beforehand: the simulated sizes of Fig. 2 and the 99 % region of the expert.

## Repository

`ttpose.run` refines a grid of poses and discards the cells that cannot explain the touched points. It runs on the CPU.
`experiments/` holds the scripts, the MATLAB logo meshes and the recorded points (15 per student, 20 for the expert).

## Steps

1. Criterion written before the first run. L1: all 9 runs finish. L2: truth always inside bound and pose set. L3: sizes
   as in Fig. 2 (24 of 30 within a factor 1.5, all within 2.5). L4: real bounds within 10 %, 99 % regions within 15 %.
2. The first build failed because of our own pip index setting; fixed.
3. With a limit of 6 GB of RAM the authors' runs (1e7 pose bins) were killed (exit 137). They completed with 18 GB.
   The peak was not measured then (see the tests below: 7.9 GB). The paper used a laptop with 16 GB.
4. `analyze_real_exp.py` stops with `FileNotFoundError: 'data/video.json'`: that data set is not in the repository.
   A copy without that name works.
5. `docker/containment.py` runs the authors' `run.py` unchanged and looks for the true pose in the returned cells.
   Of 90 planned extra cases, 69 ran before the 30-minute limit set in the criterion.

## Result

**L1 met**: 9 of 9 runs finished.

**L2 met** (truth inside the bound and inside one returned cell):

| Cases | Pose bins | Contained |
|---|---|---|
| Authors' 5 levels, seed 1 | 1e7 | 5/5 |
| Logo, 13 seeds x 3 levels | 1e6 | 39/39 |
| Cube, cone, cylinder, 10 seeds each | 1e6 | 30/30 |

All 24 symmetric poses of the cube were also kept in all 10 cube cases. The rotation grid alone lost none of 2000 random
rotations over 8 levels. These are tests, not a proof.

**L3 missed**: 0 of 30 sizes within a factor 1.5 of Fig. 2, worst factor 6.5. The order is as in the paper: the error is
below the 99 % region, the bound and the sample error at all 5 levels. Bounds, with Fig. 2 read by eye:

| Sample error (mm) | Position, ours / paper (mm) | Rotation, ours / paper (deg) |
|---|---|---|
| 0.01 | 0.081 / 0.026 | 0.152 / 0.028 |
| 0.03 | 0.223 / 0.076 | 0.435 / 0.078 |
| 0.1 | 0.946 / 0.245 | 1.57 / 0.24 |
| 0.3 | 1.92 / 0.82 | 2.61 / 1.19 |
| 1 | 4.87 / 3.03 | 4.66 / 2.76 |

The README warns that the random order changed after the paper, so seed 1 now gives other points. Our data support this
for the bounds. At 1e6 bins seed 1 is an unfavourable draw: 1.64 mm at 0.1 mm, against a median of 0.38 mm (0.29 to 1.62)
over 13 other seeds. Going from 1e6 to 1e7 bins shrank the seed 1 bounds to 0.58-0.81 (position) and 0.73-0.88 (rotation)
of their size. If other seeds shrink alike, Fig. 2 lies inside the spread between seeds at 0.1, 0.3 and 1 mm. This is an
estimate: the other seeds were not run at 1e7 bins, and not at 0.01 and 0.03 mm.

**L4 missed**, only because of the expert's 99 % region (ours / paper):

| Person | Bound (mm) | Bound (deg) | 99 % (mm) | 99 % (deg) |
|---|---|---|---|---|
| Student 1 | 3.48 / 3.5 | 2.66 / 2.7 | 0.92 / 0.80 | 0.83 / 0.73 |
| Student 2 | 2.73 / 2.7 | 1.59 / 1.6 | 0.91 / 0.81 | 0.56 / 0.50 |
| Student 3 | 3.10 / 3.1 | 3.94 / 3.9 | 0.92 / 0.83 | 1.10 / 0.99 |
| Expert | 1.55 / 1.6 | 1.16 / 1.2 | **0.54 / 0.39** | **0.36 / 0.26** |

The students' regions are 10 to 15 % larger than in the paper, the expert's 37 %. A possible reason, read in the code and
not tested: `run.py` uses a standard deviation of 1/3 of the maximum error, while the paper gives 0.3 (for its
simulation). Scaling our regions by 0.9 would give the students' values within about 4 %, but still 0.48 mm and 0.32 deg
for the expert, so that difference stays unexplained.

The expected poses agree as in the paper: 0.869 mm and 0.734 deg (paper: 0.87 mm, 0.74 deg). The script computes the
**radius** of the enclosing sphere, though. The largest difference between two people is 1.74 mm and 1.47 deg, so "within
0.87 mm and 0.74 deg of each other" in the paper should be read as a radius.

Run time on 2 CPUs of a shared machine (load 2 to 7): simulation 36 min, real data 20 min. The same five simulated cases
took 11 min in the containment test; we did not look for the reason. The paper reports up to two minutes per experiment.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/rasmushaugaard__ttpose.git
cd rasmushaugaard__ttpose
docker build -t osrr/rasmushaugaard__ttpose:demo .
mkdir -p out
RUN='docker run --rm --init --cpus=2 --memory=18g --user '"$(id -u):$(id -g)"' -v '"$PWD"'/out:/output osrr/rasmushaugaard__ttpose:demo'
$RUN                                 # about 1 hour, about 8 GB of RAM
$RUN run_demo.sh containment paper   # 11 min, same memory
$RUN run_demo.sh containment extra   # 30 min, about 2 GB
```

The default run ends with `[demo] RESULT: FAIL`: this is the missed L3 and L4, not a crash.

## Limitations / notes

- The real data have no ground truth, so the guarantee was tested in simulation only. It depends on the assumed maximum
  sample error. Each person's points fit one pose within 0.49 to 0.78 mm, but the best single pose we found for all 65
  points leaves 1.23 mm, above the assumed 1 mm. This was a local search from four starts, so not a proof. The cause
  (a point error above 1 mm, a moved fixture, or the search) is unknown.
- Poses are given for the mesh centred on its enclosing sphere, not for the CAD origin, and `run.py` does not print the
  offset. Take this into account before using a result on a robot.
- Not tested: tool tip calibration, the robot interface, and the plots of Fig. 3.

## Reviewer note (2026-12-28)

the bounds and errors of the five simulated cases, the bounds and 99 % regions of the four people, the largest pairwise difference, the 69 of 69 extra cases and the spread between seeds were read again from the saved results with separate code and agree with the log. The standard deviation of 1/3 of the maximum error is confirmed in `run.py`. The large runs were made with 18 GB, next to one other small job.

## Test of this branch (2026-12-28)

Repeated on a second computer, shared and loaded, with 2 CPUs and a limit of 24 GB. The criterion and its result (L3 and
L4 missed) stay as they are. Everything below the first item is extra and was not part of the criterion.

1. **The same numbers.** The default demo gave the same simulated sizes, bounds and 99 % regions as above, and ended with
   the same `RESULT: FAIL`. It took 19 minutes. The containment tests passed: 5 of 5, and this time all 90 extra cases
   (60 logo, 10 each for cube, cone and cylinder; 240 of 240 symmetric poses of the cube kept).
2. **Memory.** The largest process of the demo needed 7.6 GB. The largest of the 150 cases of item 3 needed 7.9 GB.
3. **Fig. 2 lies inside the spread between random seeds.** Plan written before the run: the authors' command with 1e7 bins
   and seeds 2 to 31, all five levels (150 runs, 2.6 hours). Fig. 2 was read again from the vector graphics of the arXiv
   paper; this changed our values read by eye by less than 2 %.
   - All 30 sizes of the figure, and also its 10 errors, are between the smallest and the largest value of the 30 seeds.
     26 of the 30 sizes and 9 of the 10 errors are also between the 10 % and 90 % percentiles.
     These values are not independent: the five levels of one seed use the same points with scaled noise.
   - Seeds 3 and 23 have all 30 sizes within a factor 1.5 of the figure. 8 of the 30 seeds (3, 5, 6, 10, 11, 19, 23, 26)
     would meet both limits of L3. Seed 1 is a poor draw: 21 to 30 of the 30 seeds gave a smaller size.
   - The figure is on the good side of the spread: each of its 40 values is below the median of the seeds.
   - The true pose was inside the bound in 150 of 150 cases, and inside both 99 % regions in 148.

   | Sample error (mm) | Bound, paper (mm) | 30 seeds: min / median / max | Bound, paper (deg) | 30 seeds: min / median / max |
   |---|---|---|---|---|
   | 0.01 | 0.026 | 0.021 / 0.036 / 0.49 | 0.028 | 0.021 / 0.046 / 0.70 |
   | 0.03 | 0.075 | 0.061 / 0.106 / 1.03 | 0.078 | 0.056 / 0.142 / 1.61 |
   | 0.1 | 0.24 | 0.23 / 0.34 / 1.83 | 0.24 | 0.19 / 0.46 / 2.51 |
   | 0.3 | 0.82 | 0.70 / 1.04 / 3.08 | 1.19 | 0.65 / 1.41 / 3.17 |
   | 1 | 3.04 | 2.15 / 3.06 / 5.20 | 2.79 | 1.86 / 3.24 / 4.63 |

4. **The 99 % regions of the real data are explained.** With `--sample-err-std 3e-4` (0.3 times the maximum error, as in
   the simulation of the paper) instead of the default 1/3:

   | Person | 95 % (mm) | 95 % (deg) | 99 % (mm) | 99 % (deg) | Paper, "99 %" |
   |---|---|---|---|---|---|
   | Student 1 | 0.61 | 0.55 | **0.80** | **0.73** | 0.80 mm, 0.73 deg |
   | Student 2 | 0.62 | 0.40 | **0.81** | **0.50** | 0.81 mm, 0.50 deg |
   | Student 3 | 0.66 | 0.76 | **0.83** | **0.99** | 0.83 mm, 0.99 deg |
   | Expert | **0.39** | **0.26** | 0.48 | 0.32 | 0.39 mm, 0.26 deg |

   So the values of the students are reproduced, and the values printed for the expert are equal to our 95 % region. The
   bounds do not depend on this parameter. Two other random seeds changed the expert's region by less than 0.003 mm.
5. **Frame of the result.** The offset between the CAD origin of `matlab_logo_minkowski.ply` and the centre used by
   `run.py` is 20.6 mm.
6. The words of the paper are "all within 0.87 mm and 0.74 deg of each other". With the four people the script gives
   0.869 mm and 0.734 deg, so the missing set `video` is not needed for these numbers.
7. **Final test** from a fresh clone of this branch, with a limit of 12 GB: the image builds; the default demo (19 minutes)
   gives the same numbers and `RESULT: FAIL`, with 4 of the 7 printed criteria met; `std03` gives the table of item 4
   (13 minutes); `seeds 3 23` runs (11 minutes). Afterwards only the summary printed by `docker/seeds.py` was extended;
   it was checked with the saved results of the 30 seeds, and gives the numbers of item 3.
