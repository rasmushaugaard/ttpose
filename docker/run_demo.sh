#!/usr/bin/env bash
# Runs the authors' two experiment scripts unchanged on a writable copy, then our own evaluation.
set -eo pipefail
repo=/opt/ttpose
work=$(mktemp -d "${OUTPUT_DIR:-/output}/run_XXXXXX")
cp -r "$repo/experiments" "$work/"
cd "$work/experiments"

if [ "${1:-}" = "containment" ]; then
    # group: "paper" (the authors' 5 cases, about 7 GB of memory) or "extra" (90 cases, about 2 GB)
    python "$repo/docker/containment.py" "${2:-extra}" "$work/containment.json"
    exit
fi

if [ "${1:-}" = "seeds" ]; then
    # Fig. 2 for other random seeds: run_demo.sh seeds 2 3 4 ...
    shift
    python "$repo/docker/seeds.py" "$work/seeds" "$@"
    exit
fi

if [ "${1:-}" = "std03" ]; then
    # the real data with the standard deviation of the paper's simulation, 0.3 times the maximum error
    for name in student_1 student_2 student_3 expert; do
        python -m ttpose.save_sample_pts "data/samples/$name"
        python -m ttpose.run data/meshes/matlab_logo_minkowski.ply --samples "data/samples/$name.npy" \
            --sample-err-max 1e-3 --sample-err-std 3e-4 --max-pose-bins 1e7 --save-path "data/$name.json" \
            | grep -E '^(bound|conf)'
    done
    exit
fi

time ./run_simulation_exp.sh
time ./run_real_exp.sh
./analyze_sim_exp.py
echo "[demo] authors' analyze_real_exp.py, unchanged:"
./analyze_real_exp.py || echo "[demo] it failed (it needs data/video.json, which is not in the repository)"
echo "[demo] the same script without the missing 'video' set:"
sed 's/\["expert", "video"\]/["expert"]/' analyze_real_exp.py > analyze_real_exp_4.py
python analyze_real_exp_4.py
python "$repo/docker/evaluate.py" "$work/experiments"
