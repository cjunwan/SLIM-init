---
venue: IROS
year: 2026
repo: cjunwan__SLIM-init
url: https://github.com/cjunwan/SLIM-init
commit: 505d2a0
paper: Robust Structureless Monocular Visual-Inertial Initialization Exploiting Line Features and Vanishing Points
languages: C++
ros: none
upstream_docker: "Dockerfile works (dev image only: Ubuntu 22.04 + Ceres 2.0 + OpenCV 4.12 contrib; built with legacy builder --cpuset-cpus 0-2 to cap $(nproc))"
replication_files: docker/Dockerfile.demo, docker/demo/run_demo.sh, docker/demo/summarize.py, docker/demo/fetch_euroc.sh, docker/demo/remote_zip.py
base_image: osrr/cjunwan__slim-init:base (upstream docker/Dockerfile, FROM ubuntu:22.04)
gpu_required: "no"
data: downloaded EuRoC V1_01_easy ASL zip (1.15 GB, range-extracted from ETH Research Collection vicon_room1.zip) + V1_02_medium (668 MB, reused from the Stereo-NEC replication)
demo: headless run_euroc exhaustive protocol (a trial every 10 frames, 10 keyframes) on V1_01 and V1_02, full SLIM-init vs point-only ablation (VP + line residuals off = DRT-l), summary vs paper Table I
run_command: DOCKER_BUILDKIT=0 docker build --cpuset-cpus 0-2 -t osrr/cjunwan__slim-init:base -f docker/Dockerfile docker && docker build --progress=plain -t osrr/cjunwan__slim-init:demo -f docker/Dockerfile.demo . && docker/demo/fetch_euroc.sh /path/datasets && docker run --rm --name osrr_sliminit -v /path/datasets/EuRoC:/datasets/EuRoC:ro -v /path/out:/out osrr/cjunwan__slim-init:demo
result: success
result_detail: "EuRoC V1_01/V1_02 (443 windows, 161 evaluated): SLIM-init success 96.6%/90.3%, scale RMSE 0.100/0.085, gravity 3.224/0.939 deg, vel 0.042/0.085 m/s, pose 0.048/0.085 m (paper Table I: 0.100/0.085, 3.224/0.937, 0.042/0.084, 0.048/0.084); point-only matches paper DRT-l column; solve 4.4 ms median (paper 4.1 ms mean); RESULT: PASS"
fixes: show_track 1 default opens an OpenCV window -> demo configs set 0; driver prints no solve time -> sed-added [timing] print in the image copy of app/main.cpp; dead EuRoC ETH server -> HTTP-range extraction from ETH Research Collection; upstream OpenCV build uses $(nproc) -> legacy builder with --cpuset-cpus 0-2
image_size: 1.14 GB (base 1.12 GB)
build_minutes: 12
work_minutes: 45
date: "2026-12-06"
---

## Summary

SLIM-init builds with the upstream Docker recipe unchanged. The released evaluation driver (`run_euroc`) runs headless
in a thin layer on top of it. On EuRoC V1_01_easy and V1_02_medium, the paper's exhaustive protocol (a trial every
10 raw frames, 10 keyframes per trial) reproduces the paper's Table I numbers for SLIM-init almost exactly
(scale, gravity, velocity and pose RMSE agree to within 0.001-0.002). The point-only ablation (VP residual and line
residuals off) reproduces the DRT-l column of Table I, so the claimed improvement over the point baseline is visible:
on V1_01, scale goes from 0.127 to 0.100, velocity from 0.059 to 0.042 m/s and pose from 0.067 to 0.048 m. The median
solve time is about 4.4 ms on CPU, close to the paper's 4.141 ms mean. CPU only; no GPU path exists or is needed.

## Repository

- C++17, CMake; `app/main.cpp` is the only executable (`run_euroc <config.yaml> <tag>`): an evaluation driver that
  slides windows over an EuRoC sequence and compares each initialization to ground truth (Sim(3) alignment).
- `src/initMethod/drtVioInit.cpp` (base class from DRT-VIO-Init, gyro bias with an optional VP residual) and
  `src/initMethod/slimInit.cpp` (LiGT positions + linear alignment with line epipolar / line-normal residuals);
  `src/featureTracker/` (KLT points, EdgeDrawing line tracker, VP); `config/euroc.yaml` (all switches).
- Upstream `docker/Dockerfile` is a development image: Ubuntu 22.04 with Ceres/Eigen/glog from apt and OpenCV 4.12
  plus contrib (`line_descriptor`, `ximgproc`) built from source. You are expected to build the repo inside it
  interactively.
- There is no separate baseline executable. The point-only baseline is the same code with `vp_use_residual: 0`,
  `line_residual_weight: 0`, `line_use_normal_residual: 0` and `line_use_epipolar_residual: 0`. Its numbers match
  the paper's "DRT-l" row.

## Steps

1. Read the README, CMakeLists, `app/main.cpp`, `slimInit.cpp` and `config/euroc.yaml`, and the paper (arXiv 2609.21186)
   for Tables I and II and Fig. 5.
2. Upstream image: `docker/Dockerfile` builds OpenCV with `-j$(nproc)` (16). To respect the CPU cap without editing it,
   I built with the legacy builder and `--cpuset-cpus 0-2`, so `nproc` reports 3:
   `DOCKER_BUILDKIT=0 docker build --cpuset-cpus 0-2 -t osrr/cjunwan__slim-init:base -f docker/Dockerfile docker`.
   It succeeded in about 11 min (the `numpy` message in the OpenCV cmake output is harmless).
3. `docker/Dockerfile.demo` is FROM that image. It copies the repo, adds python3 and builds `run_euroc` with `make -j3`
   (about 1 min). The paper reports solve time (Fig. 5), but the driver never prints it. In the image copy only, a
   `sed` wraps `pDrtVioInit->process()` with `ticToc` and prints `[timing] solve_ms=... ok=...`.
4. Data: the old ETH EuRoC server is gone. `docker/demo/fetch_euroc.sh` (reused from the Stereo-NEC replication)
   extracts `vicon_room1/V1_01_easy/V1_01_easy.zip` (1.15 GB) from the 6 GB Research Collection zip using HTTP range
   requests (about 9 min). V1_02_medium was hard-linked from the Stereo-NEC scratch data. Machine Hall and Vicon Room 2
   are in other Research Collection archives that I did not locate, so MH_01 and V2_01 were not run.
5. `docker/demo/run_demo.sh` writes one config per (sequence, mode):
   - `data_path` and `output_path` point into the container;
   - `show_track: 0` (the upstream default of 1 opens an OpenCV window);
   - the `point` mode disables the VP and line residuals;
   - `ACC_CHECK` controls `acc_check_enable`.

   It runs the sequences in parallel, 3 jobs at a time, and `docker/demo/summarize.py` parses the result files and
   the `[timing]` lines. I fixed one bug in my first summarizer: `init_windows_ge10` already includes the windows
   rejected by the acceleration check.
6. Run 1 and the final run (rebuilt image) gave identical accuracy numbers: the method is deterministic. An extra run
   on V1_02 with `ACC_CHECK=0` evaluates all windows (see the results below).

## Result

Final run (`run_final.log`; host load 8.1 at start and 3.3-4.6 during the run, 16 cores, 3 jobs, CPU only):

```
[demo] sequences: V1_01_easy V1_02_medium  | modes: slim point | jobs: 3 | acc_check: 1 | host load: 8.07 8.71 9.55
[demo] slim V1_02_medium exit=0 wall=238s load=3.58
[demo] point V1_01_easy exit=0 wall=357s load=3.28
[demo] slim V1_01_easy exit=0 wall=358s load=3.28
[demo] point V1_02_medium exit=0 wall=102s load=4.61
seq           mode    win  eval  acc skip  succ   rate%    all%  scale   grav    vel   pose bg_err% ms_mean  ms_med
V1_01_easy    slim    282    89  193    0    86   96.63   30.50  0.100  3.224  0.042  0.048   0.884    5.71    4.35
V1_01_easy    point   282    89  193    0    84   94.38   29.79  0.127  3.245  0.059  0.067   0.883    5.45    4.18
V1_02_medium  slim    161    72   89    0    65   90.28   40.37  0.085  0.939  0.085  0.085   2.405    5.87    4.37
V1_02_medium  point   161    72   89    0    66   91.67   40.99  0.091  0.914  0.093  0.102   2.404    3.84    3.68
paper Table I (Ours | DRT-l) scale/grav/vel/pose:
  V1_01_easy    (0.1, 3.224, 0.042, 0.048) | (0.127, 3.25, 0.058, 0.067)
  V1_02_medium  (0.085, 0.937, 0.084, 0.084) | (0.091, 0.914, 0.093, 0.102)
[demo] RESULT: PASS
```

Column meanings:
- `win`: all trials (one every 10 frames).
- `acc`: windows rejected by the driver's accelerometer-excitation check.
- `eval`: windows on which the solver actually ran. There were 0 solver failures.
- `succ`: windows with |s-1| < 0.5, the paper's success definition. The RMSEs are computed over these windows only.
- `bg_err%`: mean relative error of the gyro-bias magnitude.

Comparison with the paper:
- **Accuracy (Table I):** SLIM-init and the point-only (DRT-l) results agree with the paper to within 0.001-0.005 on
  every metric for both sequences.
- **Success rate (Table II):** Vicon Room 1 is 73.14% (Ours) vs 72.08% (DRT-l) in the paper. Here it is 96.6% / 90.3%
  of the evaluated windows, or 30.5% / 40.4% of all windows. With the acceleration check disabled (V1_02, 159
  windows evaluated), it is 87.4% for both modes, with scale 0.093 vs 0.103 and pose 0.088 vs 0.107 m. None of these
  denominators reproduces the paper's success percentages, so Table II could not be matched exactly. SLIM-init is
  within ±2 successes of the point-only baseline.
- **Gyro bias:** the paper's ablation reports an EuRoC average of 1.913% with the VP residual and 1.941% without it.
  Here the VP residual changes the mean error only in the 4th digit: 0.884 vs 0.883% on V1_01, 2.405 vs 2.404% on V1_02.
- **Solve time (Fig. 5):** the paper reports a 4.141 ms mean for Ours and 4.150 ms for DRT-l on an i9-12900K. Here
  the median is 4.35-4.37 ms (slim) and 3.7-4.2 ms (point), with means of 5.7-5.9 ms. Run 1, at host load 8.6-10,
  gave means of 8.6-9.7 ms with the same medians, so the means are inflated by outliers on a shared host.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/cjunwan__SLIM-init.git
cd cjunwan__SLIM-init
DOCKER_BUILDKIT=0 docker build --cpuset-cpus 0-2 -t osrr/cjunwan__slim-init:base -f docker/Dockerfile docker
docker build --progress=plain -t osrr/cjunwan__slim-init:demo -f docker/Dockerfile.demo .
docker/demo/fetch_euroc.sh $PWD/data V1_01_easy V1_02_medium
S=$PWD
docker run --rm --name osrr_sliminit --cpus 3 -v $S/data/EuRoC:/datasets/EuRoC:ro -v $S/out_final:/out osrr/cjunwan__slim-init:demo
# options: -e SEQS="V1_02_medium" -e MODES="slim point" -e JOBS=3 -e ACC_CHECK=0
```

Per-run outputs: `<mode>_<seq>.log` and `result_<mode>/slim_init_<seq>.txt` in the mounted `/out`.

Wall time is about 6 min for both sequences in both modes, with 3 parallel jobs.

## Limitations / notes

- Only 2 of the 11 EuRoC sequences (both Vicon Room 1) were run, because of the < 2 GB download budget and because
  only the vicon_room1 archive URL is known. The fetch script handles V1_0x only.
- The Table II success rates do not match under either denominator I tried. The paper does not define which windows
  count. The acceleration gating in the released driver rejects 55-68% of the windows on V1_01/V1_02.
- Solve timing comes from a one-line instrumentation added in the image copy of `app/main.cpp`. No tracked upstream
  file was modified. Times were measured on CPU with 3 parallel jobs on a shared host (load 3-10), not on the
  paper's i9-12900K.
- The custom degenerate KAIST sequences (Tables III/IV) are not released, so they were not evaluated.
- The point-only mode still runs the line tracker (its cost is not part of the solve time). It is the in-code
  ablation, not the original DRT-VIO-Init repository, although its numbers match the paper's DRT-l row.
