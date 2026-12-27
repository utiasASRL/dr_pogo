---
venue: ICRA
year: 2026
repo: utiasASRL__dr_pogo
url: https://github.com/utiasASRL/dr_pogo
commit: "8655e0f (branch offline, all results); 69faf38 (branch main, only the gyro test)"
paper: "Dr-PoGO: Direct Radar Pose-Graph Optimization"
languages: Python, C++
ros: "none for the branch offline that was run (branch main: ROS 2)"
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/run_demo.py, docker/demo/evaluate.py, docker/demo/run_eval.py, docker/demo/fetch_boreas.py
base_image: ubuntu:24.04
gpu_required: "yes (CPU works, 5.6 s per frame on three cores)"
data: "downloaded: five complete Boreas / Boreas-RT sequences (radar, calibration, yaw gyro, ground truth; 13.8 GB, of which 10.4 GB new), public S3 bucket, no account"
demo: "DRO odometry, RaPlace, coarse and fine loop registration and pose graph on a Boreas sequence; ATE and end-pose error against the paper"
run_command: "docker build -t dr_pogo:demo . && docker run --rm --gpus all -v <data>/boreas:/data/boreas:ro -v <results>:/results dr_pogo:demo"
result: partial
result_detail: "ATE on three complete Boreas sequences 0.77 / 1.48 / 0.35 m (paper, Fig. 5: 0.75 / 1.32 / 0.55), Suburbs 0.52 m and Industrial 0.40 m (paper, route means: 0.75 and 1.58); our fixed criterion is not met (FAIL): end-pose error above its limit on three sequences (2.29, 1.01 and 7.31 m; with the authors' eval.py 0.68, 1.01 and 1.06 m) and odometry ATE of Industrial 37.4 m (paper, mean: 6.3)"
fixes: "log.save_local_maps, save_scans and max_scan_range set in dro/config.yaml (the shipped configurations stop with KeyError and save no maps); imu/imu_raw.csv linked to applanix/imu_raw.csv; eval.py run with the Agg backend; Python packages pinned; no upstream file edited"
image_size: 7.4 GB
build_minutes: 9
work_minutes: 325
date: "2026-12-26"
---

## Summary

Dr-PoGO is a radar SLAM: direct radar odometry (DRO), RaPlace loop closure, feature and direct registration of local maps, and a
pose graph. The branch `offline`, the version used for the paper, ran unmodified on five complete sequences.

- **Trajectory error is reproduced.** On the three Boreas sequences the ATE is 0.77, 1.48 and 0.35 m; Fig. 5 of the paper has
  0.75, 1.32 and 0.55 m (means 0.87 and 0.87 m). One Suburbs and one Industrial sequence of Boreas-RT give 0.52 and 0.40 m; the paper
  gives only route means, 0.75 and 1.58 m.
- **The criterion written before the first run is not met** (the first version of the demo printed FAIL for three of the five sequences): three end-pose errors and
  one odometry error are above their limits (see Result). The limits were not changed.
- **Two causes were found** in the offline code: the first scan has no valid motion estimate, and the gyro bias can be initialised
  while the car still brakes. The branch `main` already handles the bias and the first gyro time.
- In the branch `main`, `boreas_player.py` feeds the gyro of the 2020-2021 sequences with the wrong sign (tested).

The result is **partial**.

## Repository

- `main` (69faf38, 2026-08-21): ROS 2 package for online use. Only its odometry class was run, for the sign test below.
- `offline` (8655e0f, 2026-05-06): the scripts of the paper, "not maintained or tested since". Used for all numbers here.
- Other branches: `boreas_branch`, `build_fix`, `lyrical` (ROS 2 variants). No issues, two merged pull requests, both of the authors into `main` (2026-12-26).
- No neural network: torch is only used for arrays on the GPU.

## Steps

1. **Target.** Fig. 5 (ATE and EPE of 13 Boreas sequences) and Table I (means per route of Boreas-RT). Fig. 5 is a vector
   graphic: its curves were read from the PDF paths, assuming that the sequences are in order of date, as `eval.py` sorts them. The legend averages come out within 0.2 % and
   the maximum is 1.32 m, as in the text. The paper gives no KITTI odometry error.
2. **Sequences**, all complete: 2020-11-26-13-58, 2021-01-26-11-22 (snow, the worst ATE in Fig. 5) and 2021-07-20-17-33 from
   Fig. 5; 2024-12-03-12-54 (Suburbs) and 2024-12-05-14-12 (Industrial) from Boreas-RT.
3. **Criterion**, written at 13:27 before the first run and not changed:
   - A: Boreas ATE of each sequence <= 1.5 x Fig. 5, mean <= 1.09 m, each EPE <= 1.0 m;
   - B: Suburbs ATE <= 1.5 m, EPE <= 1.0 m; Industrial ATE <= 3.16 m, EPE <= 1.6 m;
   - C: odometry ATE <= 2 x Table I (19.1 m, 12.6 m); loop closure lowers the ATE everywhere, and its mean by a factor 2.
4. **Setup of the paper.** `config_dro_g.yaml` for Boreas (yaw gyro, no Doppler) and `config_dro_dg.yaml` for Boreas-RT (yaw gyro
   and Doppler), parameters unchanged. Three entries of `log` had to be set. With the shipped files:
   ```
   File "dro/radar_gp_state_estimation.py", line 109, in main
     opts['log']['max_scan_bins'] = config['log']['max_scan_range'] / res
   KeyError: 'max_scan_range'
   ```
   `save_scans` is missing too, and `save_local_maps` is false, while RaPlace reads the maps.
   `max_scan_range: 120` is the value of the branch `main`; it has no effect when scans are not saved.
5. **Gyro file.** The code reads `imu/imu_raw.csv`; Boreas has the file in `applanix/`. The demo makes a folder of links.
6. **README of `offline`**: it leaves out `dro/fine_registration.py`, which PoGO needs with the shipped configuration, and
   names `coarse_registration.py` instead of `coarse_registrations.py`.
7. **CPU test**: 5.6 s per frame on three cores, more than 6 hours per sequence. All complete runs used the GPU.
8. **Runs**: A, complete, five sequences; B, loop closure again for two sequences on the odometry of A; C, Industrial
   complete again with the image as built.
9. **Evaluator.** `evaluate.py` uses neither pyboreas nor the authors' code. After the second sequence its ground truth for the first
   scan was changed from extrapolation of positions to the measured velocity (EPE 2.304 -> 2.294 m), and the EPE from the second pose was added.
   The judged value is still the EPE from the first pose.

## Result

ATE / EPE in metres. "Eval.py" is the EPE of the authors' script, which starts at the second pose.

| Sequence | paper Dr-PoGO | ours, run A | EPE by `eval.py` | odometry ATE / EPE, ours | odometry, paper | judged |
| --- | --- | --- | --- | --- | --- | --- |
| 2020-11-26-13-58 | 0.75 / 0.10 (Fig. 5) | 0.77 / 0.13 | 0.13 | 10.0 / 41.9 | - | ok |
| 2021-01-26-11-22 | 1.32 / 0.32 (Fig. 5) | 1.48 / 0.56 | 0.55 | 21.0 / 83.5 | - | ok |
| 2021-07-20-17-33 | 0.55 / 0.76 (Fig. 5) | 0.35 / **2.29** | 0.68 | 51.4 / 237.6 | - | EPE limit 1.0 |
| 2024-12-03-12-54 Suburbs | 0.75 / 0.42 (mean, Table I) | 0.52 / **1.01** | 1.01 | 4.2 / 16.8 | 9.53 / 38.9 (mean) | EPE limit 1.0 |
| 2024-12-05-14-12 Industrial | 1.58 / 0.77 (mean, Table I) | 0.40 / **7.31** | 1.06 | **37.4** / 117.3 | 6.32 / 17.2 (mean) | EPE limit 1.6, odometry ATE limit 12.6 |

- The mean ATE of the five goes from 24.8 m to 0.70 m with loop closure. All ATE limits of Dr-PoGO are met.
- Both evaluators agree within 0.03 m on every ATE.
- With the EPE of `eval.py`, which the paper most probably used, 2021-07-20 and Industrial are inside their limits; Suburbs is
  still 1 cm above, and the Industrial odometry still fails. So the criterion is not met with either evaluator.

Repeat runs. The odometry is bit-identical (Industrial, runs A and C); the loop closure varies with the keyframes:

| Sequence | run | ATE / EPE [m] | EPE by `eval.py` | loops used | judged |
| --- | --- | --- | --- | --- | --- |
| 2020-11-26 | A | 0.77 / 0.13 | 0.13 | 56 | ok |
| 2020-11-26 | B (loop closure only) | 0.64 / 0.53 | 0.52 | 52 | ok |
| 2021-07-20 | A | 0.35 / 2.29 | 0.68 | 92 | NOT ok (EPE) |
| 2021-07-20 | B (loop closure only) | 0.49 / 2.00 | 0.92 | 89 | NOT ok (EPE) |
| Industrial | A | 0.40 / 7.31 | 1.06 | 54 | NOT ok (EPE, odometry) |
| Industrial | C (complete, image as built) | 0.40 / 6.88 | 0.68 | 48 | NOT ok (EPE, odometry) |

Output of run C:

```
[demo]   odometry ATE 37.371 m, EPE 117.291 m (117.443 m from the second pose, as eval.py), KITTI 0.637 % 0.2106 deg/100m
[demo]   dr_pogo  ATE 0.402 m, EPE 6.882 m (0.678 m from the second pose, as eval.py), KITTI 0.270 % 0.0981 deg/100m
[demo] boreas-2024-12-05-14-12 (Industrial): ATE 0.40 m (paper 1.58, limit 3.16), EPE 6.88 m (paper 0.77, limit 1.60), odometry ATE 37.37 m: NOT ok
[demo] RESULT: FAIL
```

Loops of run A (inlier: under 1.5 m and 1 deg, as in Table II):

| Sequence | proposed | coarse: registered / inliers | fine: registered / inliers | fine RMSE of inliers |
| --- | --- | --- | --- | --- |
| 2020-11-26 | 513 | 79 / 57 | 56 / 56 | 0.51 m, 0.31 deg |
| 2021-01-26 | 773 | 106 / 68 | 68 / 68 | 0.44 m, 0.20 deg |
| 2021-07-20 | 593 | 127 / 85 | 92 / 92 | 0.44 m, 0.19 deg |
| Suburbs (paper, mean: 130 / 101, 91.0 / 90.6, 0.34 m, 0.21 deg) | 479 | 76 / 57 | 52 / 52 | 0.31 m, 0.17 deg |
| Industrial (paper, mean: 72.6 / 54.8, 55.4 / 54.2, 0.27 m, 0.19 deg) | 157 | 59 / 55 | 54 / 54 | 0.24 m, 0.11 deg |

In run A the fine registration removes every outlier (paper: 98-99 % inliers); in run B of 2020-11-26 one of 52 remains.

KITTI odometry error of run A (own code, 2D): 0.199, 0.213, 0.811, 0.141 and 0.637 % in the order of the table. For orientation only: the
DRO paper gives a mean of 0.26 % for DRO-G on 13 other Boreas sequences.

Time per frame of the odometry: 0.22-0.32 s on an RTX 3090 shared with other jobs (paper: 0.104 s, RTX 5000 Mobile). Only an indication.

### Why the end-pose and odometry errors are high

- **First scan.** `odometryStep` has no local map for the first scan, so its motion is estimated as zero. In 2021-07-20 the car
  already moves at 9 m/s: the first step is 0.00 m instead of 2.28 m. In Industrial the gyro log starts 55 ms after the first azimuth;
  `ConstBodyVelGyro.setTime` then uses index `start_idx-1 = -1`, the end of the log, and the first pose is rotated by 131 deg.
- **The authors' `eval.py` does not see this**: `pd.read_csv` without `header=None` takes the first pose as a header
  (`utils.py`, `getDroPosesAndTimes` and `getPogoPosesAndTimes`).
- **Gyro bias.** `previous_vel_null` in `radar_gp_state_estimation.py` is set to True at the first stop and never reset. A later scan that
  ends a braking manoeuvre is then accepted at once. In Industrial the first bias is -5.1e-4 rad/s, while the gyro reads
  -0.5e-4 rad/s on average when the car stands. The bias explains the yaw drift of the odometry within 0.1 deg in 2020-11-26, 2021-01-26 and
  2021-07-20. A copy of the estimator outside the program gives the same bias (difference below 2e-5 rad/s). With the flag reset when the car moves, the rebuilt odometry has:

  | Odometry ATE / EPE [m] | as shipped | flag reset (computed afterwards, not a run; for real runs see "Test of this branch") |
  | --- | --- | --- |
  | 2020-11-26 | 10.0 / 41.9 | 1.1 / 1.7 |
  | 2021-01-26 | 21.0 / 83.5 | 15.9 / 63.1 |
  | 2021-07-20 | 51.4 / 235.6 | 37.7 / 168.2 |
  | Suburbs | 4.2 / 16.8 | 4.2 / 16.9 |
  | Industrial (paper, mean: 6.32 / 17.2) | 37.4 / 117.4 | 5.4 / 18.5 |

  With a mean of 6.32 m over five sequences, no single one can exceed 31.6 m. Was Table I made with another bias setting? Not known. The pose graph corrects the
  bias, so Dr-PoGO itself is hardly affected.
- The branch `main` asks for a window of slow scans before it takes a bias, and it moves the first gyro time before the first scan.
  Whether its first scan still has zero motion was not tested.

### Gyro sign in the branch `main` (sequences of 2020-2021)

`boreas_player.py:92-97` rotates `imu_raw.csv` with `T_radar_lidar * T_applanix_lidar^-1`. The raw file is not in the Applanix frame
but in the IMU body frame (x back, y left, z down; `DATA_REFERENCE.md` of pyboreas). The resulting yaw rate has slope -0.99995 against
the ground truth. The offline code negates it and is right. Test with the class `Dro` of `main`, without ROS, on the first 300 frames of
2020-11-26 (463 m, true yaw change -94.4 deg; Doppler off and `beta_corr_fact` 0.80 as in `config_dro_g.yaml`):

| Gyro | yaw change | ATE |
| --- | --- | --- |
| as `boreas_player.py` sends it | +94.8 deg | 134.9 m |
| opposite sign | -94.8 deg | 0.23 m |

The DMU gyro of Boreas-RT, the only data named in the README of `main`, takes another path in the code and was not tested in `main`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/utiasASRL__dr_pogo.git
cd utiasASRL__dr_pogo
python3 docker/demo/fetch_boreas.py <data>/boreas boreas-2020-11-26-13-58        # 1.7 GB, can be restarted
docker build -t dr_pogo:demo .
mkdir -p <results> && chmod 777 <results>
docker run --rm --gpus all -v <data>/boreas:/data/boreas:ro -v <results>:/results dr_pogo:demo
```

About 40 minutes on a shared RTX 3090. Other sequences are given by name, both to `fetch_boreas.py` and after the image name.
`boreas-2020-11-26-13-58 --frames 150 --stages dro` after the image name is a short test.

## Limitations / notes

- Three of the 13 Boreas sequences and two of the Boreas-RT sequences (the paper says 4 per route, five routes) were run; Skyway, Forest and Farm were not. The baselines
  and the ablations of Table III were not repeated.
- The two Boreas-RT sequences can only be compared with means over their routes, so their agreement is weak evidence.
- RaPlace takes as keyframes the scans that arrive after the previous Radon transform ends, so the loops depend on the CPU speed.
  Here one of 3.7 to 4.1 scans was a keyframe (Table IV of the paper suggests one of three).
- `raplace/config.yaml` has `max_odom_drift: 0.02`; the paper says 1 %. The shipped value was used.
- The ground truth of 2024-12-03 on the server is dated January 2026; that of the 2020-2021 sequences used here, May 2023.
- Every container ran with `--cpus=3 --memory=24g`; the build used three jobs. Versions of the Python packages are ours, because
  `requirements.txt` has none.

## Test of this branch

Done on 2026-12-26 with an image built from a fresh clone of the branch `osrr-docker`, which is based on `offline`. The containers had two CPU cores and shared an
RTX 3090.

**Differences from the version of the runs above.** The Dockerfile builds the checkout instead of a clone of commit 8655e0f (the same code). The demo
prints two separate answers: INSTALLATION (all steps ran, all frames have a pose, loops were found, lower ATE after the pose graph), which decides the exit
code, and COMPARISON WITH THE PAPER, with the same limits as before. `--strict` puts both in the exit code.

**Final test**, default command (2020-11-26-13-58, unchanged files of the authors, exit code 0):

```
[demo]   odometry ATE 10.017 m, EPE 41.918 m (41.919 m from the second pose, as eval.py), KITTI 0.199 % 0.0372 deg/100m
[demo]   dr_pogo  ATE 0.726 m, EPE 0.244 m (0.244 m from the second pose, as eval.py), KITTI 0.259 % 0.0196 deg/100m
[demo] boreas-2020-11-26-13-58 installation: poses for 4142 of 4142 frames: ok
[demo] boreas-2020-11-26-13-58 installation: 47 loops registered: ok
[demo] boreas-2020-11-26-13-58 installation: ATE 10.02 m before and 0.73 m after the pose graph: ok
[demo] boreas-2020-11-26-13-58 comparison: Dr-PoGO ATE 0.73 m, paper 0.75 m (Fig. 5), our limit 1.12 m: met
[demo] boreas-2020-11-26-13-58 comparison: Dr-PoGO end-pose error 0.24 m, paper 0.10 m (Fig. 5), our limit 1.00 m: met
[demo] INSTALLATION: OK
[demo] COMPARISON WITH THE PAPER (our own limits): met on 1 of 1 sequence(s)
```

It took 55 minutes on a busy computer. The other four sequences were not repeated with the unchanged files on this branch.

**Gyro bias, now a real run.** `previous_vel_null` was reset in a copy of `dro/radar_gp_state_estimation.py`:

```diff
                 previous_vel_null = True
+            elif use_gyro:
+                previous_vel_null = False
```

| ATE / EPE in metres | as shipped | flag reset (one real run each) |
| --- | --- | --- |
| Industrial, odometry | 37.4 / 117.3 | 5.36 / 19.7 |
| Industrial, Dr-PoGO | 0.40 / 6.88 (run C) | 0.64 / 6.56 |
| Industrial, first bias | -5.1e-4 rad/s | 0.9e-5 rad/s |
| 2020-11-26, odometry | 10.0 / 41.9 | 1.09 / 1.9 |
| 2020-11-26, first bias | -1.6e-5 rad/s | -5.1e-5 rad/s |

So the values computed afterwards (5.4 and 1.1 m) are confirmed by the program. The odometry of Industrial is now inside our limit (12.6 m) and near the mean of
the paper (6.32 m). Dr-PoGO itself does not improve there: 0.64 m is a little worse than 0.40 m, in one run, and the keyframes vary from run to run. In Industrial the
bias stays near zero after the reset, although the gyro shows about -0.5e-4 rad/s when the car stands: the first value is so small that the check
`> 2*abs(gyro_bias)` rejects most later measurements (the bias changed in 49 of 447 later slow scans). For 2020-11-26 only the odometry was run. The other
three sequences were not run with the reset; their values above are only computed.

The end-pose error of Dr-PoGO in Industrial stays high, because its cause is the first pose. The authors' repository `dro` (7ebf3da) has the same lines.
We found no comment or passage in the papers that explains the flag. The DRO paper says that the bias is taken whenever the velocity is under 5 cm/s, and
the branch `main` asks for seven slow scans in a row. Its configuration `config_dro_boreas_rt.yaml` has `estimate_gyro_bias: false`, so it takes no bias.

**Gyro sign in the branch `main`.**

- A least-squares fit of the raw rates to the Applanix solution (`gps_post_process.csv`) on 2020-11-26 and 2021-01-26 gives x_applanix = -y_raw, y_applanix = -x_raw,
  z_applanix = -z_raw, as `DATA_REFERENCE.md` of pyboreas says (raw file: x back, y left, z down). On 2021-07-20 the fit is less exact (0.95 to 0.96).
- Yaw rate in the radar frame (z down) against the ground truth: slope -1.00 with the lines of `boreas_player.py` and +1.00 with the offline code, on all three
  sequences. For the two Boreas-RT sequences the formula of `boreas_player.py` gives +1.00. This was only computed; `main` was not run on Boreas-RT.
- The test with 300 frames of 2020-11-26 was repeated with the lines of `boreas_player.py` taken from the file, on the CPU because the GPU was in use
  (`torch.cuda.synchronize` replaced by an empty function). The proposed change is
  `self.imu_gyr = -imu_pd[['angvel_y', 'angvel_x', 'angvel_z']].values` in line 97.

  | Gyro | yaw change (truth -94.4 deg) | ATE |
  | --- | --- | --- |
  | as sent | +94.8 deg | 40.5 m |
  | opposite sign | -94.8 deg | 0.23 m |
  | proposed change | -94.8 deg | 0.23 m |

  With the wrong sign the ATE was 134.9 m in the earlier test on the GPU. The scan registration fails there, so this number is not
  repeatable; the yaw is the same in both tests. The ROS 2 nodes themselves were not run.

## Reviewer note (2026-12-26)

- ATE of all eight result sets (runs A, B, C; odometry and Dr-PoGO) computed again with a separate script (linear interpolation of the ground
  truth, SVD alignment): 0.773, 1.482, 0.353, 0.516, 0.399 m in run A, 0.637 and 0.493 in run B, 0.402 in run C; odometry 10.0, 21.0, 51.4,
  4.2, 37.4 m. All frames of each sequence are there. The end-pose errors were not computed again.
- Gyro sign: the raw yaw rate of the three 2020-2021 sequences was compared with the course from the ground-truth velocities. The slope is
  -0.997, -0.995 and -1.001, so the raw file has z down. The offline code negates it (line 138); `boreas_player.py` of `main` rotates it as if z were up.
- Read in the source: `previous_vel_null` is set to False once per sequence (line 126) and never again; `max_scan_range` is needed at line 109 and
  missing in the shipped `config_dro_g.yaml`; `utils.py` reads the trajectories without `header=None`.
- The criterion file (13:27) is older than the first run and was not changed. The result stays **partial**: only 5 sequences, and the end-pose and
  odometry limits were missed, although the main measure (ATE) agrees with the paper.
