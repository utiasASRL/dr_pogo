"""Trajectory errors of Dr-PoGO, computed without the authors' evaluation code and without pyboreas.

Ground truth: applanix/radar_poses.csv (pose of the radar at the time stamp of every image).
- ATE: RMSE of the 2D positions after the best SE(2) alignment (closed form with complex numbers).
- EPE: error of the last pose relative to the first one. The authors' eval.py reads the trajectories with a pandas header
  line and so loses the first pose: its EPE is relative to the second pose. Both are given ("epe_m", "epe_eval_py_m").
- KITTI odometry error: mean over segments of 100..800 m, start every 4 frames.
- Loop registrations: error against the ground truth, inliers under 1.5 m and 1 deg as in Table II of the paper.
"""
import json
import os

import numpy as np


def ground_truth(sequence_dir):
    """Times [us], positions, yaw and velocities in a plane that has the axes of a radar looking down (x east, y south)."""
    data = np.loadtxt(os.path.join(sequence_dir, "applanix", "radar_poses.csv"), delimiter=",", skiprows=1)
    times = np.loadtxt(os.path.join(sequence_dir, "applanix", "radar_poses.csv"), delimiter=",", skiprows=1,
                       usecols=0, dtype=np.int64)
    roll, pitch, yaw = data[:, 7], data[:, 8], data[:, 9]
    # first column of C_enu_sensor = roll(r) @ pitch(p) @ yaw(y) in the convention of Boreas
    east = np.cos(pitch) * np.cos(yaw)
    north = np.sin(roll) * np.sin(pitch) * np.cos(yaw) - np.cos(roll) * np.sin(yaw)
    return times, data[:, 1] - 1j * data[:, 2], np.unwrap(np.arctan2(-north, east)), data[:, 4] - 1j * data[:, 5]


def at(times, positions, yaws, speed, query):
    """Cubic Hermite interpolation of the positions (4 Hz) with the measured velocities, linear for the yaw.

    The estimates belong to the first azimuth of a scan, the ground truth to its middle, so the first query lies about
    0.12 s before the first pose: constant velocity is used there.
    """
    t = (times - times[0]) * 1e-6
    q = (np.asarray(query) - times[0]) * 1e-6
    k = np.clip(np.searchsorted(t, q, side="right") - 1, 0, len(t) - 2)
    h = t[k + 1] - t[k]
    s = (q - t[k]) / h
    value = ((2 * s**3 - 3 * s**2 + 1) * positions[k] + (s**3 - 2 * s**2 + s) * h * speed[k]
             + (-2 * s**3 + 3 * s**2) * positions[k + 1] + (s**3 - s**2) * h * speed[k + 1])
    value = np.where(q < t[0], positions[0] + q * speed[0], value)
    value = np.where(q > t[-1], positions[-1] + (q - t[-1]) * speed[-1], value)
    return value, yaws[k] + s * (yaws[k + 1] - yaws[k])


def ate(truth, estimate):
    a, b = truth - truth.mean(), estimate - estimate.mean()
    rotation = np.vdot(b, a)
    rotation /= abs(rotation)
    return float(np.sqrt(np.mean(np.abs(a - rotation * b) ** 2)))


def relative(p, yaw, i, j):
    return (p[j] - p[i]) * np.exp(-1j * yaw[i]), yaw[j] - yaw[i]


def epe(truth, truth_yaw, estimate, estimate_yaw):
    return float(abs(relative(truth, truth_yaw, 0, -1)[0] - relative(estimate, estimate_yaw, 0, -1)[0]))


def kitti(truth, truth_yaw, estimate, estimate_yaw):
    distance = np.concatenate(([0], np.cumsum(np.abs(np.diff(truth)))))
    translation, rotation = [], []
    for first in range(0, len(truth), 4):
        for length in range(100, 900, 100):
            last = np.searchsorted(distance, distance[first] + length, side="right")
            if last >= len(truth):
                continue
            p, a = relative(truth, truth_yaw, first, last)
            q, b = relative(estimate, estimate_yaw, first, last)
            translation.append(abs(p - q) / length)
            rotation.append(abs(np.angle(np.exp(1j * (a - b)))) / length)
    if not translation:
        return None, None
    return float(np.mean(translation) * 100), float(np.degrees(np.mean(rotation)) * 100)


def read_2d(path):
    times = np.loadtxt(path, usecols=0, dtype=np.int64)
    data = np.loadtxt(path)
    return times, data[:, 1] + 1j * data[:, 2], np.unwrap(data[:, 3])


def loops(path, truth):
    """Number of registrations, number of inliers, RMSE of the inliers [m, deg]."""
    rows = [line.split(",") for line in open(path, encoding="utf-8").read().split("\n")[1:] if line.strip()]
    if not rows:
        return {"registered": 0, "inliers": 0}
    i = np.array([int(row[0].split(".")[0]) for row in rows])
    j = np.array([int(row[1].split(".")[0]) for row in rows])
    xyt = np.array([[float(v) for v in row[2:5]] for row in rows])
    p_i, a_i = at(*truth, i)
    p_j, a_j = at(*truth, j)
    position = np.abs((p_j - p_i) * np.exp(-1j * a_i) - (xyt[:, 0] + 1j * xyt[:, 1]))
    angle = np.degrees(np.abs(np.angle(np.exp(1j * (a_j - a_i - xyt[:, 2])))))
    good = (position < 1.5) & (angle < 1.0)
    result = {"registered": len(rows), "inliers": int(good.sum())}
    if good.any():
        result["inlier_rmse_m"] = float(np.sqrt(np.mean(position[good] ** 2)))
        result["inlier_rmse_deg"] = float(np.sqrt(np.mean(angle[good] ** 2)))
    return result


def evaluate(sequence_dir, output_dir):
    truth = ground_truth(sequence_dir)
    name = os.path.basename(output_dir)
    result = {"sequence": name}
    for key, path in (("odometry", f"odometry_2d/{name}.txt"), ("dr_pogo", "pose_graph_traj.txt")):
        times, position, yaw = read_2d(os.path.join(output_dir, path))
        p, a = at(*truth, times)
        translation, rotation = kitti(p, a, position, yaw)
        result[key] = {"frames": len(times), "ate_m": ate(p, position), "epe_m": epe(p, a, position, yaw),
                       "epe_eval_py_m": epe(p[1:], a[1:], position[1:], yaw[1:]),
                       "kitti_percent": translation, "kitti_deg_per_100m": rotation}
    result["length_km"] = float(np.abs(np.diff(truth[1])).sum() / 1000)
    result["frames_in_sequence"] = len(truth[0])
    for key in ("coarse", "fine"):
        result[key] = loops(os.path.join(output_dir, f"{key}_registrations.csv"), truth)
    with open(os.path.join(output_dir, "errors.json"), "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1)
    return result
