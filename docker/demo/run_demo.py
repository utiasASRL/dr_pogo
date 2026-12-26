"""Run the offline Dr-PoGO pipeline on Boreas sequences and compare the errors with the paper.

For every sequence the authors' scripts run in the order of their README (plus the fine registration, which the README
leaves out): DRO odometry, RaPlace, coarse registration, fine registration, pose graph, script_for_paper/eval.py.

The demo gives two separate answers:
- INSTALLATION: every step ended without an error, all frames have a pose, loops were found, and the pose graph has a lower
  ATE than the odometry. The exit code depends only on this.
- COMPARISON WITH THE PAPER: the limits that we (not the authors) wrote before the first run. They were missed on three of the
  five sequences of docker/REPLICATION_LOG.md, so "not met" there does not mean a broken build. --strict puts it in the exit code.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import yaml

import evaluate

SOURCE = "/opt/dr_pogo"
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {
    "dro": ["python3", "dro/radar_gp_state_estimation.py"],
    "raplace": ["python3", "raplace/raplace.py"],
    "coarse": ["python3", "coarse_registration/coarse_registrations.py"],
    "fine": ["python3", "dro/fine_registration.py"],
    "pogo": ["python3", "pogo/pogo.py"],
    "eval": ["python3", os.path.join(HERE, "run_eval.py")],
}
# sequence: (route, paper ATE, paper EPE, ATE limit, EPE limit, (paper odometry ATE, limit))
# Boreas: value of the sequence in Fig. 5. Boreas-RT: mean of the route in Table I.
PAPER = {
    "boreas-2020-11-26-13-58": ("Boreas", 0.749, 0.103, 1.5 * 0.749, 1.0, None),
    "boreas-2021-01-26-11-22": ("Boreas", 1.322, 0.324, 1.5 * 1.322, 1.0, None),
    "boreas-2021-07-20-17-33": ("Boreas", 0.550, 0.760, 1.5 * 0.550, 1.0, None),
    "boreas-2024-12-03-12-54": ("Suburbs", 0.75, 0.42, 1.5, 1.0, (9.53, 19.1)),
    "boreas-2024-12-05-14-12": ("Industrial", 1.58, 0.77, 3.16, 1.6, (6.32, 12.6)),
}


def write_config(work, sequence_dir):
    """Configuration of the authors for the data set, with the entries that their scripts need but the file lacks."""
    name = os.path.basename(sequence_dir)
    doppler = int(name.split("-")[1]) >= 2024
    with open(os.path.join(work, "dro", "config_dro_dg.yaml" if doppler else "config_dro_g.yaml"),
              encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["data"] = {"data_path": sequence_dir, "multi_sequence": False}
    # save_local_maps: RaPlace reads the maps; save_scans and max_scan_range: missing keys (value of the branch main);
    # save_images only draws pictures that are never written
    config["log"] = {"display": False, "save_images": False, "save_local_maps": True, "save_scans": False,
                     "max_scan_range": 120.0, "verbose": False}
    with open(os.path.join(work, "dro", "config.yaml"), "w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream)


def link_sequence(data, sequence, frames, out):
    """Folder of links to the sequence, with two differences: imu/imu_raw.csv, where the code looks for the Applanix gyro
    (Boreas has it in applanix/), and, for short tests, only the first frames in radar_poses.csv."""
    source = os.path.abspath(os.path.join(data, sequence))
    view = os.path.join(out, "data", sequence)
    shutil.rmtree(view, ignore_errors=True)
    os.makedirs(os.path.join(view, "imu"))
    for folder in ("radar", "calib"):
        os.symlink(os.path.join(source, folder), os.path.join(view, folder))
    os.makedirs(os.path.join(view, "applanix"))
    for name, target in (("applanix/gps_post_process.csv",) * 2, ("applanix/radar_poses.csv",) * 2,
                         ("applanix/imu_raw.csv", "imu/imu_raw.csv"), ("imu/dmu_imu.csv",) * 2):
        if os.path.exists(os.path.join(source, name)):
            os.symlink(os.path.join(source, name), os.path.join(view, target))
    if frames:
        path = os.path.join(view, "applanix", "radar_poses.csv")
        with open(path, encoding="utf-8") as stream:
            lines = stream.readlines()[:frames + 1]
        os.remove(path)
        with open(path, "w", encoding="utf-8") as stream:
            stream.writelines(lines)
    return view


def run_sequence(args, sequence):
    data = link_sequence(args.data, sequence, args.frames, args.out)
    work = os.path.join(args.out, sequence)
    if "dro" in args.stages:
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns(".git", "docker"))
        write_config(work, data)
    output = os.path.join(work, "output", sequence)
    for stage in args.stages:
        start = time.time()
        with open(os.path.join(work, f"{stage}.log"), "w", encoding="utf-8") as log:
            code = subprocess.run(STAGES[stage], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False,
                                  timeout=4 * 3600).returncode
        print(f"[demo] {sequence} {stage}: exit code {code}, {time.time() - start:.0f} s", flush=True)
        if code:
            with open(os.path.join(work, f"{stage}.log"), encoding="utf-8") as log:
                print("".join(log.readlines()[-15:]))
            return None
    if not os.path.exists(os.path.join(output, "pose_graph_traj.txt")):
        return None if "pogo" in args.stages else {}
    if not args.keep_maps:
        for folder in ("local_maps", "cumulated_returns", "scans"):
            shutil.rmtree(os.path.join(output, folder), ignore_errors=True)
    result = evaluate.evaluate(data, output)
    for key in ("odometry", "dr_pogo"):
        e = result[key]
        kitti = "" if e["kitti_percent"] is None else (f", KITTI {e['kitti_percent']:.3f} % "
                                                      f"{e['kitti_deg_per_100m']:.4f} deg/100m")
        print(f"[demo]   {key:8s} ATE {e['ate_m']:.3f} m, EPE {e['epe_m']:.3f} m "
              f"({e['epe_eval_py_m']:.3f} m from the second pose, as eval.py){kitti}")
    for key in ("coarse", "fine"):
        print(f"[demo]   {key} registration: {result[key]}")
    return result


def check_installation(sequence, result):
    checks = {
        f"poses for {result['dr_pogo']['frames']} of {result['frames_in_sequence']} frames":
            result["dr_pogo"]["frames"] >= result["frames_in_sequence"] - 1,
        f"{result['fine']['registered']} loops registered": result["fine"]["registered"] > 0,
        f"ATE {result['odometry']['ate_m']:.2f} m before and {result['dr_pogo']['ate_m']:.2f} m after the pose graph":
            result["dr_pogo"]["ate_m"] < result["odometry"]["ate_m"],
    }
    for text, ok in checks.items():
        print(f"[demo] {sequence} installation: {text}: {'ok' if ok else 'NOT ok'}")
    return all(checks.values())


def compare_with_paper(sequence, result):
    route, ate, epe, ate_limit, epe_limit, odometry = PAPER[sequence]
    source = "Fig. 5" if route == "Boreas" else f"mean of {route}, Table I"
    rows = [("Dr-PoGO ATE", result["dr_pogo"]["ate_m"], f"{ate:.2f}", ate_limit),
            ("Dr-PoGO end-pose error", result["dr_pogo"]["epe_m"], f"{epe:.2f}", epe_limit)]
    if odometry is not None:
        rows.append(("odometry ATE", result["odometry"]["ate_m"], f"{odometry[0]:.2f}", odometry[1]))
    for name, value, paper, limit in rows:
        print(f"[demo] {sequence} comparison: {name} {value:.2f} m, paper {paper} m ({source}), our limit {limit:.2f} m: "
              f"{'met' if value <= limit else 'NOT met'}")
    return all(value <= limit for _, value, _, limit in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequences", nargs="+")
    parser.add_argument("--data", default="/data/boreas")
    parser.add_argument("--out", default=os.environ.get("OUT_DIR", "/results"))
    parser.add_argument("--frames", type=int, default=0, help="only the first frames (test of the installation)")
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    parser.add_argument("--keep-maps", action="store_true", help="keep the local maps (about 10 GB per sequence)")
    parser.add_argument("--strict", action="store_true", help="exit code 1 also if the comparison is not met")
    args = parser.parse_args()

    installed, complete, compared = True, False, []
    for sequence in args.sequences:
        result = run_sequence(args, sequence)
        if result is None:
            installed = False
        elif result and not args.frames:
            complete = True
            installed = check_installation(sequence, result) and installed
            if sequence in PAPER:
                compared.append(compare_with_paper(sequence, result))
    note = "" if complete or not installed else " (the chosen steps ran; no complete sequence was evaluated)"
    print(f"[demo] INSTALLATION: {'OK' if installed else 'PROBLEM, see above'}{note}")
    if compared:
        print(f"[demo] COMPARISON WITH THE PAPER (our own limits): met on {sum(compared)} of {len(compared)} sequence(s)"
              + ("" if all(compared) else "; see docker/REPLICATION_LOG.md, this does not mean a broken installation"))
    return 0 if installed and (all(compared) or not args.strict) else 1


if __name__ == "__main__":
    sys.exit(main())
