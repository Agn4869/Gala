import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent

JOINT_NAMES = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
]

GROUPS = [
    ("Left leg", range(0, 6)),
    ("Right leg", range(6, 12)),
    ("Waist", range(12, 15)),
    ("Left arm", range(15, 22)),
    ("Right arm", range(22, 29)),
]


def parse_timestamp(csv_path: Path) -> str:
    match = re.search(r"(\d{8}_\d{6})", csv_path.stem)
    if match:
        return match.group(1)
    parent_match = re.fullmatch(r"\d{8}_\d{6}", csv_path.parent.name)
    if parent_match:
        return csv_path.parent.name
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def latest_csv(results_dir: Path) -> Path:
    candidates = sorted(
        [*results_dir.glob("*/lowstate.csv"), *results_dir.glob("*/logs_g1_*.csv")],
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No lowstate.csv or logs_g1_*.csv found under {results_dir}")
    return candidates[-1]


def resolve_csv_path(csv_arg: str | None, results_dir: Path) -> Path:
    if csv_arg is None:
        return latest_csv(results_dir)

    if re.fullmatch(r"\d{8}_\d{6}", csv_arg):
        for candidate in [results_dir / csv_arg / "lowstate.csv", results_dir / csv_arg / f"logs_g1_{csv_arg}.csv"]:
            if candidate.exists():
                return candidate

    raw_path = Path(csv_arg).expanduser()
    candidates = [raw_path] if raw_path.is_absolute() else [SCRIPT_DIR / raw_path, Path.cwd() / raw_path]
    for candidate in candidates:
        if candidate.is_dir():
            for file_name in ["lowstate.csv", f"logs_g1_{candidate.name}.csv"]:
                csv_candidate = candidate / file_name
                if csv_candidate.exists():
                    return csv_candidate.resolve()
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(csv_arg)


def resolve_dir(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def load_csv(csv_path: Path) -> tuple[list[str], np.ndarray]:
    with csv_path.open("r", newline="") as csv_file:
        reader = csv.reader(csv_file)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc
        first_data_row = next(reader, None)

    if first_data_row is None:
        raise ValueError(f"CSV file has no data rows: {csv_path}")

    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.size == 0:
        raise ValueError(f"CSV file has no data rows: {csv_path}")
    return header, data


def try_load_csv(csv_path: Path) -> tuple[list[str], np.ndarray] | None:
    if not csv_path.exists():
        return None
    try:
        return load_csv(csv_path)
    except ValueError as exc:
        print(f"warning: skipping {csv_path.name}: {exc}")
        return None


def column_map(header: list[str]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(header)}


def require_columns(cols: dict[str, int], names: list[str]) -> None:
    missing = [name for name in names if name not in cols]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")


def get_time(header: list[str], data: np.ndarray) -> np.ndarray:
    cols = column_map(header)
    if "elapsed" in cols:
        return data[:, cols["elapsed"]]
    require_columns(cols, ["timestamp"])
    timestamp = data[:, cols["timestamp"]]
    return timestamp - timestamp[0]


def get_motor_count(header: list[str]) -> int:
    motor_ids = []
    for name in header:
        match = re.fullmatch(r"motor_(\d+)_q", name)
        if match:
            motor_ids.append(int(match.group(1)))
    if not motor_ids:
        raise ValueError("No motor_*_q columns found in CSV")
    return max(motor_ids) + 1


def get_motor_matrix(header: list[str], data: np.ndarray, suffix: str, motor_count: int) -> np.ndarray:
    cols = column_map(header)
    names = [f"motor_{i}_{suffix}" for i in range(motor_count)]
    require_columns(cols, names)
    return np.column_stack([data[:, cols[name]] for name in names])


def motor_label(motor_id: int) -> str:
    if motor_id < len(JOINT_NAMES):
        return f"m{motor_id} {JOINT_NAMES[motor_id]}"
    return f"m{motor_id}"


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_overview(out_path: Path, source_name: str, time_s: np.ndarray, mode_machine: np.ndarray, q: np.ndarray, dq: np.ndarray) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    fig.suptitle(f"G1 LowState Overview - {source_name}", fontsize=14)

    axes[0].plot(time_s, mode_machine, linewidth=1.5)
    axes[0].set_ylabel("mode_machine")
    axes[0].set_xlabel("time (s)")
    axes[0].grid(True, alpha=0.3)

    extent = [time_s[0], time_s[-1], q.shape[1] - 0.5, -0.5]
    im_q = axes[1].imshow(q.T, aspect="auto", interpolation="nearest", extent=extent)
    axes[1].set_ylabel("motor id")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("Joint position q")
    axes[1].set_yticks(range(q.shape[1]))
    axes[1].set_yticklabels([f"m{i}" for i in range(q.shape[1])], fontsize=7)
    fig.colorbar(im_q, ax=axes[1], label="q")

    im_dq = axes[2].imshow(dq.T, aspect="auto", interpolation="nearest", extent=extent)
    axes[2].set_ylabel("motor id")
    axes[2].set_xlabel("time (s)")
    axes[2].set_title("Joint velocity dq")
    axes[2].set_yticks(range(dq.shape[1]))
    axes[2].set_yticklabels([f"m{i}" for i in range(dq.shape[1])], fontsize=7)
    fig.colorbar(im_dq, ax=axes[2], label="dq")

    save_figure(fig, out_path)


def plot_imu(out_path: Path, source_name: str, header: list[str], data: np.ndarray, time_s: np.ndarray) -> None:
    cols = column_map(header)
    rpy_names = ["imu_rpy_0", "imu_rpy_1", "imu_rpy_2"]
    gyro_names = ["imu_gyro_0", "imu_gyro_1", "imu_gyro_2"]
    require_columns(cols, rpy_names + gyro_names)

    rpy = np.column_stack([data[:, cols[name]] for name in rpy_names])
    gyro = np.column_stack([data[:, cols[name]] for name in gyro_names])

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, constrained_layout=True)
    fig.suptitle(f"G1 IMU - {source_name}", fontsize=14)

    for idx, label in enumerate(["roll", "pitch", "yaw"]):
        axes[0].plot(time_s, rpy[:, idx], label=label, linewidth=1.2)
    axes[0].set_ylabel("rpy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3)

    for idx, label in enumerate(["gyro_x", "gyro_y", "gyro_z"]):
        axes[1].plot(time_s, gyro[:, idx], label=label, linewidth=1.2)
    axes[1].set_ylabel("gyro")
    axes[1].set_xlabel("time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=3)

    save_figure(fig, out_path)


def plot_joint_groups(out_path: Path, source_name: str, time_s: np.ndarray, values: np.ndarray, value_name: str) -> None:
    fig, axes = plt.subplots(len(GROUPS), 1, figsize=(16, 14), sharex=True, constrained_layout=True)
    fig.suptitle(f"G1 Joint {value_name} - {source_name}", fontsize=14)

    for ax, (group_name, motor_range) in zip(axes, GROUPS):
        has_lines = False
        for motor_id in motor_range:
            if motor_id >= values.shape[1]:
                continue
            ax.plot(time_s, values[:, motor_id], label=motor_label(motor_id), linewidth=1.0)
            has_lines = True

        ax.set_title(group_name)
        ax.set_ylabel(value_name)
        ax.grid(True, alpha=0.3)
        if has_lines:
            ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=7)

    axes[-1].set_xlabel("time (s)")
    save_figure(fig, out_path)


def plot_odom(out_path: Path, source_name: str, header: list[str], data: np.ndarray) -> None:
    cols = column_map(header)
    require_columns(
        cols,
        [
            "position_x",
            "position_y",
            "position_z",
            "linear_velocity_x",
            "linear_velocity_y",
            "linear_velocity_z",
            "angular_velocity_x",
            "angular_velocity_y",
            "angular_velocity_z",
        ],
    )
    time_s = get_time(header, data)
    pos = np.column_stack([data[:, cols[name]] for name in ["position_x", "position_y", "position_z"]])
    lin_vel = np.column_stack([data[:, cols[name]] for name in ["linear_velocity_x", "linear_velocity_y", "linear_velocity_z"]])
    ang_vel = np.column_stack([data[:, cols[name]] for name in ["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]])

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(f"G1 OdoState - {source_name}", fontsize=14)

    axes[0, 0].plot(pos[:, 0], pos[:, 1], linewidth=1.5)
    axes[0, 0].scatter(pos[0, 0], pos[0, 1], s=25, label="start")
    axes[0, 0].scatter(pos[-1, 0], pos[-1, 1], s=25, label="end")
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    for idx, label in enumerate(["x", "y", "z"]):
        axes[0, 1].plot(time_s, pos[:, idx], label=label, linewidth=1.2)
    axes[0, 1].set_title("Position")
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best", ncol=3)

    for idx, label in enumerate(["vx", "vy", "vz"]):
        axes[1, 0].plot(time_s, lin_vel[:, idx], label=label, linewidth=1.2)
    axes[1, 0].set_title("Linear velocity")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best", ncol=3)

    for idx, label in enumerate(["wx", "wy", "wz"]):
        axes[1, 1].plot(time_s, ang_vel[:, idx], label=label, linewidth=1.2)
    axes[1, 1].set_title("Angular velocity")
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best", ncol=3)

    save_figure(fig, out_path)


def plot_nav_odometry(out_path: Path, source_name: str, header: list[str], data: np.ndarray) -> None:
    cols = column_map(header)
    require_columns(
        cols,
        [
            "pose_position_x",
            "pose_position_y",
            "pose_position_z",
            "twist_linear_x",
            "twist_linear_y",
            "twist_linear_z",
            "twist_angular_x",
            "twist_angular_y",
            "twist_angular_z",
        ],
    )
    time_s = get_time(header, data)
    pos = np.column_stack([data[:, cols[name]] for name in ["pose_position_x", "pose_position_y", "pose_position_z"]])
    lin_vel = np.column_stack([data[:, cols[name]] for name in ["twist_linear_x", "twist_linear_y", "twist_linear_z"]])
    ang_vel = np.column_stack([data[:, cols[name]] for name in ["twist_angular_x", "twist_angular_y", "twist_angular_z"]])

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(f"G1 nav_msgs/Odometry - {source_name}", fontsize=14)

    axes[0, 0].plot(pos[:, 0], pos[:, 1], linewidth=1.5)
    axes[0, 0].scatter(pos[0, 0], pos[0, 1], s=25, label="start")
    axes[0, 0].scatter(pos[-1, 0], pos[-1, 1], s=25, label="end")
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    for idx, label in enumerate(["x", "y", "z"]):
        axes[0, 1].plot(time_s, pos[:, idx], label=label, linewidth=1.2)
    axes[0, 1].set_title("Position")
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best", ncol=3)

    for idx, label in enumerate(["vx", "vy", "vz"]):
        axes[1, 0].plot(time_s, lin_vel[:, idx], label=label, linewidth=1.2)
    axes[1, 0].set_title("Linear velocity")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="best", ncol=3)

    for idx, label in enumerate(["wx", "wy", "wz"]):
        axes[1, 1].plot(time_s, ang_vel[:, idx], label=label, linewidth=1.2)
    axes[1, 1].set_title("Angular velocity")
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best", ncol=3)

    save_figure(fig, out_path)


def plot_imu_topic(out_path: Path, source_name: str, header: list[str], data: np.ndarray) -> None:
    cols = column_map(header)
    rpy_names = ["imu_rpy_0", "imu_rpy_1", "imu_rpy_2"]
    gyro_names = ["imu_gyro_0", "imu_gyro_1", "imu_gyro_2"]
    accel_names = ["imu_accel_0", "imu_accel_1", "imu_accel_2"]
    require_columns(cols, rpy_names + gyro_names + accel_names)
    time_s = get_time(header, data)

    rpy = np.column_stack([data[:, cols[name]] for name in rpy_names])
    gyro = np.column_stack([data[:, cols[name]] for name in gyro_names])
    accel = np.column_stack([data[:, cols[name]] for name in accel_names])

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    fig.suptitle(f"G1 IMU-like Topic - {source_name}", fontsize=14)

    for idx, label in enumerate(["roll", "pitch", "yaw"]):
        axes[0].plot(time_s, rpy[:, idx], label=label, linewidth=1.2)
    axes[0].set_ylabel("rpy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", ncol=3)

    for idx, label in enumerate(["gyro_x", "gyro_y", "gyro_z"]):
        axes[1].plot(time_s, gyro[:, idx], label=label, linewidth=1.2)
    axes[1].set_ylabel("gyro")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", ncol=3)

    for idx, label in enumerate(["accel_x", "accel_y", "accel_z"]):
        axes[2].plot(time_s, accel[:, idx], label=label, linewidth=1.2)
    axes[2].set_ylabel("accel")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best", ncol=3)

    save_figure(fig, out_path)


def plot_sport_mode(out_path: Path, source_name: str, header: list[str], data: np.ndarray) -> None:
    cols = column_map(header)
    require_columns(
        cols,
        [
            "mode",
            "gait_type",
            "position_x",
            "position_y",
            "position_z",
            "velocity_x",
            "velocity_y",
            "velocity_z",
            "yaw_speed",
            "foot_force_0",
            "foot_force_1",
            "foot_force_2",
            "foot_force_3",
        ],
    )
    time_s = get_time(header, data)

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True, constrained_layout=True)
    fig.suptitle(f"G1 SportModeState - {source_name}", fontsize=14)

    axes[0].plot(time_s, data[:, cols["mode"]], label="mode", linewidth=1.2)
    axes[0].plot(time_s, data[:, cols["gait_type"]], label="gait_type", linewidth=1.2)
    axes[0].set_ylabel("state")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", ncol=2)

    for name, label in [("position_x", "x"), ("position_y", "y"), ("position_z", "z")]:
        axes[1].plot(time_s, data[:, cols[name]], label=label, linewidth=1.2)
    axes[1].set_ylabel("position")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", ncol=3)

    for name, label in [("velocity_x", "vx"), ("velocity_y", "vy"), ("velocity_z", "vz"), ("yaw_speed", "yaw_speed")]:
        axes[2].plot(time_s, data[:, cols[name]], label=label, linewidth=1.2)
    axes[2].set_ylabel("velocity")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="best", ncol=4)

    for idx in range(4):
        axes[3].plot(time_s, data[:, cols[f"foot_force_{idx}"]], label=f"foot_{idx}", linewidth=1.2)
    axes[3].set_ylabel("foot force")
    axes[3].set_xlabel("time (s)")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best", ncol=4)

    save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CSV logs recorded by g1_lowstate_record.py.")
    parser.add_argument("csv_path", nargs="?", help="CSV path, run directory, or run id. Defaults to latest lowstate.csv/logs_g1_*.csv")
    parser.add_argument("--results-dir", default="results", help="Base results directory, relative to data_record/")
    parser.add_argument("--output-dir", help="Output directory. Defaults to the CSV run directory")
    args = parser.parse_args()

    results_dir = resolve_dir(args.results_dir)
    csv_path = resolve_csv_path(args.csv_path, results_dir)
    run_timestamp = parse_timestamp(csv_path)
    output_dir = resolve_dir(args.output_dir) if args.output_dir else csv_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    header, data = load_csv(csv_path)
    cols = column_map(header)
    motor_count = get_motor_count(header)
    if motor_count > len(JOINT_NAMES):
        print(f"warning: CSV has {motor_count} motors; labels are defined for {len(JOINT_NAMES)} motors.")

    time_s = get_time(header, data)
    require_columns(cols, ["mode_machine"])
    mode_machine = data[:, cols["mode_machine"]]
    q = get_motor_matrix(header, data, "q", motor_count)
    dq = get_motor_matrix(header, data, "dq", motor_count)

    source_name = csv_path.name
    plot_overview(output_dir / "00_overview.png", source_name, time_s, mode_machine, q, dq)
    plot_imu(output_dir / "01_imu.png", source_name, header, data, time_s)
    plot_joint_groups(output_dir / "02_joint_positions.png", source_name, time_s, q, "position q")
    plot_joint_groups(output_dir / "03_joint_velocities.png", source_name, time_s, dq, "velocity dq")
    if all(f"motor_{i}_tau_est" in cols for i in range(motor_count)):
        tau = get_motor_matrix(header, data, "tau_est", motor_count)
        plot_joint_groups(output_dir / "04_joint_tau_est.png", source_name, time_s, tau, "tau_est")

    odom_mode_loaded = try_load_csv(csv_path.parent / "odom_mode_state.csv")
    if odom_mode_loaded is not None:
        odom_mode_header, odom_mode_data = odom_mode_loaded
        plot_sport_mode(
            output_dir / "05_odom_mode_state.png",
            "odom_mode_state.csv",
            odom_mode_header,
            odom_mode_data,
        )

    odom_mode_lf_loaded = try_load_csv(csv_path.parent / "odom_mode_state_lf.csv")
    if odom_mode_lf_loaded is not None:
        odom_mode_lf_header, odom_mode_lf_data = odom_mode_lf_loaded
        plot_sport_mode(
            output_dir / "06_odom_mode_state_lf.png",
            "odom_mode_state_lf.csv",
            odom_mode_lf_header,
            odom_mode_lf_data,
        )

    odom_loaded = try_load_csv(csv_path.parent / "odo_state.csv")
    if odom_loaded is not None:
        odom_header, odom_data = odom_loaded
        plot_odom(output_dir / "07_odo_state.png", "odo_state.csv", odom_header, odom_data)

    nav_odom_loaded = try_load_csv(csv_path.parent / "nav_odometry.csv")
    if nav_odom_loaded is not None:
        nav_odom_header, nav_odom_data = nav_odom_loaded
        plot_nav_odometry(output_dir / "08_nav_odometry.png", "nav_odometry.csv", nav_odom_header, nav_odom_data)

    odom_mode_go_loaded = try_load_csv(csv_path.parent / "odom_mode_go_imu.csv")
    if odom_mode_go_loaded is not None:
        odom_mode_go_header, odom_mode_go_data = odom_mode_go_loaded
        plot_imu_topic(
            output_dir / "09_odom_mode_go_imu.png",
            "odom_mode_go_imu.csv",
            odom_mode_go_header,
            odom_mode_go_data,
        )

    odom_mode_hg_loaded = try_load_csv(csv_path.parent / "odom_mode_hg_imu.csv")
    if odom_mode_hg_loaded is not None:
        odom_mode_hg_header, odom_mode_hg_data = odom_mode_hg_loaded
        plot_imu_topic(
            output_dir / "10_odom_mode_hg_imu.png",
            "odom_mode_hg_imu.csv",
            odom_mode_hg_header,
            odom_mode_hg_data,
        )

    sport_loaded = try_load_csv(csv_path.parent / "sport_mode.csv")
    if sport_loaded is not None:
        sport_header, sport_data = sport_loaded
        plot_sport_mode(output_dir / "11_sport_mode.png", "sport_mode.csv", sport_header, sport_data)

    print(f"Input CSV: {csv_path}")
    print(f"Run id: {run_timestamp}")
    print(f"Visualization complete: {output_dir}")


if __name__ == "__main__":
    main()
