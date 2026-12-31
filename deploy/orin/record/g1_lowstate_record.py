import argparse
import csv
import json
import threading
import time
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

try:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import OdoState_
except ImportError:
    OdoState_ = None

try:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_
except ImportError:
    HandState_ = None

try:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_ as HGIMUState_
except ImportError:
    HGIMUState_ = None

try:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
except ImportError:
    SportModeState_ = None

try:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import IMUState_ as GoIMUState_
except ImportError:
    GoIMUState_ = None

try:
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_ as NavOdometry_
except ImportError:
    NavOdometry_ = None

try:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
except ImportError:
    MotionSwitcherClient = None

try:
    from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
except ImportError:
    try:
        from unitree_sdk2py.b2.robot_state.robot_state_client import RobotStateClient
    except ImportError:
        RobotStateClient = None


SCRIPT_DIR = Path(__file__).resolve().parent

COMMON_HEADER = ["timestamp", "host_monotonic_ns", "elapsed", "recv_seq", "topic_index"]
IMU_HEADER = [
    "imu_quat_0",
    "imu_quat_1",
    "imu_quat_2",
    "imu_quat_3",
    "imu_gyro_0",
    "imu_gyro_1",
    "imu_gyro_2",
    "imu_accel_0",
    "imu_accel_1",
    "imu_accel_2",
    "imu_rpy_0",
    "imu_rpy_1",
    "imu_rpy_2",
    "imu_temperature",
]
PATH_POINT_FIELDS = ["t_from_start", "x", "y", "yaw", "vx", "vy", "vyaw"]


class CsvSink:
    def __init__(self, path: Path, header: list[str], flush_every: int, auto_sequence: bool = False):
        self.path = path
        self.flush_every = max(1, flush_every)
        self.auto_sequence = auto_sequence
        self.count = 0
        self._lock = threading.Lock()
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(header)

    def write(self, row: list[Any]) -> None:
        with self._lock:
            if self.auto_sequence and len(row) > 3:
                row[3] = self.count + 1
            self._writer.writerow(row)
            self.count += 1
            if self.count % self.flush_every == 0:
                self._file.flush()

    def flush(self) -> None:
        with self._lock:
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.flush()
            self._file.close()


class JsonlSink:
    def __init__(self, path: Path, flush_every: int):
        self.path = path
        self.flush_every = max(1, flush_every)
        self.count = 0
        self._lock = threading.Lock()
        self._file = path.open("w", encoding="utf-8")

    def write(self, obj: dict[str, Any]) -> None:
        with self._lock:
            self.count += 1
            obj["recv_seq"] = self.count
            self._file.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=True) + "\n")
            if self.count % self.flush_every == 0:
                self._file.flush()

    def flush(self) -> None:
        with self._lock:
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.flush()
            self._file.close()


class TopicCounter:
    def __init__(self, topics: list[str]):
        self.topics = list(topics)
        self.counts = [0 for _ in self.topics]
        self._lock = threading.Lock()

    def increment(self, topic_index: int) -> None:
        with self._lock:
            if 0 <= topic_index < len(self.counts):
                self.counts[topic_index] += 1

    def snapshot(self) -> list[int]:
        with self._lock:
            return list(self.counts)

    def as_dict(self) -> dict[str, int]:
        with self._lock:
            return {topic: self.counts[idx] for idx, topic in enumerate(self.topics)}


def resolve_results_dir(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return SCRIPT_DIR / path


def time_prefix(start_time: float) -> list[float | int]:
    now = time.time()
    return [now, time.monotonic_ns(), now - start_time]


def array_values(value: Any, count: int, fill: float | int = 0) -> list[Any]:
    try:
        values = list(value)
    except TypeError:
        values = []
    return [values[i] if i < len(values) else fill for i in range(count)]


def object_to_plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): object_to_plain(v) for k, v in value.items()}
    if is_dataclass(value):
        return {field.name: object_to_plain(getattr(value, field.name)) for field in fields(value)}
    if hasattr(value, "__dict__"):
        return {
            str(key): object_to_plain(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [object_to_plain(item) for item in value]
    if not isinstance(value, (bytes, bytearray)):
        try:
            return [object_to_plain(item) for item in value]
        except TypeError:
            pass
    return str(value)


def build_lowstate_header(motor_count: int) -> list[str]:
    header = [
        *COMMON_HEADER,
        "version_0",
        "version_1",
        "mode_pr",
        "mode_machine",
        "tick",
        *IMU_HEADER,
    ]

    for i in range(motor_count):
        header.extend(
            [
                f"motor_{i}_mode",
                f"motor_{i}_q",
                f"motor_{i}_dq",
                f"motor_{i}_ddq",
                f"motor_{i}_tau_est",
                f"motor_{i}_temperature_0",
                f"motor_{i}_temperature_1",
                f"motor_{i}_vol",
                f"motor_{i}_sensor_0",
                f"motor_{i}_sensor_1",
                f"motor_{i}_motorstate",
                f"motor_{i}_reserve_0",
                f"motor_{i}_reserve_1",
                f"motor_{i}_reserve_2",
                f"motor_{i}_reserve_3",
            ]
        )

    header.extend([f"wireless_remote_{i}" for i in range(40)])
    header.extend([f"reserve_{i}" for i in range(4)])
    header.append("crc")
    return header


def lowstate_row(msg: LowState_, start_time: float, recv_seq: int, topic_index: int, motor_count: int) -> list[Any]:
    imu = msg.imu_state
    row = [
        *time_prefix(start_time),
        recv_seq,
        topic_index,
        *array_values(getattr(msg, "version", []), 2),
        getattr(msg, "mode_pr", -1),
        getattr(msg, "mode_machine", -1),
        getattr(msg, "tick", 0),
        *array_values(getattr(imu, "quaternion", []), 4),
        *array_values(getattr(imu, "gyroscope", []), 3),
        *array_values(getattr(imu, "accelerometer", []), 3),
        *array_values(getattr(imu, "rpy", []), 3),
        getattr(imu, "temperature", 0),
    ]

    motors = list(getattr(msg, "motor_state", []))
    for i in range(motor_count):
        motor = motors[i] if i < len(motors) else None
        row.extend(
            [
                getattr(motor, "mode", 0),
                getattr(motor, "q", 0.0),
                getattr(motor, "dq", 0.0),
                getattr(motor, "ddq", 0.0),
                getattr(motor, "tau_est", 0.0),
                *array_values(getattr(motor, "temperature", []), 2),
                getattr(motor, "vol", 0.0),
                *array_values(getattr(motor, "sensor", []), 2),
                getattr(motor, "motorstate", 0),
                *array_values(getattr(motor, "reserve", []), 4),
            ]
        )

    row.extend(array_values(getattr(msg, "wireless_remote", []), 40))
    row.extend(array_values(getattr(msg, "reserve", []), 4))
    row.append(getattr(msg, "crc", 0))
    return row


def build_odo_header() -> list[str]:
    return [
        *COMMON_HEADER,
        "version_0",
        "version_1",
        "tick",
        "position_x",
        "position_y",
        "position_z",
        "orientation_x",
        "orientation_y",
        "orientation_z",
        "orientation_w",
        "linear_velocity_x",
        "linear_velocity_y",
        "linear_velocity_z",
        "angular_velocity_x",
        "angular_velocity_y",
        "angular_velocity_z",
        "crc",
    ]


def build_imu_topic_header() -> list[str]:
    return [*COMMON_HEADER, *IMU_HEADER]


def imu_topic_row(msg: Any, start_time: float, recv_seq: int, topic_index: int) -> list[Any]:
    return [
        *time_prefix(start_time),
        recv_seq,
        topic_index,
        *array_values(getattr(msg, "quaternion", []), 4),
        *array_values(getattr(msg, "gyroscope", []), 3),
        *array_values(getattr(msg, "accelerometer", []), 3),
        *array_values(getattr(msg, "rpy", []), 3),
        getattr(msg, "temperature", 0),
    ]


def odo_row(msg: Any, start_time: float, recv_seq: int, topic_index: int) -> list[Any]:
    return [
        *time_prefix(start_time),
        recv_seq,
        topic_index,
        *array_values(getattr(msg, "version", []), 2),
        getattr(msg, "tick", 0),
        *array_values(getattr(msg, "position", []), 3),
        *array_values(getattr(msg, "orientation", []), 4),
        *array_values(getattr(msg, "linear_velocity", []), 3),
        *array_values(getattr(msg, "angular_velocity", []), 3),
        getattr(msg, "crc", 0),
    ]


def build_nav_odom_header() -> list[str]:
    header = [
        *COMMON_HEADER,
        "stamp_sec",
        "stamp_nanosec",
        "pose_position_x",
        "pose_position_y",
        "pose_position_z",
        "pose_orientation_x",
        "pose_orientation_y",
        "pose_orientation_z",
        "pose_orientation_w",
        "twist_linear_x",
        "twist_linear_y",
        "twist_linear_z",
        "twist_angular_x",
        "twist_angular_y",
        "twist_angular_z",
    ]
    header.extend([f"pose_covariance_{i}" for i in range(36)])
    header.extend([f"twist_covariance_{i}" for i in range(36)])
    return header


def xyz_values(value: Any) -> list[Any]:
    return [getattr(value, "x", 0.0), getattr(value, "y", 0.0), getattr(value, "z", 0.0)]


def quat_values(value: Any) -> list[Any]:
    return [
        getattr(value, "x", 0.0),
        getattr(value, "y", 0.0),
        getattr(value, "z", 0.0),
        getattr(value, "w", 0.0),
    ]


def nav_odom_row(msg: Any, start_time: float, recv_seq: int, topic_index: int) -> list[Any]:
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    pose_with_cov = getattr(msg, "pose", None)
    pose = getattr(pose_with_cov, "pose", None)
    twist_with_cov = getattr(msg, "twist", None)
    twist = getattr(twist_with_cov, "twist", None)
    return [
        *time_prefix(start_time),
        recv_seq,
        topic_index,
        getattr(stamp, "sec", 0),
        getattr(stamp, "nanosec", 0),
        *xyz_values(getattr(pose, "position", None)),
        *quat_values(getattr(pose, "orientation", None)),
        *xyz_values(getattr(twist, "linear", None)),
        *xyz_values(getattr(twist, "angular", None)),
        *array_values(getattr(pose_with_cov, "covariance", []), 36),
        *array_values(getattr(twist_with_cov, "covariance", []), 36),
    ]


def build_sport_header(path_point_count: int) -> list[str]:
    header = [
        *COMMON_HEADER,
        "stamp_sec",
        "stamp_nanosec",
        "error_code",
        *IMU_HEADER,
        "mode",
        "progress",
        "gait_type",
        "foot_raise_height",
        "position_x",
        "position_y",
        "position_z",
        "body_height",
        "velocity_x",
        "velocity_y",
        "velocity_z",
        "yaw_speed",
    ]
    header.extend([f"range_obstacle_{i}" for i in range(4)])
    header.extend([f"foot_force_{i}" for i in range(4)])
    header.extend([f"foot_position_body_{i}" for i in range(12)])
    header.extend([f"foot_speed_body_{i}" for i in range(12)])
    for point_id in range(path_point_count):
        header.extend([f"path_point_{point_id}_{field}" for field in PATH_POINT_FIELDS])
    return header


def sport_row(msg: Any, start_time: float, recv_seq: int, topic_index: int, path_point_count: int) -> list[Any]:
    imu = msg.imu_state
    stamp = getattr(msg, "stamp", None)
    row = [
        *time_prefix(start_time),
        recv_seq,
        topic_index,
        getattr(stamp, "sec", 0),
        getattr(stamp, "nanosec", 0),
        getattr(msg, "error_code", 0),
        *array_values(getattr(imu, "quaternion", []), 4),
        *array_values(getattr(imu, "gyroscope", []), 3),
        *array_values(getattr(imu, "accelerometer", []), 3),
        *array_values(getattr(imu, "rpy", []), 3),
        getattr(imu, "temperature", 0),
        getattr(msg, "mode", 0),
        getattr(msg, "progress", 0.0),
        getattr(msg, "gait_type", 0),
        getattr(msg, "foot_raise_height", 0.0),
        *array_values(getattr(msg, "position", []), 3),
        getattr(msg, "body_height", 0.0),
        *array_values(getattr(msg, "velocity", []), 3),
        getattr(msg, "yaw_speed", 0.0),
        *array_values(getattr(msg, "range_obstacle", []), 4),
        *array_values(getattr(msg, "foot_force", []), 4),
        *array_values(getattr(msg, "foot_position_body", []), 12),
        *array_values(getattr(msg, "foot_speed_body", []), 12),
    ]

    path_points = list(getattr(msg, "path_point", []))
    for i in range(path_point_count):
        point = path_points[i] if i < len(path_points) else None
        row.extend([getattr(point, field, 0.0) for field in PATH_POINT_FIELDS])
    return row


def write_manifest(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as manifest_file:
        json.dump(data, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")


def add_subscriber(
    subscribers: list[Any],
    topic: str,
    msg_type: Any,
    callback: Any,
    queue_len: int,
    label: str,
) -> None:
    subscriber = ChannelSubscriber(topic, msg_type)
    subscriber.Init(callback, queue_len)
    subscribers.append(subscriber)
    print(f"Subscribed {label}: {topic}")


def make_lowstate_callback(
    sink: CsvSink,
    counter: TopicCounter,
    start_time: float,
    topic_index: int,
    motor_count: int,
) -> Any:
    def callback(msg: LowState_) -> None:
        counter.increment(topic_index)
        sink.write(lowstate_row(msg, start_time, 0, topic_index, motor_count))

    return callback


def make_odo_callback(sink: CsvSink, counter: TopicCounter, start_time: float, topic_index: int) -> Any:
    def callback(msg: Any) -> None:
        counter.increment(topic_index)
        sink.write(odo_row(msg, start_time, 0, topic_index))

    return callback


def make_nav_odom_callback(sink: CsvSink, counter: TopicCounter, start_time: float, topic_index: int) -> Any:
    def callback(msg: Any) -> None:
        counter.increment(topic_index)
        sink.write(nav_odom_row(msg, start_time, 0, topic_index))

    return callback


def make_imu_topic_callback(sink: CsvSink, counter: TopicCounter, start_time: float, topic_index: int) -> Any:
    def callback(msg: Any) -> None:
        counter.increment(topic_index)
        sink.write(imu_topic_row(msg, start_time, 0, topic_index))

    return callback


def make_sport_callback(
    sink: CsvSink,
    counter: TopicCounter,
    start_time: float,
    topic_index: int,
    path_point_count: int,
) -> Any:
    def callback(msg: Any) -> None:
        counter.increment(topic_index)
        sink.write(sport_row(msg, start_time, 0, topic_index, path_point_count))

    return callback


def make_hand_callback(
    sink: JsonlSink,
    counter: TopicCounter,
    start_time: float,
    topic: str,
    topic_index: int,
) -> Any:
    def callback(msg: Any) -> None:
        counter.increment(topic_index)
        sink.write(
            {
                "timestamp": time.time(),
                "host_monotonic_ns": time.monotonic_ns(),
                "elapsed": time.time() - start_time,
                "topic_index": topic_index,
                "topic": topic,
                "data": object_to_plain(msg),
            }
        )

    return callback


def client_poll_loop(
    args: argparse.Namespace,
    start_time: float,
    stop_event: threading.Event,
    robot_sink: JsonlSink,
    motion_sink: JsonlSink,
) -> None:
    robot_client = None
    motion_client = None

    if not args.disable_robot_state_client and RobotStateClient is not None:
        try:
            robot_client = RobotStateClient()
            robot_client.SetTimeout(args.client_timeout)
            robot_client.Init()
        except Exception as exc:
            robot_sink.write({"timestamp": time.time(), "elapsed": time.time() - start_time, "error": repr(exc)})
            robot_client = None

    if not args.disable_motion_switcher_client and MotionSwitcherClient is not None:
        try:
            motion_client = MotionSwitcherClient()
            motion_client.SetTimeout(args.client_timeout)
            motion_client.Init()
        except Exception as exc:
            motion_sink.write({"timestamp": time.time(), "elapsed": time.time() - start_time, "error": repr(exc)})
            motion_client = None

    while not stop_event.wait(args.client_poll_interval):
        if robot_client is not None:
            try:
                code, services = robot_client.ServiceList()
                robot_sink.write(
                    {
                        "timestamp": time.time(),
                        "host_monotonic_ns": time.monotonic_ns(),
                        "elapsed": time.time() - start_time,
                        "code": code,
                        "services": object_to_plain(services),
                    }
                )
            except Exception as exc:
                robot_sink.write(
                    {
                        "timestamp": time.time(),
                        "host_monotonic_ns": time.monotonic_ns(),
                        "elapsed": time.time() - start_time,
                        "error": repr(exc),
                    }
                )

        if motion_client is not None:
            try:
                code, mode = motion_client.CheckMode()
                motion_sink.write(
                    {
                        "timestamp": time.time(),
                        "host_monotonic_ns": time.monotonic_ns(),
                        "elapsed": time.time() - start_time,
                        "code": code,
                        "mode": object_to_plain(mode),
                    }
                )
            except Exception as exc:
                motion_sink.write(
                    {
                        "timestamp": time.time(),
                        "host_monotonic_ns": time.monotonic_ns(),
                        "elapsed": time.time() - start_time,
                        "error": repr(exc),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only Unitree G1 multi-source recorder. It subscribes/query status only and sends no motion commands."
    )
    parser.add_argument("net_interface", help="Network interface connected to G1, e.g. enp130s0")
    parser.add_argument("--results-dir", default="results", help="Base output directory, relative to data_record/")
    parser.add_argument("--run-id", help="Run timestamp/id, defaults to YYYYMMDD_HHMMSS")
    parser.add_argument("--motor-count", type=int, default=35, help="Number of LowState motor_state entries to record")
    parser.add_argument("--lowstate-topic", default="rt/lowstate", help="LowState topic name")
    parser.add_argument("--odom-topic", action="append", help="OdoState topic. May be repeated.")
    parser.add_argument("--nav-odom-topic", action="append", help="nav_msgs/Odometry topic. May be repeated.")
    parser.add_argument("--odom-mode-topic", default="rt/odommodestate", help="High-rate OdomModeState topic")
    parser.add_argument("--odom-mode-lf-topic", default="rt/lf/odommodestate", help="Low-rate OdomModeState topic")
    parser.add_argument("--sport-topic", action="append", help="SportModeState topic. May be repeated.")
    parser.add_argument("--left-hand-topic", default="rt/dex3/left/state", help="Left dexterous hand state topic")
    parser.add_argument("--right-hand-topic", default="rt/dex3/right/state", help="Right dexterous hand state topic")
    parser.add_argument("--disable-odom", action="store_true", help="Do not subscribe OdoState topics")
    parser.add_argument("--disable-nav-odom", action="store_true", help="Do not subscribe nav_msgs/Odometry topics")
    parser.add_argument("--disable-odom-mode", action="store_true", help="Do not subscribe odommodestate topics")
    parser.add_argument("--disable-sport", action="store_true", help="Do not subscribe SportModeState topics")
    parser.add_argument("--disable-hands", action="store_true", help="Do not subscribe dexterous hand state topics")
    parser.add_argument("--disable-robot-state-client", action="store_true", help="Do not poll RobotStateClient.ServiceList")
    parser.add_argument("--disable-motion-switcher-client", action="store_true", help="Do not poll MotionSwitcherClient.CheckMode")
    parser.add_argument("--client-poll-interval", type=float, default=2.0, help="Seconds between read-only client polls")
    parser.add_argument("--client-timeout", type=float, default=1.0, help="Client RPC timeout in seconds")
    parser.add_argument("--path-point-count", type=int, default=10, help="Number of SportModeState path_point entries to record")
    parser.add_argument("--queue-len", type=int, default=10, help="DDS subscriber callback queue length")
    parser.add_argument("--flush-every", type=int, default=100, help="Flush each output every N records")
    args = parser.parse_args()

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = resolve_results_dir(args.results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    odom_topics = args.odom_topic if args.odom_topic else [
        "rt/odommodestate",
        "rt/lf/odommodestate",
        "rt/odostate",
        "rt/odo_state",
        "rt/odomstate",
        "rt/odom",
        "rt/utlidar/robot_odom",
        "rt/utlidar/odom",
    ]
    nav_odom_topics = args.nav_odom_topic if args.nav_odom_topic else [
        "rt/odommodestate",
        "rt/lf/odommodestate",
        "rt/odostate",
        "rt/odo_state",
        "rt/odomstate",
        "rt/odom",
        "odom",
        "/odom",
        "rt/robot_odom",
        "rt/utlidar/robot_odom",
        "rt/utlidar/odom",
        "rt/slam/odom",
        "rt/unitree_slam/odom",
    ]
    odom_mode_topics = [args.odom_mode_topic]
    odom_mode_lf_topics = [args.odom_mode_lf_topic]
    sport_topics = args.sport_topic if args.sport_topic else [
        "rt/sportmodestate",
        "rt/sport_mode_state",
        "rt/lf/sportmodestate",
        "rt/lf/sport_mode_state",
    ]
    lowstate_topics = [args.lowstate_topic]
    hand_topics = [args.left_hand_topic, args.right_hand_topic]
    lowstate_counter = TopicCounter(lowstate_topics)
    odo_counter = TopicCounter(odom_topics)
    nav_odo_counter = TopicCounter(nav_odom_topics)
    odom_mode_go_counter = TopicCounter(odom_mode_topics)
    odom_mode_hg_counter = TopicCounter(odom_mode_topics)
    odom_mode_counter = TopicCounter(odom_mode_topics)
    odom_mode_lf_counter = TopicCounter(odom_mode_lf_topics)
    sport_counter = TopicCounter(sport_topics)
    hand_counter = TopicCounter(hand_topics)

    lowstate_sink = CsvSink(
        run_dir / "lowstate.csv", build_lowstate_header(args.motor_count), args.flush_every, auto_sequence=True
    )
    odo_sink = CsvSink(run_dir / "odo_state.csv", build_odo_header(), args.flush_every, auto_sequence=True)
    nav_odo_sink = CsvSink(run_dir / "nav_odometry.csv", build_nav_odom_header(), args.flush_every, auto_sequence=True)
    odom_mode_go_sink = CsvSink(
        run_dir / "odom_mode_go_imu.csv", build_imu_topic_header(), args.flush_every, auto_sequence=True
    )
    odom_mode_hg_sink = CsvSink(
        run_dir / "odom_mode_hg_imu.csv", build_imu_topic_header(), args.flush_every, auto_sequence=True
    )
    odom_mode_sink = CsvSink(
        run_dir / "odom_mode_state.csv", build_sport_header(args.path_point_count), args.flush_every, auto_sequence=True
    )
    odom_mode_lf_sink = CsvSink(
        run_dir / "odom_mode_state_lf.csv", build_sport_header(args.path_point_count), args.flush_every, auto_sequence=True
    )
    sport_sink = CsvSink(
        run_dir / "sport_mode.csv", build_sport_header(args.path_point_count), args.flush_every, auto_sequence=True
    )
    left_hand_sink = JsonlSink(run_dir / "left_hand.jsonl", args.flush_every)
    right_hand_sink = JsonlSink(run_dir / "right_hand.jsonl", args.flush_every)
    robot_sink = JsonlSink(run_dir / "robot_services.jsonl", args.flush_every)
    motion_sink = JsonlSink(run_dir / "motion_mode.jsonl", args.flush_every)
    health_sink = CsvSink(
        run_dir / "topic_health.csv",
        [
            "timestamp",
            "host_monotonic_ns",
            "elapsed",
            "lowstate",
            "odo_state",
            "nav_odometry",
            "odom_mode_go_imu",
            "odom_mode_hg_imu",
            "odom_mode_state",
            "odom_mode_state_lf",
            "sport_mode",
            "left_hand",
            "right_hand",
            "robot_services",
            "motion_mode",
            *[f"lowstate_topic_{idx}" for idx in range(len(lowstate_topics))],
            *[f"odo_topic_{idx}" for idx in range(len(odom_topics))],
            *[f"nav_odom_topic_{idx}" for idx in range(len(nav_odom_topics))],
            *[f"odom_mode_go_topic_{idx}" for idx in range(len(odom_mode_topics))],
            *[f"odom_mode_hg_topic_{idx}" for idx in range(len(odom_mode_topics))],
            *[f"odom_mode_state_topic_{idx}" for idx in range(len(odom_mode_topics))],
            *[f"odom_mode_state_lf_topic_{idx}" for idx in range(len(odom_mode_lf_topics))],
            *[f"sport_topic_{idx}" for idx in range(len(sport_topics))],
            *[f"hand_topic_{idx}" for idx in range(len(hand_topics))],
        ],
        1,
    )
    sinks = [
        lowstate_sink,
        odo_sink,
        nav_odo_sink,
        odom_mode_go_sink,
        odom_mode_hg_sink,
        odom_mode_sink,
        odom_mode_lf_sink,
        sport_sink,
        left_hand_sink,
        right_hand_sink,
        robot_sink,
        motion_sink,
        health_sink,
    ]

    manifest_path = run_dir / "manifest.json"
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "net_interface": args.net_interface,
        "run_id": run_id,
        "read_only": True,
        "outputs": {
            "lowstate": str(lowstate_sink.path.name),
            "odo_state": str(odo_sink.path.name),
            "nav_odometry": str(nav_odo_sink.path.name),
            "odom_mode_go_imu": str(odom_mode_go_sink.path.name),
            "odom_mode_hg_imu": str(odom_mode_hg_sink.path.name),
            "odom_mode_state": str(odom_mode_sink.path.name),
            "odom_mode_state_lf": str(odom_mode_lf_sink.path.name),
            "sport_mode": str(sport_sink.path.name),
            "left_hand": str(left_hand_sink.path.name),
            "right_hand": str(right_hand_sink.path.name),
            "robot_services": str(robot_sink.path.name),
            "motion_mode": str(motion_sink.path.name),
            "topic_health": str(health_sink.path.name),
        },
        "topic_maps": {
            "lowstate": dict(enumerate(lowstate_topics)),
            "odo_state": dict(enumerate(odom_topics)),
            "nav_odometry": dict(enumerate(nav_odom_topics)),
            "odom_mode": dict(enumerate(odom_mode_topics)),
            "odom_mode_lf": dict(enumerate(odom_mode_lf_topics)),
            "sport_mode": dict(enumerate(sport_topics)),
            "hands": dict(enumerate(hand_topics)),
        },
        "args": vars(args),
    }
    write_manifest(manifest_path, manifest)

    ChannelFactoryInitialize(0, args.net_interface)
    start_time = time.time()
    subscribers: list[Any] = []
    stop_event = threading.Event()
    poll_thread: threading.Thread | None = None

    try:
        for topic_index, topic in enumerate(lowstate_topics):
            add_subscriber(
                subscribers,
                topic,
                LowState_,
                make_lowstate_callback(lowstate_sink, lowstate_counter, start_time, topic_index, args.motor_count),
                args.queue_len,
                "lowstate",
            )

        if not args.disable_odom and OdoState_ is not None:
            for topic_index, topic in enumerate(odom_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    OdoState_,
                    make_odo_callback(odo_sink, odo_counter, start_time, topic_index),
                    args.queue_len,
                    "odo_state",
                )
        elif not args.disable_odom:
            print("warning: OdoState_ is not available in this unitree_sdk2py installation")

        if not args.disable_nav_odom and NavOdometry_ is not None:
            for topic_index, topic in enumerate(nav_odom_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    NavOdometry_,
                    make_nav_odom_callback(nav_odo_sink, nav_odo_counter, start_time, topic_index),
                    args.queue_len,
                    "nav_odometry",
                )
        elif not args.disable_nav_odom:
            print("warning: nav_msgs/Odometry_ is not available in this unitree_sdk2py installation")

        if not args.disable_odom_mode and GoIMUState_ is not None:
            for topic_index, topic in enumerate(odom_mode_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    GoIMUState_,
                    make_imu_topic_callback(odom_mode_go_sink, odom_mode_go_counter, start_time, topic_index),
                    args.queue_len,
                    "odom_mode_go_imu",
                )
        elif not args.disable_odom_mode:
            print("warning: unitree_go IMUState_ is not available in this unitree_sdk2py installation")

        if not args.disable_odom_mode and HGIMUState_ is not None:
            for topic_index, topic in enumerate(odom_mode_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    HGIMUState_,
                    make_imu_topic_callback(odom_mode_hg_sink, odom_mode_hg_counter, start_time, topic_index),
                    args.queue_len,
                    "odom_mode_hg_imu",
                )
        elif not args.disable_odom_mode:
            print("warning: unitree_hg IMUState_ is not available in this unitree_sdk2py installation")

        if not args.disable_odom_mode and SportModeState_ is not None:
            for topic_index, topic in enumerate(odom_mode_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    SportModeState_,
                    make_sport_callback(odom_mode_sink, odom_mode_counter, start_time, topic_index, args.path_point_count),
                    args.queue_len,
                    "odom_mode_state",
                )
            for topic_index, topic in enumerate(odom_mode_lf_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    SportModeState_,
                    make_sport_callback(
                        odom_mode_lf_sink,
                        odom_mode_lf_counter,
                        start_time,
                        topic_index,
                        args.path_point_count,
                    ),
                    args.queue_len,
                    "odom_mode_state_lf",
                )
        elif not args.disable_odom_mode:
            print("warning: SportModeState_ is not available for odommodestate topics")

        if not args.disable_sport and SportModeState_ is not None:
            for topic_index, topic in enumerate(sport_topics):
                add_subscriber(
                    subscribers,
                    topic,
                    SportModeState_,
                    make_sport_callback(sport_sink, sport_counter, start_time, topic_index, args.path_point_count),
                    args.queue_len,
                    "sport_mode",
                )
        elif not args.disable_sport:
            print("warning: SportModeState_ is not available in this unitree_sdk2py installation")

        if not args.disable_hands and HandState_ is not None:
            for topic_index, (topic, sink, label) in enumerate(
                [
                    (args.left_hand_topic, left_hand_sink, "left_hand"),
                    (args.right_hand_topic, right_hand_sink, "right_hand"),
                ]
            ):
                add_subscriber(
                    subscribers,
                    topic,
                    HandState_,
                    make_hand_callback(sink, hand_counter, start_time, topic, topic_index),
                    args.queue_len,
                    label,
                )
        elif not args.disable_hands:
            print("warning: HandState_ is not available in this unitree_sdk2py installation")

        poll_thread = threading.Thread(
            target=client_poll_loop,
            args=(args, start_time, stop_event, robot_sink, motion_sink),
            daemon=True,
        )
        poll_thread.start()

        print(f"Run directory: {run_dir}")
        print("Read-only recorder. Press Ctrl+C to stop.")

        while True:
            time.sleep(1.0)
            health_sink.write(
                [
                    time.time(),
                    time.monotonic_ns(),
                    time.time() - start_time,
                    lowstate_sink.count,
                    odo_sink.count,
                    nav_odo_sink.count,
                    odom_mode_go_sink.count,
                    odom_mode_hg_sink.count,
                    odom_mode_sink.count,
                    odom_mode_lf_sink.count,
                    sport_sink.count,
                    left_hand_sink.count,
                    right_hand_sink.count,
                    robot_sink.count,
                    motion_sink.count,
                    *lowstate_counter.snapshot(),
                    *odo_counter.snapshot(),
                    *nav_odo_counter.snapshot(),
                    *odom_mode_go_counter.snapshot(),
                    *odom_mode_hg_counter.snapshot(),
                    *odom_mode_counter.snapshot(),
                    *odom_mode_lf_counter.snapshot(),
                    *sport_counter.snapshot(),
                    *hand_counter.snapshot(),
                ]
            )
            print(
                "counts: "
                f"lowstate={lowstate_sink.count}, odo={odo_sink.count}, nav_odom={nav_odo_sink.count}, "
                f"odom_mode_go={odom_mode_go_sink.count}, odom_mode_hg={odom_mode_hg_sink.count}, "
                f"odom_mode={odom_mode_sink.count}, odom_mode_lf={odom_mode_lf_sink.count}, "
                f"sport={sport_sink.count}, "
                f"left_hand={left_hand_sink.count}, right_hand={right_hand_sink.count}, "
                f"robot_services={robot_sink.count}, motion_mode={motion_sink.count}"
            )
            if odom_mode_sink.count == 0:
                print(
                    "topic detail: "
                    f"odo={odo_counter.as_dict()}, nav_odom={nav_odo_counter.as_dict()}, "
                    f"odom_mode_go={odom_mode_go_counter.as_dict()}, "
                    f"odom_mode_hg={odom_mode_hg_counter.as_dict()}, "
                    f"odom_mode={odom_mode_counter.as_dict()}, "
                    f"odom_mode_lf={odom_mode_lf_counter.as_dict()}, "
                    f"sport={sport_counter.as_dict()}"
                )
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop_event.set()
        if poll_thread is not None:
            poll_thread.join(timeout=max(0.5, args.client_timeout + 0.5))
        for sink in sinks:
            sink.flush()
        manifest["completed_at"] = datetime.now().isoformat(timespec="seconds")
        manifest["counts"] = {
            "lowstate": lowstate_sink.count,
            "odo_state": odo_sink.count,
            "nav_odometry": nav_odo_sink.count,
            "odom_mode_go_imu": odom_mode_go_sink.count,
            "odom_mode_hg_imu": odom_mode_hg_sink.count,
            "odom_mode_state": odom_mode_sink.count,
            "odom_mode_state_lf": odom_mode_lf_sink.count,
            "sport_mode": sport_sink.count,
            "left_hand": left_hand_sink.count,
            "right_hand": right_hand_sink.count,
            "robot_services": robot_sink.count,
            "motion_mode": motion_sink.count,
        }
        manifest["topic_counts"] = {
            "lowstate": lowstate_counter.as_dict(),
            "odo_state": odo_counter.as_dict(),
            "nav_odometry": nav_odo_counter.as_dict(),
            "odom_mode_go_imu": odom_mode_go_counter.as_dict(),
            "odom_mode_hg_imu": odom_mode_hg_counter.as_dict(),
            "odom_mode_state": odom_mode_counter.as_dict(),
            "odom_mode_state_lf": odom_mode_lf_counter.as_dict(),
            "sport_mode": sport_counter.as_dict(),
            "hands": hand_counter.as_dict(),
        }
        write_manifest(manifest_path, manifest)
        for sink in sinks:
            sink.close()
        print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()
