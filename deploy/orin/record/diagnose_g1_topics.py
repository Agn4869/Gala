import argparse
import json
import time
from collections import defaultdict
from typing import Any

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber

try:
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
except ImportError:
    LowState_ = None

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
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_, LidarState_
except ImportError:
    SportModeState_ = None
    LidarState_ = None

try:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import IMUState_ as GoIMUState_
except ImportError:
    GoIMUState_ = None

try:
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_, OccupancyGrid_
except ImportError:
    Odometry_ = None
    OccupancyGrid_ = None

try:
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
except ImportError:
    PointCloud2_ = None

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


def plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return {str(k): plain(v) for k, v in vars(value).items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    try:
        return [plain(v) for v in value]
    except TypeError:
        return str(value)


def sample_summary(msg: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in [
        "tick",
        "mode_machine",
        "mode",
        "error_code",
        "child_frame_id",
        "height",
        "width",
        "cloud_size",
        "cloud_frequency",
        "error_state",
    ]:
        if hasattr(msg, key):
            out[key] = plain(getattr(msg, key))

    if hasattr(msg, "position"):
        out["position"] = plain(getattr(msg, "position"))
    if hasattr(msg, "orientation"):
        out["orientation"] = plain(getattr(msg, "orientation"))
    if hasattr(msg, "linear_velocity"):
        out["linear_velocity"] = plain(getattr(msg, "linear_velocity"))
    if hasattr(msg, "angular_velocity"):
        out["angular_velocity"] = plain(getattr(msg, "angular_velocity"))
    if hasattr(msg, "pose"):
        pose = getattr(msg, "pose")
        if hasattr(pose, "pose"):
            pose = pose.pose
        out["pose"] = plain(pose)
    if hasattr(msg, "twist"):
        twist = getattr(msg, "twist")
        if hasattr(twist, "twist"):
            twist = twist.twist
        out["twist"] = plain(twist)
    if hasattr(msg, "header"):
        out["header"] = plain(getattr(msg, "header"))
    if hasattr(msg, "quaternion"):
        out["quaternion"] = plain(getattr(msg, "quaternion"))
    if hasattr(msg, "gyroscope"):
        out["gyroscope"] = plain(getattr(msg, "gyroscope"))
    if hasattr(msg, "accelerometer"):
        out["accelerometer"] = plain(getattr(msg, "accelerometer"))
    if hasattr(msg, "rpy"):
        out["rpy"] = plain(getattr(msg, "rpy"))
    return out


def query_services(timeout: float) -> None:
    if RobotStateClient is not None:
        print("\n# RobotStateClient.ServiceList()")
        try:
            client = RobotStateClient()
            client.SetTimeout(timeout)
            client.Init()
            code, services = client.ServiceList()
            print("code:", code)
            print(json.dumps(plain(services), ensure_ascii=False, indent=2))
        except Exception as exc:
            print("error:", repr(exc))

    if MotionSwitcherClient is not None:
        print("\n# MotionSwitcherClient.CheckMode()")
        try:
            client = MotionSwitcherClient()
            client.SetTimeout(timeout)
            client.Init()
            code, mode = client.CheckMode()
            print("code:", code)
            print(json.dumps(plain(mode), ensure_ascii=False, indent=2))
        except Exception as exc:
            print("error:", repr(exc))


def add_probe(
    subscribers: list[Any],
    counts: dict[str, int],
    examples: dict[str, Any],
    topic: str,
    msg_type: Any,
    label: str,
    queue_len: int,
) -> None:
    if msg_type is None:
        print(f"skip {label:<22} {topic}: message type unavailable")
        return

    key = f"{label} | {topic}"

    def callback(msg: Any) -> None:
        counts[key] += 1
        if key not in examples:
            examples[key] = sample_summary(msg)

    try:
        sub = ChannelSubscriber(topic, msg_type)
        sub.Init(callback, queue_len)
        subscribers.append(sub)
        print(f"probe {label:<22} {topic}")
    except Exception as exc:
        print(f"fail  {label:<22} {topic}: {exc!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Unitree G1 DDS/service diagnostic probe.")
    parser.add_argument("net_interface", help="Network interface connected to G1, e.g. enp130s0")
    parser.add_argument("--seconds", type=float, default=10.0, help="Probe duration")
    parser.add_argument("--client-timeout", type=float, default=1.0, help="Read-only RPC timeout")
    parser.add_argument("--queue-len", type=int, default=10)
    args = parser.parse_args()

    ChannelFactoryInitialize(0, args.net_interface)
    query_services(args.client_timeout)

    candidates: list[tuple[str, Any, str]] = []
    for topic in ["rt/lowstate"]:
        candidates.append(("LowState_", LowState_, topic))

    for topic in [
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
    ]:
        candidates.append(("HGOdoState_", OdoState_, topic))
        candidates.append(("NavOdometry_", Odometry_, topic))
        candidates.append(("GoIMUState_", GoIMUState_, topic))
        candidates.append(("HGIMUState_", HGIMUState_, topic))

    for topic in [
        "rt/odommodestate",
        "rt/lf/odommodestate",
        "rt/sportmodestate",
        "rt/sport_mode_state",
        "rt/lf/sportmodestate",
        "rt/lf/sport_mode_state",
    ]:
        candidates.append(("SportModeState_", SportModeState_, topic))

    for topic in [
        "rt/utlidar/lidar_state",
        "rt/utlidar/state",
        "rt/lidar_state",
        "rt/lidar/state",
    ]:
        candidates.append(("LidarState_", LidarState_, topic))

    for topic in [
        "rt/utlidar/cloud",
        "rt/utlidar/cloud_deskewed",
        "rt/utlidar/point_cloud",
        "rt/lidar/cloud",
        "rt/pointcloud",
        "rt/point_cloud",
    ]:
        candidates.append(("PointCloud2_", PointCloud2_, topic))

    for topic in [
        "rt/utlidar/grid_map",
        "rt/slam/map",
        "rt/unitree_slam/map",
        "rt/map",
    ]:
        candidates.append(("OccupancyGrid_", OccupancyGrid_, topic))

    for topic in ["rt/dex3/left/state", "rt/dex3/right/state"]:
        candidates.append(("HandState_", HandState_, topic))

    print("\n# DDS probe subscriptions")
    subscribers: list[Any] = []
    counts: dict[str, int] = defaultdict(int)
    examples: dict[str, Any] = {}
    for label, msg_type, topic in candidates:
        add_probe(subscribers, counts, examples, topic, msg_type, label, args.queue_len)

    print(f"\n# Collecting for {args.seconds:.1f}s ...")
    start = time.time()
    while time.time() - start < args.seconds:
        time.sleep(1.0)
        active = {key: value for key, value in counts.items() if value}
        print("active_counts:", json.dumps(active, ensure_ascii=False, sort_keys=True))

    print("\n# Final counts")
    for label, msg_type, topic in candidates:
        key = f"{label} | {topic}"
        print(f"{counts[key]:8d}  {key}")

    print("\n# First sample summaries for active topics")
    for key, example in examples.items():
        print(f"\n## {key}")
        print(json.dumps(example, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
