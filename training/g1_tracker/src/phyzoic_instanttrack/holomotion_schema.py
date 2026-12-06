"""Pure Python HoloMotion v1.4 interface shared with the Orin history adapter."""
PROFILE = 'holomotion-v1.4.0'
# 顺序与模型的 observation terms 对齐。未来按字段排列，每个字段再按时刻展开。
HISTORY = 10
CURRENT_WIDTHS = (3, 3, 3, 29, 1, 2, 3, 3, 29, 29, 29)
FUTURE_WIDTHS = (29, 1, 3, 3, 3, 2, 6)
CURRENT_DIM = sum(CURRENT_WIDTHS)
OBS_DIM = CURRENT_DIM + HISTORY * sum(FUTURE_WIDTHS)
HISTORY_SCHEMA = 'repeat_first_10x604_v1'
ACTION_LIMIT = 20
JOINT_NAMES = tuple(name + '_joint' for name in (
    'left_hip_pitch', 'right_hip_pitch', 'waist_yaw', 'left_hip_roll',
    'right_hip_roll', 'waist_roll', 'left_hip_yaw', 'right_hip_yaw', 'waist_pitch',
    'left_knee', 'right_knee', 'left_shoulder_pitch', 'right_shoulder_pitch',
    'left_ankle_pitch', 'right_ankle_pitch', 'left_shoulder_roll',
    'right_shoulder_roll', 'left_ankle_roll', 'right_ankle_roll',
    'left_shoulder_yaw', 'right_shoulder_yaw', 'left_elbow', 'right_elbow',
    'left_wrist_roll', 'right_wrist_roll', 'left_wrist_pitch', 'right_wrist_pitch',
    'left_wrist_yaw', 'right_wrist_yaw',
))
METADATA = {
    'joint_names': ','.join(JOINT_NAMES),
    'default_joint_pos': '-0.320,-0.320,-0.002,-0.006,0.008,-0.008,0.005,0.009,0.107,0.660,0.676,0.191,0.204,-0.365,-0.357,0.198,-0.202,-0.005,0.010,-0.006,-0.008,0.600,0.594,0.004,-0.002,-0.010,-0.001,0.000,-0.004',
    'action_scale': '0.548,0.548,0.548,0.351,0.351,0.439,0.548,0.548,0.439,0.351,0.351,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.439,0.075,0.075,0.075,0.075',
    'joint_stiffness': '40.179,40.179,40.179,99.098,99.098,28.501,40.179,40.179,28.501,99.098,99.098,14.251,14.251,28.501,28.501,14.251,14.251,28.501,28.501,14.251,14.251,14.251,14.251,14.251,14.251,16.778,16.778,16.778,16.778',
    'joint_damping': '2.558,2.558,2.558,6.309,6.309,1.814,2.558,2.558,1.814,6.309,6.309,0.907,0.907,1.814,1.814,0.907,0.907,1.814,1.814,0.907,0.907,0.907,0.907,0.907,0.907,1.068,1.068,1.068,1.068',
}


def joint_values(key):
    return dict(zip(JOINT_NAMES, map(float, METADATA[key].split(',')), strict=True))
