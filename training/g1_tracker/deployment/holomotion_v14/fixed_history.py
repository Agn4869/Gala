"""HoloMotion v1.4 fixed-window motion input. Depends only on NumPy."""
import numpy as np

# 官方容器中两文件位于同一 package。开发环境直接使用源码中的同一份契约。
if __package__ == "humanoid_policy":
    from .holomotion_schema import HISTORY, HISTORY_SCHEMA, JOINT_NAMES, OBS_DIM
else:
    from phyzoic_instanttrack.holomotion_schema import HISTORY, HISTORY_SCHEMA, JOINT_NAMES, OBS_DIM


class FixedHistory:
    metadata_value = HISTORY_SCHEMA

    def __init__(self):
        self.window = np.empty((1, HISTORY, OBS_DIM), dtype=np.float32)
        self.reset()

    @classmethod
    def from_session(cls, session):
        inputs, outputs = session.get_inputs(), session.get_outputs()
        schema = session.get_modelmeta().custom_metadata_map.get("history_window")
        if schema is None and not any(len(i.shape) == 3 and i.name == "obs" for i in inputs):
            return None
        def signature(nodes):
            return [(node.name, list(node.shape), node.type) for node in nodes]
        if (schema != cls.metadata_value
                or signature(inputs) != [("obs", [1, HISTORY, OBS_DIM], "tensor(float)")]
                or signature(outputs) != [("actions", [1, len(JOINT_NAMES)], "tensor(float)")]):
            raise ValueError("Unsupported motion history metadata or ONNX signature")
        return cls()

    def reset(self):
        self.fresh = True

    def append(self, frame):
        if getattr(frame, "is_cuda", False):
            # The v1.4 Warp builder reuses its output. Complete the copy before
            # the next policy tick; offline NPZ observations are already on CPU.
            frame.synchronize()
            frame = frame.array.numpy()
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (1, OBS_DIM):
            raise ValueError(f"Expected motion observation [1,604], got {frame.shape}")
        if self.fresh:
            self.window[:] = frame
            self.fresh = False
        else:
            self.window[:, :-1] = self.window[:, 1:]
            self.window[:, -1] = frame
        return self.window
