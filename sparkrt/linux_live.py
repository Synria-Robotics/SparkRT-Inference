"""Linux camera capture, device discovery and Alicia-M control."""

from contextlib import ExitStack, contextmanager
from functools import partial
import json
from pathlib import Path, PurePosixPath
import re
import sys

from sparkrt.alicia_live import AliciaInputs, _read_observations


def _require_linux() -> None:
    if sys.platform != "linux":
        raise RuntimeError("this hardware input adapter requires Linux")


def _device_path(value: str, field: str) -> str:
    path = PurePosixPath(value) if isinstance(value, str) else PurePosixPath()
    if not path.is_absolute() or not path.is_relative_to("/dev") or ".." in path.parts or path == PurePosixPath("/dev"):
        raise ValueError(f"{field} must be an absolute device path under /dev")
    return str(path)


def _video_node(path: str) -> Path:
    node = Path(path).resolve()
    if node.parent != Path("/dev") or not re.fullmatch(r"video[0-9]+", node.name) or not node.is_char_device():
        raise ValueError(f"{path} does not resolve to an available V4L2 camera node")
    return node


def _v4l_cameras(dev: Path, video_class: Path) -> list[dict]:
    nodes = {}
    for paths in (dev / "v4l/by-path", dev / "v4l/by-id", dev):
        for path in sorted(paths.glob("video*" if paths == dev else "*")):
            node = path.resolve()
            if node.parent == dev and re.fullmatch(r"video[0-9]+", node.name) and node.is_char_device():
                nodes.setdefault(node, path)

    cameras = []
    for node, path in nodes.items():
        try:
            name = (video_class / node.name / "name").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            name = node.name
        cameras.append({"model": name, "device_path": str(path), "device_node": str(node)})
    return cameras


def list_devices() -> dict:
    """Enumerate Linux video and serial devices without opening streams or ports."""
    _require_linux()
    from serial.tools import list_ports

    devices = {
        "v4l2_cameras": _v4l_cameras(Path("/dev"), Path("/sys/class/video4linux")),
        "realsense": [],
        "serial_ports": [{"port": port.device, "description": port.description} for port in list_ports.comports()],
    }
    try:
        import pyrealsense2 as rs

        devices["realsense"] = [
            {"model": device.get_info(rs.camera_info.name), "serial": device.get_info(rs.camera_info.serial_number)}
            for device in rs.context().query_devices()
        ]
    except (ImportError, RuntimeError) as error:
        devices["realsense_error"] = str(error)
    return devices


def _camera_binding(role: str, value) -> tuple[str, str]:
    if isinstance(value, str) and value.strip():
        return "serial", value.strip()
    if isinstance(value, dict) and len(value) == 1:
        field, identity = next(iter(value.items()))
        if field == "device_path":
            return field, _device_path(identity, f"{role} device_path")
        if field == "serial" and isinstance(identity, str) and identity.strip():
            return field, identity.strip()
    raise ValueError(f"Linux camera {role} must specify a device_path or a RealSense serial")


class LinuxInputs(AliciaInputs):
    def __init__(self, path: Path, checkpoint: dict) -> None:
        _require_linux()
        super().__init__(checkpoint)

        settings = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError("hardware config must contain a JSON object")
        self.camera_shapes = checkpoint["cameras"]
        if not self.camera_shapes:
            raise ValueError("checkpoint does not declare camera inputs")
        cameras = settings.get("cameras", {})
        if not isinstance(cameras, dict):
            raise ValueError("hardware cameras must be a JSON object keyed by checkpoint camera name")
        missing = [role for role in self.camera_shapes if cameras.get(role) in (None, "")]
        if missing:
            raise ValueError(f"missing camera bindings required by the checkpoint: {', '.join(missing)}")
        self.bindings = {role: _camera_binding(role, cameras[role]) for role in self.camera_shapes}
        self.port = _device_path(settings.get("robot_port", ""), "robot_port")
        self.fps = settings.get("camera_fps", 15)
        if type(self.fps) is not int or self.fps < 1:
            raise ValueError("camera_fps must be a positive integer")

    @contextmanager
    def _connected(self, instruction: str | None):
        try:
            from alicia_m_sdk import create_robot
        except ImportError as error:
            raise RuntimeError('install Linux hardware support with pip install -e ".[linux]"') from error
        if not Path(self.port).is_char_device():
            raise ValueError(f"robot_port is not an available serial device: {self.port}")

        identities = []
        for field, value in self.bindings.values():
            identity = str(_video_node(value)) if field == "device_path" else value
            identities.append((field, identity))
        if len(set(identities)) != len(identities):
            raise ValueError("assign a different camera to each input")

        rs = context = None
        realsense_serials = {value for field, value in self.bindings.values() if field == "serial"}
        if realsense_serials:
            try:
                import pyrealsense2 as rs
            except ImportError as error:
                raise RuntimeError("install pyrealsense2 in this environment to use RealSense cameras") from error
            context = rs.context()
            connected = {camera.get_info(rs.camera_info.serial_number) for camera in context.query_devices()}
            if missing := realsense_serials - connected:
                raise RuntimeError(f"configured RealSense cameras not found: {', '.join(sorted(missing))}")

        with ExitStack() as resources:
            readers = {}
            for role, (field, value) in self.bindings.items():
                channels, height, width = self.camera_shapes[role]
                if channels != 3:
                    raise ValueError(f"camera {role} needs a three-channel color input")
                if field == "device_path":
                    readers[role] = resources.enter_context(_open_v4l(value, width, height, self.fps))
                else:
                    pipe = rs.pipeline(context)
                    config = rs.config()
                    config.enable_device(value)
                    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, self.fps)
                    pipe.start(config)
                    resources.callback(pipe.stop)
                    readers[role] = partial(_read_realsense, pipe)

            # Leave the firmware in its current control mode while reading feedback.
            robot = create_robot(port=self.port, control_aim="follower", control_mode=None, auto_connect=False)
            resources.callback(robot.disconnect)
            if not robot.connect():
                raise RuntimeError(f"could not connect to Alicia-M on {self.port}")
            yield _read_observations(readers, robot, instruction), robot


@contextmanager
def _open_v4l(path: str, width: int, height: int, fps: int):
    import cv2

    capture = cv2.VideoCapture()
    try:
        if not capture.open(path, cv2.CAP_V4L2):
            raise RuntimeError(f"could not open V4L2 camera {path}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        buffer_count = max(1, int(capture.get(cv2.CAP_PROP_BUFFERSIZE)))
        yield partial(_read_v4l, capture, width, height, buffer_count)
    finally:
        capture.release()


def _read_v4l(capture, width: int, height: int, buffer_count: int):
    import cv2

    # Discard frames queued by the driver while the previous inference was running.
    for _ in range(buffer_count):
        if not capture.grab():
            raise RuntimeError("V4L2 device stopped supplying frames")
    ok, image = capture.read()
    if not ok or image is None or image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError("V4L2 device did not supply a color frame")
    source_height, source_width = image.shape[:2]
    if (source_width, source_height) == (width, height):
        return image
    scale = min(width / source_width, height / source_height)
    fit_width = max(1, round(source_width * scale))
    fit_height = max(1, round(source_height * scale))
    image = cv2.resize(image, (fit_width, fit_height))
    top, left = (height - fit_height) // 2, (width - fit_width) // 2
    return cv2.copyMakeBorder(image, top, height - fit_height - top, left, width - fit_width - left, cv2.BORDER_CONSTANT)


def _read_realsense(pipeline):
    import numpy as np

    frame = pipeline.wait_for_frames(500).get_color_frame()
    if not frame:
        raise RuntimeError("no RealSense color frame received")
    return np.asanyarray(frame.get_data()).copy()
