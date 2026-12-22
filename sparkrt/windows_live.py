"""Windows device discovery, live camera input, and Alicia-M control."""

from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Condition, Thread
import time
from uuid import UUID

from sparkrt.alicia_live import AliciaInputs, _read_observations


def _require_windows() -> None:
    if sys.platform != "win32":
        raise RuntimeError("live hardware input is currently implemented for Windows")


def _realsense():
    try:
        import pyrealsense2
    except ImportError as error:
        raise RuntimeError('install Windows hardware support with pip install -e ".[windows]"') from error
    return pyrealsense2


def _cameras(rs, context, *, include_usb_location: bool = False) -> list[dict[str, str | None]]:
    locations = UsbLocations() if include_usb_location else None

    cameras = []
    for device in context.query_devices():
        camera = {
            "model": device.get_info(rs.camera_info.name),
            "serial": device.get_info(rs.camera_info.serial_number),
        }
        if locations is not None:
            physical_port = rs.camera_info.physical_port
            camera["usb_location"] = (
                locations.for_interface(device.get_info(physical_port)) if device.supports(physical_port) else None
            )
        cameras.append(camera)
    return cameras


def _usb_locations(cameras: list[dict]) -> set[str]:
    return {camera["usb_location"].casefold() for camera in cameras if camera.get("usb_location")}


def _ordinary_cameras(realsense: list[dict]) -> list[dict]:
    realsense_ports = _usb_locations(realsense)
    return [
        camera for camera in list_usb_cameras()
        if not camera["usb_location"] or camera["usb_location"].casefold() not in realsense_ports
    ]


def list_devices() -> dict:
    """Enumerate external cameras and COM ports without starting streams or opening ports."""
    _require_windows()
    rs = _realsense()
    from serial.tools import list_ports

    realsense = _cameras(rs, rs.context(), include_usb_location=True)
    devices = {
        "realsense": realsense,
        "usb_cameras": [],
        "serial_ports": [{"port": port.device, "description": port.description} for port in list_ports.comports()],
    }
    try:
        devices["usb_cameras"] = _ordinary_cameras(realsense)
    except (ImportError, OSError, RuntimeError) as error:
        devices["usb_cameras_error"] = str(error)
    return devices


def _camera_selector(role: str, value) -> tuple[str, str]:
    if isinstance(value, str) and value.strip():
        return "serial", value.strip()
    if isinstance(value, dict) and len(value) == 1:
        field, identity = next(iter(value.items()))
        if field in {"serial", "usb_location", "device_id"} and isinstance(identity, str) and identity.strip():
            text = identity.strip()
            return field, text.casefold() if field != "serial" else text
    raise ValueError(f"camera {role} must select one of serial, usb_location, or device_id")


def _resolve_cameras(selectors: dict[str, tuple[str, str]], cameras: list[dict]) -> dict[str, dict]:
    bindings = {}
    assigned = set()
    for role, (field, identity) in selectors.items():
        matches = []
        for camera in cameras:
            actual = camera.get(field)
            if actual is not None and (actual.casefold() if field != "serial" else actual) == identity:
                matches.append(camera)
        if len(matches) != 1:
            raise RuntimeError(
                f"camera {role}: {field} {identity!r} matched {len(matches)} cameras; run python -m sparkrt devices"
            )
        camera = matches[0]
        usb_location = camera.get("usb_location")
        if usb_location:
            physical_id = ("usb_location", usb_location.casefold())
        elif "serial" in camera:
            physical_id = ("serial", camera["serial"])
        else:
            physical_id = ("device_id", camera["device_id"].casefold())
        if physical_id in assigned:
            raise ValueError(f"camera {role} resolves to the same device as another input")
        assigned.add(physical_id)
        bindings[role] = camera
    return bindings


class WindowsInputs(AliciaInputs):
    def __init__(self, path: Path, checkpoint: dict) -> None:
        _require_windows()
        super().__init__(checkpoint)

        settings = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError("hardware config must contain a JSON object")
        self.camera_shapes = checkpoint["cameras"]
        bindings = settings.get("cameras", {})
        if not isinstance(bindings, dict):
            raise ValueError("hardware cameras must be a JSON object keyed by checkpoint camera name")
        if not self.camera_shapes:
            raise ValueError("checkpoint does not declare camera inputs")
        missing = [role for role in self.camera_shapes if bindings.get(role) in (None, "")]
        if missing:
            raise ValueError(f"missing camera bindings required by the checkpoint: {', '.join(missing)}")
        self.selectors = {role: _camera_selector(role, bindings[role]) for role in self.camera_shapes}
        if len(set(self.selectors.values())) != len(self.selectors):
            raise ValueError("assign a different camera to each input")

        port = settings.get("robot_port", "")
        if not isinstance(port, str) or not re.fullmatch(r"COM[1-9][0-9]*", port, re.IGNORECASE):
            raise ValueError("robot_port must be a Windows COM port name")
        self.port = port.upper()
        self.fps = settings.get("camera_fps", 15)
        if type(self.fps) is not int or self.fps < 1:
            raise ValueError("camera_fps must be a positive integer")

    @contextmanager
    def _connected(self, instruction: str | None):
        try:
            from alicia_m_sdk import create_robot
        except ImportError as error:
            raise RuntimeError('install Windows hardware support with pip install -e ".[windows]"') from error

        fields = {field for field, _ in self.selectors.values()}
        rs = context = None
        cameras = []
        if fields & {"serial", "usb_location"}:
            rs = _realsense()
            context = rs.context()
            cameras = _cameras(rs, context, include_usb_location=fields != {"serial"})
        requested_ports = {identity for field, identity in self.selectors.values() if field == "usb_location"}
        if "device_id" in fields or requested_ports - _usb_locations(cameras):
            cameras.extend(_ordinary_cameras(cameras))
        bindings = _resolve_cameras(self.selectors, cameras)

        with ExitStack() as resources:
            readers = {}
            for role, camera in bindings.items():
                channels, height, width = self.camera_shapes[role]
                if channels != 3:
                    raise ValueError(f"camera {role} needs a three-channel color input")
                if "device_id" in camera:
                    readers[role] = resources.enter_context(open_camera(camera["device_id"], width, height))
                    continue
                pipe = rs.pipeline(context)
                config = rs.config()
                config.enable_device(camera["serial"])
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, self.fps)
                pipe.start(config)
                resources.callback(pipe.stop)
                readers[role] = _realsense_reader(pipe)

            # Follow the firmware's current mode. The pinned SDK only queries it when control_mode is None.
            robot = create_robot(port=self.port, control_aim="follower", control_mode=None, auto_connect=False)
            resources.callback(robot.disconnect)
            if not robot.connect():
                raise RuntimeError(f"could not connect to Alicia-M on {self.port}")
            yield _read_observations(readers, robot, instruction), robot


def _realsense_reader(pipeline):
    import numpy as np

    timeout_ms = 5000

    def read():
        nonlocal timeout_ms
        frame = pipeline.wait_for_frames(timeout_ms).get_color_frame()
        if not frame:
            raise RuntimeError("no RealSense color frame received")
        image = np.asanyarray(frame.get_data()).copy()
        # Keep the short timeout once the stream has delivered its first image.
        timeout_ms = 500
        return image

    return read


# Get physical USB ports from Windows device properties.

class _DevicePropertyKey(ctypes.Structure):
    _fields_ = [("fmtid", ctypes.c_ubyte * 16), ("pid", ctypes.c_uint32)]


_INSTANCE_ID = _DevicePropertyKey.from_buffer_copy(
    UUID("78c34fc8-104a-4aca-9ea4-524d52996e57").bytes_le + (256).to_bytes(4, "little")
)
_LOCATION_PATHS = _DevicePropertyKey.from_buffer_copy(
    UUID("a45c254e-df1c-4efd-8020-67d146a850e0").bytes_le + (37).to_bytes(4, "little")
)
_DEFAULT_REMOVAL_POLICY = _DevicePropertyKey.from_buffer_copy(
    UUID("a45c254e-df1c-4efd-8020-67d146a850e0").bytes_le + (34).to_bytes(4, "little")
)
_CR_BUFFER_SMALL = 0x1A
_USB_PORT_PATH = re.compile(r"(?:^|#)USBROOT\(\d+\)(?:#USB\(\d+\))+$", re.IGNORECASE)


def _property_bytes(read_property, target, key: _DevicePropertyKey) -> bytes:
    property_type = wintypes.ULONG()
    buffer_size = wintypes.ULONG()
    args = (target, ctypes.byref(key), ctypes.byref(property_type))
    if read_property(*args, None, ctypes.byref(buffer_size), 0) != _CR_BUFFER_SMALL or not buffer_size.value:
        return b""
    buffer = ctypes.create_string_buffer(buffer_size.value)
    if read_property(*args, buffer, ctypes.byref(buffer_size), 0) != 0:
        return b""
    return buffer.raw[:buffer_size.value]


def _property_strings(read_property, target, key: _DevicePropertyKey) -> list[str]:
    raw = _property_bytes(read_property, target, key)
    return raw.decode("utf-16-le").rstrip("\0").split("\0") if raw else []


def _port_path(paths: list[str], *, composite_interface: bool = False) -> str | None:
    for path in paths:
        if composite_interface:
            # Only trim the explicit interface suffix. Other aliases can contain extra USB segments.
            port, sep, _ = path.upper().partition("#USBMI(")
            if not sep:
                continue
        else:
            port = path
        if _USB_PORT_PATH.search(port):
            return port
    return None


class UsbLocations:
    def __init__(self) -> None:
        api = ctypes.WinDLL("cfgmgr32.dll")
        property_args = [
            ctypes.POINTER(_DevicePropertyKey), wintypes.PULONG, wintypes.LPVOID,
            wintypes.PULONG, wintypes.ULONG,
        ]
        self._interface_property = api.CM_Get_Device_Interface_PropertyW
        self._interface_property.argtypes = [wintypes.LPCWSTR, *property_args]
        self._node_property = api.CM_Get_DevNode_PropertyW
        self._node_property.argtypes = [wintypes.ULONG, *property_args]
        self._locate_node = api.CM_Locate_DevNodeW
        self._locate_node.argtypes = [wintypes.PULONG, wintypes.LPCWSTR, wintypes.ULONG]
        self._get_parent = api.CM_Get_Parent
        self._get_parent.argtypes = [wintypes.PULONG, wintypes.ULONG, wintypes.ULONG]

    def for_interface(self, interface_path: str) -> str | None:
        return self._location(self._usb_nodes(interface_path))

    def external_camera(self, interface_path: str) -> tuple[bool, str | None]:
        """Report an external USB interface and its location, when available."""
        nodes = self._usb_nodes(interface_path)
        if not nodes:
            return False, None
        physical_node, _ = nodes[0]
        policy = _property_bytes(self._node_property, physical_node, _DEFAULT_REMOVAL_POLICY)
        if int.from_bytes(policy, "little") not in (2, 3):
            return False, None
        return True, self._location(nodes)

    def _location(self, nodes: list[tuple[wintypes.ULONG, bool]]) -> str | None:
        for node, composite_interface in nodes:
            port = _port_path(
                _property_strings(self._node_property, node, _LOCATION_PATHS),
                composite_interface=composite_interface,
            )
            if port is not None:
                return port
        return None

    def _usb_nodes(self, interface_path: str) -> list[tuple[wintypes.ULONG, bool]]:
        instance_ids = _property_strings(self._interface_property, interface_path, _INSTANCE_ID)
        if not instance_ids or not instance_ids[0].upper().startswith("USB\\"):
            return []
        instance = instance_ids[0]
        node = wintypes.ULONG()
        if self._locate_node(ctypes.byref(node), instance, 0) != 0:
            return []

        composite_interface = "&MI_" in instance.split("\\", 2)[1].upper()
        if composite_interface:
            parent = wintypes.ULONG()
            if self._get_parent(ctypes.byref(parent), node, 0) == 0:
                return [(parent, False), (node, True)]
        return [(node, composite_interface)]


# Enumerate and read ordinary external USB webcams through DirectShow.

_DEVICE = re.compile(r'^\[[^]]+\]\s+"(.*)"(?: \((.*)\))?$')
_ALTERNATIVE = re.compile(r'^\[[^]]+\]\s+Alternative name "(.*)"$')
_PNP_PREFIX = "@device_pnp_"


def _ffmpeg() -> str:
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def _video_devices(output: str) -> list[tuple[str, str]]:
    devices = []
    video_section = False
    pending_name = None
    for line in output.splitlines():
        if "DirectShow video devices" in line or "DirectShow audio devices" in line:
            video_section = "DirectShow video devices" in line
            pending_name = None
        elif match := _DEVICE.fullmatch(line):
            name, media = match.groups()
            video = video_section if media is None else "video" in media.replace(",", " ").split()
            pending_name = name if video else None
        elif match := _ALTERNATIVE.fullmatch(line):
            device_id = match[1]
            if pending_name is not None and device_id.startswith(_PNP_PREFIX):
                devices.append((pending_name, device_id))
            pending_name = None
    return devices


def list_usb_cameras() -> list[dict]:
    try:
        result = subprocess.run(
            [_ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=10,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("timed out listing Windows USB cameras") from error
    # FFmpeg returns an error for the dummy input even when enumeration succeeds.
    if "Unknown input format" in result.stderr:
        raise RuntimeError("the installed FFmpeg build does not support DirectShow")
    locations = UsbLocations()
    cameras = []
    for model, device_id in _video_devices(result.stderr):
        external, location = locations.external_camera(device_id.removeprefix(_PNP_PREFIX))
        if external:
            cameras.append({"model": model, "device_id": device_id, "usb_location": location})
    return cameras


class _LatestFrames:
    def __init__(self, stream, width: int, height: int) -> None:
        self._stream = stream
        self._width = width
        self._height = height
        self._condition = Condition()
        self._latest = b""
        self._received_at = 0.0
        self._sequence = 0
        self._consumed = 0
        self._ended = False

    def pump(self) -> None:
        frame_size = self._width * self._height * 3
        try:
            while len(frame := self._stream.read(frame_size)) == frame_size:
                with self._condition:
                    self._latest = frame
                    self._received_at = time.monotonic()
                    self._sequence += 1
                    self._condition.notify()
        finally:
            with self._condition:
                self._ended = True
                self._condition.notify()

    def _has_new_frame(self) -> bool:
        return self._ended or (
            self._sequence != self._consumed and time.monotonic() - self._received_at <= 0.5
        )

    def read(self):
        import numpy as np

        with self._condition:
            if not self._condition.wait_for(self._has_new_frame, timeout=3):
                raise RuntimeError("timed out waiting for a fresh DirectShow frame")
            if self._ended:
                raise RuntimeError("the DirectShow camera stopped supplying frames")
            frame = self._latest
            self._consumed = self._sequence
        return np.frombuffer(frame, dtype=np.uint8).reshape(self._height, self._width, 3).copy()


@contextmanager
def open_camera(device_id: str, width: int, height: int):
    # Preserve the field of view when the camera's aspect ratio differs from the model input.
    fit = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    command = [
        _ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "dshow", "-i", f"video={device_id}",
        "-an", "-vf", fit, "-pix_fmt", "bgr24", "-c:v", "rawvideo", "-threads:v", "1", "-f", "rawvideo", "pipe:1",
    ]
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as process:
        frames = _LatestFrames(process.stdout, width, height)
        reader = Thread(target=frames.pump, daemon=True)
        reader.start()
        try:
            yield frames.read
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            reader.join(timeout=2)
