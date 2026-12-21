from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sparkrt import __main__ as cli, linux_live


@pytest.fixture
def linux_config(tmp_path, monkeypatch):
    monkeypatch.setattr(linux_live, "_require_linux", lambda: None)
    config = tmp_path / "hardware.json"
    config.write_text(json.dumps({
        "cameras": {
            "cam_head": {"device_path": "/dev/v4l/by-path/example-video-index0"},
            "cam_left": {"serial": "EXAMPLE_LEFT"},
            "cam_aux": None,
        },
        "robot_port": "/dev/serial/by-id/example-arm",
    }), encoding="utf-8")
    checkpoint = {
        "cameras": {"cam_head": [3, 480, 640], "cam_left": [3, 480, 640]},
        "state_shape": [7],
        "robot_io": {
            "robot": "alicia_m", "arm_mode": "single_arm", "state_type": "joint_position",
            "state_joint_unit": "rad", "gripper_range": [0, 1000],
        },
    }
    return config, checkpoint


def test_cli_routes_live_backend_by_platform(monkeypatch):
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux"))
    assert cli._live_backend() == (linux_live.LinuxInputs, linux_live.list_devices)

    from sparkrt import windows_live

    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32"))
    assert cli._live_backend() == (windows_live.WindowsInputs, windows_live.list_devices)


def test_linux_discovery_prefers_stable_camera_path(tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    by_path = dev / "v4l/by-path"
    by_id = dev / "v4l/by-id"
    by_path.mkdir(parents=True)
    by_id.mkdir(parents=True)
    node = dev / "video0"
    port, serial = by_path / "example-video-index0", by_id / "usb-EXAMPLE-video-index0"
    for file in (node, port, serial):
        file.touch()
    video_class = tmp_path / "video4linux"
    (video_class / "video0").mkdir(parents=True)
    (video_class / "video0/name").write_text("Example Camera\n", encoding="utf-8")

    monkeypatch.setattr(Path, "resolve", lambda path: node if path in (port, serial) else path)
    monkeypatch.setattr(Path, "is_char_device", lambda path: path == node)
    assert linux_live._v4l_cameras(dev, video_class) == [
        {"model": "Example Camera", "device_path": str(port), "device_node": str(node)}
    ]


def test_v4l_discards_buffered_frames_and_preserves_field_of_view():
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    capture = Mock()
    capture.read.return_value = True, frame

    sized = linux_live._read_v4l(capture, 640, 480, 2)

    assert capture.grab.call_count == 2
    assert sized.shape == (480, 640, 3)
    assert not sized[0].any()
    np.testing.assert_array_equal(sized[60:420], frame)


def test_linux_live_reads_mixed_cameras_and_arm_feedback(linux_config, monkeypatch):
    config, checkpoint = linux_config
    inputs = linux_live.LinuxInputs(config, checkpoint)
    assert list(inputs.bindings) == ["cam_head", "cam_left"]
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(linux_live, "_video_node", lambda path: Path("/dev/video0"))
    ordinary_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    realsense_frame = np.ones((480, 640, 3), dtype=np.uint8)
    ordinary_closed = Mock()

    @contextmanager
    def open_v4l(path, width, height, fps):
        assert (path, width, height, fps) == ("/dev/v4l/by-path/example-video-index0", 640, 480, 15)
        try:
            yield lambda: ordinary_frame
        finally:
            ordinary_closed()

    pipeline, stream_config, robot = Mock(), Mock(), Mock()
    frame = SimpleNamespace(get_data=lambda: realsense_frame)
    pipeline.wait_for_frames.return_value.get_color_frame.return_value = frame
    rs = SimpleNamespace(
        camera_info=SimpleNamespace(serial_number="serial"),
        context=lambda: SimpleNamespace(query_devices=lambda: [SimpleNamespace(get_info=lambda key: "EXAMPLE_LEFT")]),
        pipeline=lambda context: pipeline, config=lambda: stream_config,
        stream=SimpleNamespace(color="color"), format=SimpleNamespace(bgr8="BGR"),
    )
    robot.get_robot_state.return_value = SimpleNamespace(
        timestamp=time.time(), angles=[0, 1, 2, 3, 4, 5], gripper=400,
    )
    create_robot = Mock(return_value=robot)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setitem(sys.modules, "alicia_m_sdk", SimpleNamespace(create_robot=create_robot))
    monkeypatch.setattr(linux_live, "_open_v4l", open_v4l)

    with inputs.observations("test instruction") as observations:
        sample = next(observations)
        assert list(sample.images) == ["cam_head", "cam_left"]
        np.testing.assert_array_equal(sample.images["cam_head"], ordinary_frame)
        np.testing.assert_array_equal(sample.images["cam_left"], realsense_frame)
        np.testing.assert_array_equal(sample.state, [0, 1, 2, 3, 4, 5, 400])
        assert sample.instruction == "test instruction"
        robot.get_robot_state.return_value.timestamp -= 10
        with pytest.raises(RuntimeError, match="no fresh Alicia-M state"):
            next(observations)

    stream_config.enable_device.assert_called_once_with("EXAMPLE_LEFT")
    create_robot.assert_called_once_with(
        port="/dev/serial/by-id/example-arm", control_aim="follower", control_mode=None, auto_connect=False,
    )
    ordinary_closed.assert_called_once()
    pipeline.stop.assert_called_once()
    robot.disconnect.assert_called_once()


def test_linux_rejects_camera_aliases_pointing_to_same_node(linux_config, monkeypatch):
    config, checkpoint = linux_config
    file_data = json.loads(config.read_text(encoding="utf-8"))
    file_data["cameras"]["cam_left"] = {"device_path": "/dev/video0"}
    config.write_text(json.dumps(file_data), encoding="utf-8")
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(linux_live, "_video_node", lambda path: Path("/dev/video0"))
    create_robot = Mock()
    monkeypatch.setitem(sys.modules, "alicia_m_sdk", SimpleNamespace(create_robot=create_robot))

    with pytest.raises(ValueError, match="different camera"), linux_live.LinuxInputs(config, checkpoint).observations(None):
        pytest.fail("duplicate cameras must fail before opening devices")
    create_robot.assert_not_called()
