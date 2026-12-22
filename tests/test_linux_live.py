from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import sparkrt
from sparkrt import __main__ as cli, alicia_live, linux_live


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


@pytest.fixture
def linux_arm(linux_config, monkeypatch):
    config, checkpoint = linux_config
    checkpoint["cameras"].pop("cam_left")
    checkpoint["robot_io"].update(action_type="absolute_joint_position", action_joint_unit="rad")
    checkpoint["model"] = "act"
    robot = Mock()
    feedback = {
        "version": SimpleNamespace(device_type="F"),
        "all": SimpleNamespace(timestamp=10, angles=[0.0] * 6, gripper=500),
        "status": SimpleNamespace(has_motor_error=False),
    }
    robot.get_robot_state.side_effect = feedback.__getitem__
    robot.set_robot_state.return_value = True
    policy = Mock(action_dim=7, n_action_steps=50, metadata=SimpleNamespace(device="cpu"))
    policy.predict_chunk.return_value = np.tile([0.3] * 6 + [700.0], (100, 1))
    clock = SimpleNamespace(time=lambda: 10, monotonic=lambda: 0, sleep=Mock())
    monkeypatch.setattr(alicia_live, "time", clock)
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    monkeypatch.setattr(cli, "checkpoint_info", lambda path: (path, checkpoint))
    monkeypatch.setattr(sparkrt, "load_policy", lambda *args, **kwargs: nullcontext(policy))
    monkeypatch.setattr(Path, "is_char_device", lambda path: True)
    monkeypatch.setattr(linux_live, "_video_node", lambda path: Path("/dev/video0"))
    monkeypatch.setattr(linux_live, "_open_v4l", lambda *args: nullcontext(lambda: object()))
    monkeypatch.setitem(sys.modules, "alicia_m_sdk", SimpleNamespace(create_robot=lambda **kwargs: robot))
    return SimpleNamespace(
        config=config, checkpoint=checkpoint, robot=robot, feedback=feedback, policy=policy, clock=clock,
    )


def _infer_live(arm, *flags):
    model = arm.checkpoint["model"]
    argv = ["infer", "--model", model, "--checkpoint", "unused", "--hardware", str(arm.config), *flags]
    if model == "pi05":
        argv += ["--instruction", "Pick up the object"]
    cli.main(argv)


@pytest.mark.parametrize("model, steps", [("act", 100), ("pi05", 50)])
@pytest.mark.parametrize("mode", ["preview", "once", "continuous"])
def test_linux_motion_lifecycle(linux_arm, model, steps, mode):
    arm = linux_arm
    arm.checkpoint["model"] = model
    arm.policy.predict_chunk.return_value = arm.policy.predict_chunk.return_value[:steps]
    if mode == "preview":
        _infer_live(arm, "--once")
    elif mode == "once":
        _infer_live(arm, "--execute", "--speed", "0.25", "--once")
    else:
        arm.clock.sleep.side_effect = [None, KeyboardInterrupt]
        with pytest.raises(SystemExit) as error:
            _infer_live(arm, "--execute", "--speed", "0.25")
        assert error.value.code == 130

    arm.robot.disconnect.assert_called_once()
    assert arm.robot.mock_calls[-1][0] == "disconnect"
    arm.policy.predict_chunk.assert_called_once()
    if model == "pi05":
        assert arm.policy.predict_chunk.call_args.args[0].instruction == "Pick up the object"
    if mode == "preview":
        arm.robot.set_robot_state.assert_not_called()
        return

    sent = arm.robot.set_robot_state.call_args_list
    assert len(sent) == (8 if mode == "once" else 2) + 1
    assert sent[0].kwargs["target_joints"] == pytest.approx([0.15] * 6)
    assert sent[0].kwargs["gripper_value"] == 600
    assert sent[0].kwargs["speed"] == 3
    assert sent[0].kwargs["gripper_speed"] == 5
    assert sent[-1].kwargs["target_joints"] == [0.0] * 6
    assert sent[-1].kwargs["gripper_value"] == 500


@pytest.mark.parametrize("speed", ["2", "2.01", "100"])
def test_linux_caps_motion_speed(linux_arm, speed, capsys):
    _infer_live(linux_arm, "--execute", "--speed", speed, "--once")
    target = linux_arm.robot.set_robot_state.call_args_list[0].kwargs
    assert target["speed"] == 24
    assert target["gripper_speed"] == 40
    assert linux_arm.clock.sleep.call_args.args[0] == pytest.approx(1 / 30)
    assert "--speed" not in capsys.readouterr().err


@pytest.mark.parametrize("problem, message", [
    ("leader", "follower"),
    ("stale", "no fresh"),
    ("motor", "motor error"),
    ("relative", "absolute"),
    ("degrees", "radians"),
    ("shape", "seven-value"),
    ("nan", "non-finite"),
])
def test_linux_rejects_unsafe_motion(linux_arm, problem, message, capsys):
    arm = linux_arm
    if problem == "leader":
        arm.feedback["version"].device_type = "L"
    elif problem == "stale":
        arm.feedback["all"].timestamp -= 5
    elif problem == "motor":
        arm.feedback["status"].has_motor_error = True
    elif problem == "relative":
        arm.checkpoint["robot_io"]["action_type"] = "relative_joint_position"
    elif problem == "degrees":
        arm.checkpoint["robot_io"]["action_joint_unit"] = "deg"
    elif problem == "shape":
        arm.policy.action_dim = 6
    elif problem == "nan":
        arm.policy.predict_chunk.return_value[3, 0] = np.nan

    with pytest.raises(SystemExit) as error:
        _infer_live(arm, "--execute", "--once")
    assert error.value.code == 1
    assert message in capsys.readouterr().err
    arm.robot.set_robot_state.assert_not_called()
    if arm.robot.connect.called:
        arm.robot.disconnect.assert_called_once()


def test_linux_saved_images_cannot_move_robot(linux_arm, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["infer", "--model", "act", "--checkpoint", "unused", "--images-dir", ".", "--execute"])
    assert error.value.code == 1
    assert "requires live cameras" in capsys.readouterr().err
    linux_arm.robot.connect.assert_not_called()
    linux_arm.robot.set_robot_state.assert_not_called()
