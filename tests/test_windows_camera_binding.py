from contextlib import contextmanager, nullcontext
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import sparkrt
from sparkrt import __main__ as cli, alicia_live, windows_live
from sparkrt.windows_live import (
    WindowsInputs,
    _camera_selector,
    _cameras,
    _ordinary_cameras,
    _port_path,
    _resolve_cameras,
    _video_devices,
    list_usb_cameras,
)


PORT_A = "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(3)"
PORT_B = "PCIROOT(0)#PCI(1400)#USBROOT(0)#USB(4)"


def test_mixed_bindings_follow_port_and_serial_after_swap():
    before = [{"serial": "old", "usb_location": PORT_A}, {"serial": "left", "usb_location": PORT_B}]
    after = [{"serial": "new", "usb_location": PORT_A}, {"serial": "left", "usb_location": PORT_B + "#USB(2)"}]
    selectors = {
        "cam_head": _camera_selector("cam_head", {"usb_location": PORT_A.lower()}),
        "cam_left": _camera_selector("cam_left", "left"),
    }

    assert _resolve_cameras(selectors, before) == dict(zip(selectors, before, strict=True))
    assert _resolve_cameras(selectors, after) == dict(zip(selectors, after, strict=True))


def test_one_camera_cannot_fill_two_roles():
    selectors = {"cam_head": ("usb_location", PORT_A.casefold()), "cam_left": ("serial", "same")}
    with pytest.raises(ValueError, match="same device"):
        _resolve_cameras(selectors, [{"serial": "same", "usb_location": PORT_A}])


@pytest.mark.parametrize("locations", [[], [None], [PORT_A, PORT_A]])
def test_unresolved_or_ambiguous_port_is_rejected(locations):
    cameras = [{"serial": str(index), "usb_location": path} for index, path in enumerate(locations)]
    with pytest.raises(RuntimeError, match="cam_head.*usb_location"):
        _resolve_cameras({"cam_head": ("usb_location", PORT_A.casefold())}, cameras)


def test_composite_interface_location_discards_interface_number():
    assert _port_path([PORT_A + "#USB(3)", PORT_A + "#USBMI(0)"], composite_interface=True) == PORT_A


def test_discovery_reports_usb_location_only_when_requested(monkeypatch):
    looked_up = []

    def locate(interface):
        looked_up.append(interface)
        return PORT_A

    monkeypatch.setattr("sparkrt.windows_live.UsbLocations", lambda: SimpleNamespace(for_interface=locate))
    camera_info = SimpleNamespace(name="model", serial_number="serial", physical_port="interface")
    first = SimpleNamespace(
        get_info={"model": "RealSense", "serial": "first", "interface": "Windows camera interface"}.__getitem__,
        supports=lambda key: True,
    )
    second = SimpleNamespace(
        get_info={"model": "RealSense", "serial": "second"}.__getitem__,
        supports=lambda key: False,
    )
    rs = SimpleNamespace(camera_info=camera_info)
    context = SimpleNamespace(query_devices=lambda: [first, second])

    assert _cameras(rs, context, include_usb_location=True) == [
        {"model": "RealSense", "serial": "first", "usb_location": PORT_A},
        {"model": "RealSense", "serial": "second", "usb_location": None},
    ]
    assert _cameras(rs, context) == [
        {"model": "RealSense", "serial": "first"},
        {"model": "RealSense", "serial": "second"},
    ]
    assert looked_up == ["Windows camera interface"]


_DIRECTSHOW_LIST = r'''
[in#0 @ f00] "USB Camera" (video)
[in#0 @ f00]   Alternative name "@device_pnp_external"
[in#0 @ f00] "Built-in Camera" (video)
[in#0 @ f00]   Alternative name "@device_pnp_integrated"
[in#0 @ f00] "Virtual Camera" (none)
[in#0 @ f00]   Alternative name "@device_sw_virtual"
[in#0 @ f00] "Microphone" (audio)
[in#0 @ f00]   Alternative name "@device_pnp_audio"
'''


def test_usb_discovery_excludes_integrated_camera(monkeypatch):
    monkeypatch.setattr("sparkrt.windows_live._ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr("subprocess.CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr("sparkrt.windows_live.subprocess.run", lambda *a, **kw: SimpleNamespace(stderr=_DIRECTSHOW_LIST))
    monkeypatch.setattr(
        "sparkrt.windows_live.UsbLocations",
        lambda: SimpleNamespace(external_camera=lambda id: (id == "external", PORT_A)),
    )
    assert list_usb_cameras() == [{"model": "USB Camera", "device_id": "@device_pnp_external", "usb_location": PORT_A}]


def test_legacy_directshow_lists_video_but_ignores_audio():
    output = '''
[dshow @ f00] DirectShow video devices
[dshow @ f00]  "USB Camera"
[dshow @ f00]   Alternative name "@device_pnp_external"
[dshow @ f00] DirectShow audio devices
[dshow @ f00]  "Microphone"
[dshow @ f00]   Alternative name "@device_pnp_audio"
'''
    assert _video_devices(output) == [("USB Camera", "@device_pnp_external")]


def test_usb_and_realsense_mix_and_realsense_alias_is_removed(monkeypatch):
    realsense = {"serial": "left", "usb_location": PORT_A}
    alias = {"device_id": "@device_pnp_alias", "usb_location": PORT_A}
    ordinary = {"device_id": "@device_pnp_external", "usb_location": PORT_B}
    monkeypatch.setattr("sparkrt.windows_live.list_usb_cameras", lambda: [alias, ordinary])

    usb_cameras = _ordinary_cameras([realsense])
    assert usb_cameras == [ordinary]
    for head_selector in ({"device_id": ordinary["device_id"]}, {"usb_location": PORT_B}):
        selectors = {"cam_head": _camera_selector("cam_head", head_selector), "cam_left": ("serial", "left")}
        assert _resolve_cameras(selectors, [realsense, *usb_cameras]) == {"cam_head": ordinary, "cam_left": realsense}


def _checkpoint_for(*roles):
    return {
        "cameras": {role: [3, 480, 640] for role in roles},
        "state_shape": [7],
        "robot_io": {
            "robot": "alicia_m", "arm_mode": "single_arm", "state_type": "joint_position",
            "state_joint_unit": "rad", "gripper_range": [0, 1000],
        },
    }


def test_two_camera_checkpoint_ignores_unused_empty_and_populated_slots(tmp_path, monkeypatch):
    monkeypatch.setattr("sparkrt.windows_live._require_windows", lambda: None)
    hardware = tmp_path / "hardware.json"
    hardware.write_text(json.dumps({
        "robot_port": "COM7",
        "cameras": {
            "cam_left": {"usb_location": PORT_B}, "cam_head": {"usb_location": PORT_A},
            "cam_right": None, "cam_aux1": {"usb_location": PORT_A}, "cam_aux2": None,
        },
    }))

    inputs = WindowsInputs(hardware, _checkpoint_for("cam_head", "cam_left"))
    assert inputs.selectors == {
        "cam_head": ("usb_location", PORT_A.casefold()), "cam_left": ("usb_location", PORT_B.casefold()),
    }
    assert list(inputs.selectors) == ["cam_head", "cam_left"]


def test_checkpoint_can_select_all_five_slots_by_usb_location(tmp_path, monkeypatch):
    monkeypatch.setattr("sparkrt.windows_live._require_windows", lambda: None)
    roles = ("cam_head", "cam_left", "cam_right", "cam_aux1", "cam_aux2")
    ports = {role: f"PCIROOT(0)#PCI(1400)#USBROOT(0)#USB({n})" for n, role in enumerate(roles, start=1)}
    hardware = tmp_path / "hardware.json"
    hardware.write_text(json.dumps({
        "robot_port": "COM7",
        "cameras": {role: {"usb_location": path} for role, path in ports.items()},
    }))

    inputs = WindowsInputs(hardware, _checkpoint_for(*roles))
    cameras = [{"usb_location": path, "device_id": role} for role, path in reversed(ports.items())]
    bound = _resolve_cameras(inputs.selectors, cameras)
    assert [camera["device_id"] for camera in bound.values()] == list(roles)


def test_required_empty_or_missing_slot_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr("sparkrt.windows_live._require_windows", lambda: None)
    hardware = tmp_path / "hardware.json"
    hardware.write_text(json.dumps({
        "robot_port": "COM7", "cameras": {"cam_head": {"usb_location": PORT_A}, "cam_left": None},
    }))
    with pytest.raises(ValueError, match="required by the checkpoint: cam_left, cam_right"):
        WindowsInputs(hardware, _checkpoint_for("cam_head", "cam_left", "cam_right"))


def test_left_realsense_can_start_slowly_then_uses_live_timeout(monkeypatch):
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    frames = SimpleNamespace(get_color_frame=lambda: SimpleNamespace(get_data=lambda: pixels))

    def delayed_left_frame(timeout_ms):
        if timeout_ms < 800:
            raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
        return frames

    head = SimpleNamespace(wait_for_frames=Mock(return_value=frames))
    left = SimpleNamespace(wait_for_frames=Mock(side_effect=delayed_left_frame))
    readers = {
        "cam_head": windows_live._realsense_reader(head),
        "cam_left": windows_live._realsense_reader(left),
    }
    monkeypatch.setattr(alicia_live, "_read_robot_state", lambda _: np.zeros(7))
    observations = alicia_live._read_observations(readers, object(), None)

    assert np.array_equal(next(observations).images["cam_left"], pixels)
    with pytest.raises(RuntimeError, match="could not read color frame for cam_left: Frame didn't arrive within 500"):
        next(observations)
    assert [entry.args[0] for entry in head.wait_for_frames.call_args_list] == [5000, 500]
    assert [entry.args[0] for entry in left.wait_for_frames.call_args_list] == [5000, 500]


@pytest.mark.parametrize(
    "flags, device_type, expected_status, predicted_count, motion_count, speed_multiplier",
    [
        (["--once"], "F", None, 1, 0, 1.0),
        (["--execute", "--once"], "F", None, 1, 9, 1.0),
        (["--execute", "--once", "--speed", "0.25"], "F", None, 1, 9, 0.25),
        (["--execute", "--once", "--speed", "1.25"], "F", None, 1, 9, 1.25),
        (["--execute", "--once", "--speed", "2"], "F", None, 1, 9, 2.0),
        (["--execute", "--once", "--speed", "100"], "F", None, 1, 9, 2.0),
        (["--execute", "--once", "--speed", "1e999"], "F", None, 1, 9, 2.0),
        (["--execute"], "F", 130, 1, 0, 1.0),
        (["--execute", "--once"], "L", 1, 0, 0, 1.0),
    ],
)
def test_windows_cli_motion_lifecycle(
    tmp_path, monkeypatch, capsys, flags, device_type, expected_status, predicted_count, motion_count, speed_multiplier
):
    hardware = tmp_path / "hardware.json"
    hardware.write_text(json.dumps({"robot_port": "COM7", "cameras": {"cam_head": {"device_id": "camera"}}}))
    info = _checkpoint_for("cam_head")
    continuous = "--execute" in flags and "--once" not in flags
    model = "pi05" if continuous else "act"
    info["model"] = model
    info["robot_io"].update(action_type="absolute_joint_position", action_joint_unit="rad")
    monkeypatch.setattr(cli, "checkpoint_info", lambda path: (path, info))
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr))
    monkeypatch.setattr(windows_live, "_require_windows", lambda: None)
    monkeypatch.setattr(windows_live, "_ordinary_cameras", lambda cameras: [{"device_id": "camera"}])
    monkeypatch.setattr(windows_live, "open_camera", lambda *args: nullcontext(lambda: object()))
    monkeypatch.setattr(alicia_live, "time", SimpleNamespace(time=lambda: 10, monotonic=lambda: 0, sleep=lambda _: None))

    robot = Mock()
    robot.connect.return_value = True
    robot.set_robot_state.return_value = True
    feedback = {
        "version": SimpleNamespace(device_type=device_type),
        "all": SimpleNamespace(timestamp=10, angles=[0.0] * 6, gripper=500),
        "status": SimpleNamespace(has_motor_error=False),
    }
    robot.get_robot_state.side_effect = feedback.__getitem__
    monkeypatch.setitem(sys.modules, "alicia_m_sdk", SimpleNamespace(create_robot=lambda **kwargs: robot))
    actions = np.tile([0.3] * 6 + [700.0], (100, 1))
    policy = Mock(action_dim=7, n_action_steps=50, metadata=SimpleNamespace(device="cpu"))
    policy.predict_chunk.return_value = actions
    monkeypatch.setattr(sparkrt, "load_policy", lambda *args, **kwargs: nullcontext(policy))
    run_buffered = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(alicia_live._AliciaMotion, "execute_continuously", run_buffered)

    argv = ["infer", "--model", model, "--checkpoint", str(tmp_path), "--hardware", str(hardware), *flags]
    if continuous:
        argv += ["--instruction", "pick up the yellow mango"]
    if expected_status is None:
        cli.main(argv)
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(argv)
        assert error.value.code == expected_status

    assert policy.predict_chunk.call_count == predicted_count
    assert robot.set_robot_state.call_count == motion_count
    if continuous:
        assert run_buffered.call_args.args[0] is actions
        assert run_buffered.call_args.args[2] is policy.predict_chunk
        assert run_buffered.call_args.kwargs["execution_steps"] == 50
    else:
        run_buffered.assert_not_called()
    robot.disconnect.assert_called_once()
    assert robot.mock_calls[-1][0] == "disconnect"
    if motion_count:
        first_target = robot.set_robot_state.call_args_list[0].kwargs
        assert first_target["target_joints"] == pytest.approx([0.15] * 6)
        assert first_target["gripper_value"] == 600
        assert first_target["joint_format"] == "rad"
        assert first_target["speed"] == 12 * speed_multiplier
        assert first_target["gripper_speed"] == 20 * speed_multiplier
        assert first_target["wait_for_completion"] is False
        assert robot.set_robot_state.call_args.kwargs["target_joints"] == [0.0] * 6
        assert robot.set_robot_state.call_args.kwargs["gripper_value"] == 500
        assert "--speed" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--speed", "1.25"], "--speed requires --execute"),
        (["--execute", "--speed", "0"], "--speed must be at least 0.25"),
        (["--execute", "--speed", "0.249"], "--speed must be at least 0.25"),
        (["--execute", "--speed", "nan"], "--speed must be at least 0.25"),
    ],
)
def test_infer_rejects_invalid_motion_speed(flags, message, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["infer", "--model", "act", "--checkpoint", "unused", *flags])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("speed", [-1.0, 0.0, 0.249, float("nan")])
def test_motion_rejects_invalid_speed_without_cli(speed):
    robot = Mock()
    with pytest.raises(ValueError, match="at least 0.25"):
        alicia_live._AliciaMotion(robot, speed_multiplier=speed)
    robot.set_robot_state.assert_not_called()


def test_motion_stops_sending_targets_when_feedback_stales(monkeypatch):
    monkeypatch.setattr(alicia_live, "time", SimpleNamespace(time=lambda: 10, monotonic=lambda: 0, sleep=lambda _: None))
    robot = Mock()
    robot.get_robot_state.side_effect = [
        SimpleNamespace(timestamp=10, angles=[0.0] * 6, gripper=0),
        SimpleNamespace(has_motor_error=False),
        SimpleNamespace(timestamp=9, angles=[0.0] * 6, gripper=0),
    ]
    motion = alicia_live._AliciaMotion(robot)
    with pytest.raises(RuntimeError, match="no fresh Alicia-M state"):
        motion.execute_chunk(np.zeros((8, 7)))
    robot.set_robot_state.assert_called_once()


@pytest.mark.parametrize("release_tick", [13, 22])
@pytest.mark.parametrize("speed_multiplier, control_hz", [(1.0, 15), (1.25, 18.75), (100.0, 30)])
def test_buffered_motion_runs_during_prediction_and_holds_on_underrun(
    monkeypatch, capsys, release_tick, speed_multiplier, control_hz
):
    started, release, ready = Event(), Event(), Event()
    sent = []
    ticks = 0
    stop_tick = 19 if release_tick == 13 else 27
    real_executor = alicia_live.ThreadPoolExecutor

    @contextmanager
    def executor(**kwargs):
        with real_executor(**kwargs) as worker:
            def submit(callback):
                future = worker.submit(callback)
                future.add_done_callback(lambda _: ready.set())
                return future

            yield SimpleNamespace(submit=submit)

    def sleep(seconds):
        nonlocal ticks
        assert seconds == pytest.approx(1 / control_hz)
        ticks += 1
        if ticks == 11:
            assert started.wait(3)
        if ticks == release_tick:
            release.set()
            assert ready.wait(3)
        if ticks == stop_tick:
            raise KeyboardInterrupt

    def predict(_observation):
        started.set()
        assert release.wait(3)
        actions = np.tile([0.1] * 6 + [0.0], (20, 1))
        actions[:, -1] = np.arange(20) + 550
        return actions

    def record(**target):
        sent.append((ticks, target["target_joints"][0], target["gripper_value"]))
        return True

    monkeypatch.setattr(alicia_live, "ThreadPoolExecutor", executor)
    monkeypatch.setattr(alicia_live, "time", SimpleNamespace(
        time=lambda: 10, monotonic=lambda: ticks / control_hz, sleep=sleep,
    ))
    robot = Mock()
    robot.get_robot_state.side_effect = {
        "all": SimpleNamespace(timestamp=10, angles=[0.0] * 6, gripper=500),
        "status": SimpleNamespace(has_motor_error=False),
    }.__getitem__
    robot.set_robot_state.side_effect = record
    motion = alicia_live._AliciaMotion(robot, speed_multiplier=speed_multiplier)
    initial_plan = np.tile([0.05] * 6 + [500.0], (20, 1))
    with pytest.raises(KeyboardInterrupt):
        motion.execute_continuously(
            initial_plan, iter([object()] * 10), predict, execution_steps=20, prediction_elapsed=0.1,
        )
    assert 11 in [tick for tick, joint, _ in sent if joint == pytest.approx(0.05)]
    first_new = next((joint, gripper) for _, joint, gripper in sent if gripper >= 550)
    assert first_new[1] > 550  # Commands sent while predicting are skipped in the new chunk.
    assert first_new[0] == pytest.approx(0.05 if release_tick == 13 else 0.0)
    assert sent[-1] == (stop_tick, 0.0, 500.0)
    holds = [tick for tick, joint, gripper in sent[:-1] if joint == 0 and gripper == 500]
    assert holds == ([] if release_tick == 13 else [20])
    messages = capsys.readouterr().err
    assert f"Streaming buffered actions at {control_hz:g} Hz." in messages
    assert ("Action buffer empty" in messages) == (release_tick == 22)
