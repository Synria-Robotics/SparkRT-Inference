"""Shared Alicia-M feedback, execution and motion control for live cameras."""

from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import ceil
import sys
import time


MIN_SPEED_MULTIPLIER = 0.25
MAX_SPEED_MULTIPLIER = 2.0


def limit_motion_speed(speed: float) -> float:
    # Never raise a requested speed to the minimum when driving the arm.
    if not speed >= MIN_SPEED_MULTIPLIER:
        raise ValueError(f"--speed must be at least {MIN_SPEED_MULTIPLIER:g}")
    return min(speed, MAX_SPEED_MULTIPLIER)


class AliciaInputs(ABC):
    def __init__(self, checkpoint: dict) -> None:
        robot_io = checkpoint["robot_io"] or {}
        if (
            robot_io.get("robot") != "alicia_m"
            or robot_io.get("arm_mode") != "single_arm"
            or robot_io.get("state_type") != "joint_position"
            or robot_io.get("state_joint_unit") != "rad"
            or robot_io.get("gripper_range") != [0, 1000]
            or checkpoint["state_shape"] != [7]
        ):
            raise ValueError("Live input needs an Alicia-M single-arm checkpoint with 6 radian joints and a 0–1000 gripper")
        self.robot_io = robot_io

    @abstractmethod
    def _connected(self, instruction: str | None):
        """Return a context manager for observations and the connected follower."""

    @contextmanager
    def observations(self, instruction: str | None):
        with self._connected(instruction) as (observations, _):
            yield observations

    @contextmanager
    def execution(self, instruction: str | None, *, speed_multiplier: float = 1.0):
        if (
            self.robot_io.get("action_type") != "absolute_joint_position"
            or self.robot_io.get("action_joint_unit") != "rad"
        ):
            raise ValueError("--execute requires absolute Alicia-M joint targets in radians")

        with self._connected(instruction) as (observations, robot):
            version = robot.get_robot_state("version")
            if version is None or str(getattr(version, "device_type", "")).upper() not in {"F", "FOLLOWER"}:
                raise RuntimeError(f"could not verify that {self.port} is an Alicia-M follower")
            motion = _AliciaMotion(robot, speed_multiplier=speed_multiplier)
            try:
                yield observations, motion
            finally:
                motion.hold()


def _read_observations(readers, robot, instruction):
    from sparkrt import Observation

    while True:
        images = {}
        for role, read in readers.items():
            try:
                images[role] = read()
            except RuntimeError as error:
                raise RuntimeError(f"could not read color frame for {role}: {error}") from error

        yield Observation(images=images, state=_read_robot_state(robot), instruction=instruction)


def _read_robot_state(robot):
    import numpy as np

    sample = robot.get_robot_state("all")
    if sample is None or not 0 <= time.time() - sample.timestamp <= 0.5:
        raise RuntimeError("no fresh Alicia-M state received")
    angles = list(sample.angles)
    if len(angles) != 6 or sample.gripper is None or not 0 <= sample.gripper <= 1000:
        raise RuntimeError("Alicia-M state must contain six joints and a measured gripper position (0–1000)")
    state = np.asarray([*angles, sample.gripper], dtype=np.float32)
    if not np.isfinite(state).all():
        raise RuntimeError("Alicia-M state contains non-finite values")
    return state


class _AliciaMotion:
    _TRANSITION_STEPS = 6

    def __init__(self, robot, *, speed_multiplier: float = 1.0) -> None:
        import numpy as np

        self.robot = robot
        self._speed_multiplier = limit_motion_speed(speed_multiplier)
        self._control_hz = 15 * self._speed_multiplier
        self._period = 1 / self._control_hz
        self._max_offset = np.array([0.15] * 6 + [100.0], dtype=np.float32)
        self._last_target = None
        self._needs_hold = False

    def execute_chunk(self, actions) -> None:
        for action in self._checked_actions(actions)[:8]:
            deadline = time.monotonic() + self._period
            self._move(action)
            time.sleep(max(0.0, deadline - time.monotonic()))

    def execute_continuously(self, actions, observations, predict, *, execution_steps, prediction_elapsed) -> None:
        horizon = min(execution_steps, 50)
        if horizon < 1:
            raise ValueError("Alicia-M execution requires at least one planned action")
        plan = self._checked_actions(actions)[:horizon]
        sent_at = deque(maxlen=horizon)
        pending = None
        waiting = False

        def predict_next():
            started_at = time.monotonic()
            observation = next(observations)
            observed_at = time.monotonic()
            targets = self._checked_actions(predict(observation))[:horizon]
            return targets, observed_at, time.monotonic() - started_at

        print(f"Streaming buffered actions at {self._control_hz:g} Hz.", file=sys.stderr, flush=True)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="SparkRT-prediction") as worker:
            try:
                while True:
                    deadline = time.monotonic() + self._period
                    if pending is not None and pending.done() and (
                        len(plan) <= self._TRANSITION_STEPS or pending.exception() is not None
                    ):
                        targets, observed_at, prediction_elapsed = pending.result()
                        pending = None
                        # Align the new prediction with the commands actually sent since its observation.
                        elapsed_steps = sum(sent > observed_at for sent in sent_at)
                        if elapsed_steps < len(targets):
                            plan = self._join_plans(plan, targets[elapsed_steps:])

                    lead = min(horizon - 1, max(horizon // 2, ceil(prediction_elapsed / self._period) + 8))
                    if pending is None and len(plan) <= lead:
                        pending = worker.submit(predict_next)

                    if len(plan):
                        self._move(plan[0])
                        sent_at.append(time.monotonic())
                        plan = plan[1:]
                        waiting = False
                    elif not waiting:
                        self._hold_position()
                        print("Action buffer empty. Holding for the next prediction.", file=sys.stderr, flush=True)
                        waiting = True
                    time.sleep(max(0.0, deadline - time.monotonic()))
            finally:
                # Stop motion before waiting for a running prediction or closing its inputs.
                self.hold()
                if pending is not None:
                    pending.cancel()

    def _join_plans(self, remaining, targets):
        import numpy as np

        steps = min(self._TRANSITION_STEPS, len(targets))
        if self._last_target is None or steps < 2:
            return targets
        old_joints = np.repeat(self._last_target[None, :6], steps, axis=0)
        overlap = min(steps, len(remaining))
        if overlap:
            old_joints[:overlap] = remaining[:overlap, :6]
            old_joints[overlap:] = old_joints[overlap - 1]
        progress = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
        weight = progress * progress * (3.0 - 2.0 * progress)
        joined = targets.copy()
        joined[:steps, :6] = old_joints + weight * (targets[:steps, :6] - old_joints)
        return joined

    @staticmethod
    def _checked_actions(actions):
        import numpy as np

        if actions.ndim != 2 or actions.shape[1] != 7 or actions.shape[0] == 0:
            raise ValueError("Alicia-M actions must be a nonempty sequence of six joints and one gripper target")
        if not np.isfinite(actions).all():
            raise ValueError("Alicia-M actions contain non-finite values")
        return actions

    def _move(self, action) -> None:
        import numpy as np

        current = self._read_ready_state()
        target = np.clip(action, current - self._max_offset, current + self._max_offset)
        self._needs_hold = True
        self._send(target)
        self._last_target = target

    def hold(self) -> None:
        try:
            self._hold_position()
        except Exception as error:
            print(f"sparkrt: could not hold Alicia-M at its current position: {error}", file=sys.stderr, flush=True)

    def _hold_position(self) -> None:
        if self._needs_hold:
            target = self._read_ready_state()
            self._send(target)
            self._last_target = target
            self._needs_hold = False

    def _read_ready_state(self):
        state = _read_robot_state(self.robot)
        status = self.robot.get_robot_state("status")
        if status is not None and status.has_motor_error:
            raise RuntimeError("Alicia-M reports a motor error")
        return state

    def _send(self, target) -> None:
        if not self.robot.set_robot_state(
            target_joints=target[:6].tolist(),
            gripper_value=min(1000.0, max(0.0, float(target[6]))),
            joint_format="rad",
            speed=12 * self._speed_multiplier,
            gripper_speed=20 * self._speed_multiplier,
            wait_for_completion=False,
        ):
            raise RuntimeError("Alicia-M SDK rejected a motion target")
