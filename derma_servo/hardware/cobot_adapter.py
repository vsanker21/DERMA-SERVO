from __future__ import annotations

import abc
import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Pose6D:
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 150.0
    rx_deg: float = 0.0
    ry_deg: float = 0.0
    rz_deg: float = 0.0


@dataclass
class StandoffReading:
    standoff_mm: float
    incidence_deg: float
    valid: bool = True


class CobotBackend(abc.ABC):
    """Abstract collaborative robot interface for P1 bench integration."""

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @abc.abstractmethod
    def get_pose(self) -> Pose6D: ...

    @abc.abstractmethod
    def move_to_pose(self, target: Pose6D, speed_mm_s: float = 50.0) -> None: ...

    @abc.abstractmethod
    def read_standoff(self) -> StandoffReading: ...

    @abc.abstractmethod
    def stop(self) -> None: ...


class SimulatedCobotBackend(CobotBackend):
    """Software-only backend wrapping the visual servo simulator."""

    def __init__(self, nominal_standoff_mm: float = 150.0):
        from derma_servo.control.visual_servo_sim import VisualServoSimulator

        self.nominal = nominal_standoff_mm
        self.servo = VisualServoSimulator(nominal_standoff_mm=nominal_standoff_mm)
        self._pose = Pose6D(z_mm=nominal_standoff_mm)
        self._connected = False
        self._patient_motion = 0.0

    def connect(self) -> None:
        self._connected = True
        logger.info("Simulated cobot connected")

    def disconnect(self) -> None:
        self._connected = False

    def set_patient_motion_mm(self, motion_mm: float) -> None:
        self._patient_motion = motion_mm

    def get_pose(self) -> Pose6D:
        return self._pose

    def move_to_pose(self, target: Pose6D, speed_mm_s: float = 50.0) -> None:
        measured = target.z_mm + self._patient_motion
        self.servo.step(measured, target.rz_deg, patient_motion_mm=self._patient_motion)
        self._pose = target

    def read_standoff(self) -> StandoffReading:
        err = abs(self._pose.z_mm - self.nominal)
        return StandoffReading(
            standoff_mm=self._pose.z_mm,
            incidence_deg=abs(self._pose.rz_deg),
            valid=err <= 0.5,
        )

    def stop(self) -> None:
        logger.info("Simulated cobot stop")


class UniversalRobotsBackend(CobotBackend):
    """
    UR cobot backend via ur_rtde (optional dependency).
    Install: pip install ur-rtde
    Configure robot IP in config.yaml under hardware.ur_ip.
    """

    def __init__(self, robot_ip: str, nominal_standoff_mm: float = 150.0):
        self.robot_ip = robot_ip
        self.nominal = nominal_standoff_mm
        self._rtde_c = None
        self._rtde_r = None
        self._pose = Pose6D(z_mm=nominal_standoff_mm)

    def connect(self) -> None:
        try:
            import rtde_control
            import rtde_receive
        except ImportError as e:
            raise ImportError(
                "ur-rtde not installed. Run: pip install ur-rtde"
            ) from e
        self._rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
        self._rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
        logger.info("Connected to UR robot at %s", self.robot_ip)

    def disconnect(self) -> None:
        if self._rtde_c:
            self._rtde_c.stopScript()
            self._rtde_c.disconnect()
        self._rtde_c = None
        self._rtde_r = None

    def get_pose(self) -> Pose6D:
        if self._rtde_r is None:
            return self._pose
        tcp = self._rtde_r.getActualTCPPose()
        return Pose6D(
            x_mm=tcp[0] * 1000,
            y_mm=tcp[1] * 1000,
            z_mm=tcp[2] * 1000,
            rx_deg=np.degrees(tcp[3]),
            ry_deg=np.degrees(tcp[4]),
            rz_deg=np.degrees(tcp[5]),
        )

    def move_to_pose(self, target: Pose6D, speed_mm_s: float = 50.0) -> None:
        if self._rtde_c is None:
            self._pose = target
            return
        pose_m = [
            target.x_mm / 1000,
            target.y_mm / 1000,
            target.z_mm / 1000,
            np.radians(target.rx_deg),
            np.radians(target.ry_deg),
            np.radians(target.rz_deg),
        ]
        self._rtde_c.moveL(pose_m, speed_mm_s / 1000, 0.5)
        self._pose = target

    def read_standoff(self) -> StandoffReading:
        # Standoff from external sensor — wire safety PLC input in P1
        pose = self.get_pose()
        return StandoffReading(
            standoff_mm=pose.z_mm,
            incidence_deg=abs(pose.rz_deg),
            valid=abs(pose.z_mm - self.nominal) <= 0.5,
        )

    def stop(self) -> None:
        if self._rtde_c:
            self._rtde_c.stopL(0.5)


def create_backend(backend: str, **kwargs) -> CobotBackend:
    if backend == "sim":
        return SimulatedCobotBackend(kwargs.get("nominal_standoff_mm", 150.0))
    if backend == "ur":
        return UniversalRobotsBackend(
            kwargs.get("robot_ip", "192.168.0.10"),
            kwargs.get("nominal_standoff_mm", 150.0),
        )
    raise ValueError(f"Unknown backend: {backend}")
