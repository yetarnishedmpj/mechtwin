"""Synthetic sensor simulator for a rotating mechanical system."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Iterator

import numpy as np
import pandas as pd


class FaultType(StrEnum):
    """Supported operating conditions for the rotating system."""

    NORMAL = "normal"
    IMBALANCE = "imbalance"
    BEARING_FAILURE = "bearing_failure"
    OVERHEATING = "overheating"
    COMBINED = "combined"


@dataclass(slots=True)
class SimulationConfig:
    """Configuration for synthetic time-series generation."""

    duration_seconds: int = 300
    sample_rate_hz: int = 10
    base_rpm: float = 1800.0
    rpm_variation: float = 18.0
    base_load: float = 0.65
    load_variation: float = 0.08
    base_temperature_c: float = 48.0
    ambient_temperature_c: float = 28.0
    vibration_base_g: float = 0.18
    noise_std: float = 0.015
    degradation_rate: float = 0.12
    random_seed: int | None = 42
    start_time: str = "2026-01-01T00:00:00"

    @property
    def total_samples(self) -> int:
        """Number of generated samples."""

        return self.duration_seconds * self.sample_rate_hz


class RotatingSystemSimulator:
    """Generate realistic multi-sensor signals for a rotating machine."""

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()
        self._rng = np.random.default_rng(self.config.random_seed)

    def generate_dataframe(
        self,
        fault_type: FaultType = FaultType.NORMAL,
        severity: float = 0.0,
        include_metadata: bool = True,
    ) -> pd.DataFrame:
        """Generate a time-series dataset for the requested operating condition."""

        severity = float(np.clip(severity, 0.0, 1.0))
        time_axis = np.arange(self.config.total_samples) / self.config.sample_rate_hz
        timestamps = pd.date_range(
            start=self.config.start_time,
            periods=self.config.total_samples,
            freq=pd.to_timedelta(1 / self.config.sample_rate_hz, unit="s"),
        )

        load = self._simulate_load(time_axis, severity, fault_type)
        rpm = self._simulate_rpm(time_axis, load, severity, fault_type)
        temperature = self._simulate_temperature(time_axis, load, rpm, severity, fault_type)
        vibration = self._simulate_vibration(time_axis, rpm, load, temperature, severity, fault_type)

        frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "elapsed_seconds": time_axis,
                "rpm": rpm,
                "load": load,
                "temperature_c": temperature,
                "vibration_g": vibration,
            }
        )

        if include_metadata:
            frame["fault_type"] = fault_type.value
            frame["fault_severity"] = severity
            frame["degradation_index"] = self._degradation_curve(time_axis, severity)

        return frame

    def stream_samples(
        self,
        fault_type: FaultType = FaultType.NORMAL,
        severity: float = 0.0,
        chunk_size: int = 1,
    ) -> Iterator[pd.DataFrame]:
        """Yield simulated samples in streaming-friendly chunks."""

        data = self.generate_dataframe(fault_type=fault_type, severity=severity)
        for start in range(0, len(data), chunk_size):
            yield data.iloc[start : start + chunk_size].reset_index(drop=True)

    def with_seed(self, seed: int | None) -> "RotatingSystemSimulator":
        """Return a new simulator instance with the same config and a different seed."""

        config = replace(self.config, random_seed=seed)
        return RotatingSystemSimulator(config)

    def _simulate_load(
        self,
        time_axis: np.ndarray,
        severity: float,
        fault_type: FaultType,
    ) -> np.ndarray:
        load_wave = self.config.base_load + 0.05 * np.sin(2 * np.pi * time_axis / 45.0)
        load_wave += self.config.load_variation * np.sin(2 * np.pi * time_axis / 12.0)
        load_wave += self._rng.normal(0.0, self.config.noise_std, size=time_axis.size)

        if fault_type in {FaultType.OVERHEATING, FaultType.COMBINED}:
            load_wave += 0.08 * severity
        if fault_type in {FaultType.BEARING_FAILURE, FaultType.COMBINED}:
            load_wave += 0.02 * severity * np.sin(2 * np.pi * time_axis / 4.0)

        return np.clip(load_wave, 0.2, 1.2)

    def _simulate_rpm(
        self,
        time_axis: np.ndarray,
        load: np.ndarray,
        severity: float,
        fault_type: FaultType,
    ) -> np.ndarray:
        rpm = self.config.base_rpm + self.config.rpm_variation * np.sin(2 * np.pi * time_axis / 18.0)
        rpm -= (load - self.config.base_load) * 95.0
        rpm += self._rng.normal(0.0, 3.5, size=time_axis.size)

        if fault_type in {FaultType.IMBALANCE, FaultType.COMBINED}:
            rpm += 8.0 * severity * np.sin(2 * np.pi * time_axis / 1.5)
        if fault_type in {FaultType.BEARING_FAILURE, FaultType.COMBINED}:
            rpm -= 14.0 * self._degradation_curve(time_axis, severity)

        return np.clip(rpm, 1200.0, 2400.0)

    def _simulate_temperature(
        self,
        time_axis: np.ndarray,
        load: np.ndarray,
        rpm: np.ndarray,
        severity: float,
        fault_type: FaultType,
    ) -> np.ndarray:
        normalized_rpm = (rpm - 1200.0) / 1200.0
        degradation = self._degradation_curve(time_axis, severity)
        thermal_response = (
            self.config.base_temperature_c
            + 12.0 * (load - 0.5)
            + 5.0 * normalized_rpm
            + 10.0 * degradation * self.config.degradation_rate
        )
        thermal_response += 1.2 * np.sin(2 * np.pi * time_axis / 120.0)
        thermal_response += self._rng.normal(0.0, 0.35, size=time_axis.size)

        if fault_type in {FaultType.OVERHEATING, FaultType.COMBINED}:
            thermal_response += 10.0 * severity + 6.0 * degradation
        if fault_type in {FaultType.BEARING_FAILURE, FaultType.COMBINED}:
            thermal_response += 2.5 * severity

        return np.maximum(thermal_response, self.config.ambient_temperature_c)

    def _simulate_vibration(
        self,
        time_axis: np.ndarray,
        rpm: np.ndarray,
        load: np.ndarray,
        temperature: np.ndarray,
        severity: float,
        fault_type: FaultType,
    ) -> np.ndarray:
        rotational_frequency_hz = rpm / 60.0
        phase = 2 * np.pi * np.cumsum(rotational_frequency_hz) / self.config.sample_rate_hz

        base_signal = self.config.vibration_base_g * np.sin(phase)
        harmonic = 0.05 * np.sin(2 * phase)
        load_coupling = 0.06 * (load - self.config.base_load)
        thermal_coupling = 0.003 * (temperature - self.config.base_temperature_c)
        vibration = base_signal + harmonic + load_coupling + thermal_coupling
        vibration += self._rng.normal(0.0, self.config.noise_std, size=time_axis.size)

        degradation = self._degradation_curve(time_axis, severity)
        vibration += 0.08 * degradation

        if fault_type in {FaultType.IMBALANCE, FaultType.COMBINED}:
            vibration += 0.22 * severity * np.sin(phase + np.pi / 6)

        if fault_type in {FaultType.BEARING_FAILURE, FaultType.COMBINED}:
            impulse_mask = self._rng.random(time_axis.size) < (0.008 + 0.025 * severity)
            impulses = impulse_mask * self._rng.normal(0.45 + 0.4 * severity, 0.12, size=time_axis.size)
            vibration += impulses
            vibration += 0.06 * severity * np.sin(8 * phase)

        if fault_type in {FaultType.OVERHEATING, FaultType.COMBINED}:
            vibration += 0.04 * severity * np.sin(phase / 3.0)

        return np.abs(vibration)

    def _degradation_curve(self, time_axis: np.ndarray, severity: float) -> np.ndarray:
        """Progressive wear curve that increases over the simulated horizon."""

        normalized_time = time_axis / max(time_axis[-1], 1.0)
        baseline = self.config.degradation_rate * normalized_time**1.6
        return np.clip(baseline + severity * normalized_time**2, 0.0, 1.0)


def build_demo_dataset() -> pd.DataFrame:
    """Create a mixed-condition dataset useful for smoke tests and demos."""

    simulator = RotatingSystemSimulator()
    scenarios = [
        simulator.generate_dataframe(FaultType.NORMAL, severity=0.0),
        simulator.with_seed(7).generate_dataframe(FaultType.IMBALANCE, severity=0.45),
        simulator.with_seed(21).generate_dataframe(FaultType.BEARING_FAILURE, severity=0.65),
        simulator.with_seed(84).generate_dataframe(FaultType.OVERHEATING, severity=0.6),
    ]
    return pd.concat(scenarios, ignore_index=True)
