"""Digilent ADS control for red/blue LEDs and LF356 VOUT sensing."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import ModuleType


DIO_RED = 0
DIO_BLUE = 1
DIO_MASK = (1 << DIO_RED) | (1 << DIO_BLUE)


class DigilentController:
    """Control red on DIO0, blue on DIO1, and read LF356 VOUT on CH1."""

    def __init__(
        self,
        analog_channel: int = 1,
        analog_sample_hz: float = 1000,
        analog_range_v: float = 10,
    ) -> None:
        self.analog_channel = analog_channel
        self.analog_sample_hz = analog_sample_hz
        self.analog_range_v = analog_range_v
        self.handle = None
        self._device: ModuleType | None = None
        self._scope: ModuleType | None = None
        self._static: ModuleType | None = None

    def open(self) -> None:
        self._load_wf_sdk()
        assert self._device is not None
        assert self._scope is not None
        assert self._static is not None

        self.handle = self._device.open()
        self._enable_led_outputs()
        self.all_leds_off()
        self._static.set_current(self.handle, 16)
        self._scope.open(
            self.handle,
            sampling_frequency=self.analog_sample_hz,
            buffer_size=16,
            amplitude_range=self.analog_range_v,
        )

    def close(self) -> None:
        if self.handle is None:
            return
        assert self._device is not None
        assert self._scope is not None
        assert self._static is not None

        self.all_leds_off()
        self._scope.close(self.handle)
        self._static.close(self.handle)
        self._device.close(self.handle)
        self.handle = None

    def all_leds_off(self) -> None:
        """Turn both NPN LED drivers off: DIO0=LOW, DIO1=LOW."""
        self._write_led_mask(0)

    def set_red(self) -> None:
        """Turn on only red: DIO0=HIGH, DIO1=LOW."""
        self._write_led_mask(1 << DIO_RED)

    def set_blue(self) -> None:
        """Turn on only blue: DIO0=LOW, DIO1=HIGH."""
        self._write_led_mask(1 << DIO_BLUE)

    def read_vout(self, samples: int = 16) -> float:
        values = [self._read_analog_voltage() for _ in range(samples)]
        return sum(values) / len(values)

    def record_vout(self) -> list[float]:
        """Record a real CH1 waveform from LF356 VOUT, like the Lab 10 scope code."""
        assert self._scope is not None
        assert self.handle is not None
        return [
            float(value)
            for value in self._scope.record(self.handle, channel=self.analog_channel)
        ]

    def read_dio_states(self) -> dict[int, bool]:
        assert self._device is not None
        assert self._static is not None
        assert self.handle is not None

        if self._static.dwf.FDwfDigitalIOStatus(self.handle.handle) == 0:
            self._device.check_error()

        data = ctypes.c_uint32()
        if self._static.dwf.FDwfDigitalIOInputStatus(
            self.handle.handle,
            ctypes.byref(data),
        ) == 0:
            self._device.check_error()

        return {
            DIO_RED: bool(data.value & (1 << DIO_RED)),
            DIO_BLUE: bool(data.value & (1 << DIO_BLUE)),
        }

    def _enable_led_outputs(self) -> None:
        assert self._device is not None
        assert self._static is not None
        assert self.handle is not None

        enable = ctypes.c_uint16()
        if self._static.dwf.FDwfDigitalIOOutputEnableGet(
            self.handle.handle,
            ctypes.byref(enable),
        ) == 0:
            self._device.check_error()

        if self._static.dwf.FDwfDigitalIOOutputEnableSet(
            self.handle.handle,
            ctypes.c_int(enable.value | DIO_MASK),
        ) == 0:
            self._device.check_error()
        self._configure_dio()

    def _write_led_mask(self, led_mask: int) -> None:
        assert self._device is not None
        assert self._static is not None
        assert self.handle is not None

        current = ctypes.c_uint16()
        if self._static.dwf.FDwfDigitalIOOutputGet(
            self.handle.handle,
            ctypes.byref(current),
        ) == 0:
            self._device.check_error()

        next_mask = (current.value & ~DIO_MASK) | (led_mask & DIO_MASK)
        if self._static.dwf.FDwfDigitalIOOutputSet(
            self.handle.handle,
            ctypes.c_int(next_mask),
        ) == 0:
            self._device.check_error()
        self._configure_dio()

    def _configure_dio(self) -> None:
        assert self._device is not None
        assert self._static is not None
        assert self.handle is not None

        if self._static.dwf.FDwfDigitalIOConfigure(self.handle.handle) == 0:
            self._device.check_error()

    def _read_analog_voltage(self) -> float:
        assert self._scope is not None
        assert self.handle is not None
        return float(self._scope.measure(self.handle, self.analog_channel))

    def _load_wf_sdk(self) -> None:
        if self._device is not None:
            return

        repo_root = Path(__file__).resolve().parents[3]
        lab10_dir = repo_root / "lab10"
        if str(lab10_dir) not in sys.path:
            sys.path.insert(0, str(lab10_dir))

        from WF_SDK import device, scope, static

        self._device = device
        self._scope = scope
        self._static = static
