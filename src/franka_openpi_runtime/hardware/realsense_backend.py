"""Serial-bound RealSense RGB capture with delayed SDK import."""

from collections.abc import Callable, Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np


class RealSenseBackend:
    def __init__(
        self,
        cameras: Mapping[str, Mapping[str, Any]],
        *,
        warmup_frames: int = 30,
        sdk: Any | None = None,
    ) -> None:
        if sdk is None:
            import pyrealsense2 as rs

            sdk = rs
        if warmup_frames < 0:
            raise ValueError("warmup_frames must be non-negative")
        self._sdk = sdk
        self._cameras = {str(name): dict(config) for name, config in cameras.items()}
        if not self._cameras:
            raise ValueError("at least one camera must be configured")
        serials = [config.get("serial") for config in self._cameras.values()]
        if any(not isinstance(serial, str) or not serial for serial in serials):
            raise ValueError("every camera requires a serial")
        if len(set(serials)) != len(serials):
            raise ValueError("camera serials must be unique")
        self._warmup_frames = int(warmup_frames)
        self._pipelines: dict[str, Any] = {}

    def _available_serials(self) -> set[str]:
        devices = self._sdk.context().query_devices()
        return {
            str(device.get_info(self._sdk.camera_info.serial_number))
            for device in devices
        }

    def start(self) -> None:
        if self._pipelines:
            raise RuntimeError("RealSense backend is already started")
        required = {str(config["serial"]) for config in self._cameras.values()}
        missing = required - self._available_serials()
        if missing:
            raise RuntimeError(f"configured RealSense serials are unavailable: {sorted(missing)}")
        try:
            for logical_name, camera in self._cameras.items():
                pipeline = self._sdk.pipeline()
                stream_config = self._sdk.config()
                stream_config.enable_device(str(camera["serial"]))
                stream_config.enable_stream(
                    self._sdk.stream.color,
                    int(camera["width"]),
                    int(camera["height"]),
                    self._sdk.format.bgr8,
                    int(camera["fps"]),
                )
                pipeline.start(stream_config)
                self._pipelines[logical_name] = pipeline
            for _ in range(self._warmup_frames):
                for pipeline in self._pipelines.values():
                    pipeline.wait_for_frames()
        except Exception:
            self.stop()
            raise

    def capture(self) -> dict[str, np.ndarray]:
        if set(self._pipelines) != set(self._cameras):
            raise RuntimeError("RealSense backend must be started before capture")
        images: dict[str, np.ndarray] = {}
        for logical_name, pipeline in self._pipelines.items():
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                raise RuntimeError(f"camera {logical_name} returned no color frame")
            bgr = np.asanyarray(color_frame.get_data())
            if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[-1] != 3:
                raise RuntimeError(f"camera {logical_name} returned invalid BGR frame {bgr.shape}/{bgr.dtype}")
            images[logical_name] = bgr[..., ::-1].copy()
        return images

    def save_check_images(
        self,
        run_dir: Path,
        *,
        image_writer: Callable[[Path, np.ndarray], bool] | None = None,
    ) -> Path:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if image_writer is None:
            import cv2

            image_writer = lambda path, rgb: bool(cv2.imwrite(str(path), rgb[..., ::-1]))
        images = self.capture()
        manifest: dict[str, Any] = {"cameras": {}}
        for logical_name, rgb in images.items():
            destination = run_dir / f"{logical_name}.png"
            if not image_writer(destination, rgb):
                raise RuntimeError(f"failed to write camera check image: {destination}")
            manifest["cameras"][logical_name] = {
                "serial": self._cameras[logical_name]["serial"],
                "shape": list(rgb.shape),
                "dtype": str(rgb.dtype),
                "file": destination.name,
            }
        manifest_path = run_dir / "camera_manifest.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
        return manifest_path

    def stop(self) -> None:
        pipelines = tuple(self._pipelines.values())
        self._pipelines.clear()
        for pipeline in pipelines:
            try:
                pipeline.stop()
            except Exception:
                pass

    def __enter__(self) -> "RealSenseBackend":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
