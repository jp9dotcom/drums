"""AirTouch entry point."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
import threading
from dataclasses import replace
from pathlib import Path

from capture.camera import CameraThread, camera_report
from config import PROJECT_ROOT, Config, ConfigError, load_config, resolve
from drums.app import BodyDrums, FingerDrums, run_drums
from drums.samples import download_samples
from drums.soundkits import KIT_NAMES
from input.hotkeys import HotkeyListener
from input.mouse import PynputMouse, SafeMouse, enable_dpi_awareness, primary_screen_size
from pipeline import Pipeline
from ui.debug_view import DebugView

log = logging.getLogger("airtouch")


def run(config: Config) -> int:
    """Run AirTouch until the kill switch, window close or Ctrl+C. Returns the exit code."""
    enable_dpi_awareness()
    screen = primary_screen_size()
    log.info("Primary screen: %dx%d", *screen)

    mouse = SafeMouse(PynputMouse())
    camera = CameraThread(config.camera, config.perf.window)
    pipeline = Pipeline(config, camera, mouse, screen)
    quit_event = threading.Event()

    def kill() -> None:
        mouse.kill()  # First, so injection stops before anything else happens
        quit_event.set()
        log.warning("KILL SWITCH: mouse injection stopped, exiting")

    keys = config.hotkeys
    hotkeys = HotkeyListener(
        {
            keys.kill: kill,
            keys.pause: pipeline.toggle_pause,
            keys.calibrate: pipeline.start_calibration,
            keys.mode: pipeline.toggle_mode,
        }
    )
    taken = hotkeys.start()
    if keys.kill in taken:
        log.error("Kill switch %s is used by another program, so AirTouch will not start. "
                  "Close that program or change hotkeys.kill in config.yaml.", keys.kill)  # fmt: skip
        hotkeys.stop()
        return 1
    for key in taken:
        log.warning("Hotkey %s is used by another program; change it in config.yaml", key)

    view: DebugView | None = None
    failed = False
    try:
        if config.ui.debug_view:
            view = DebugView(config, screen)
        camera.start()
        pipeline.start()
        log.info("Started PAUSED. %s = pause/resume, %s = calibrate, %s = mode, %s = quit",
                 keys.pause, keys.calibrate, keys.mode, keys.kill)  # fmt: skip
        seen = 0
        while not quit_event.is_set():
            if not pipeline.is_alive():
                failed = True
                break
            if view is None:
                quit_event.wait(0.2)
                continue
            seen, snapshot = pipeline.snapshots.get_newer(seen, timeout=0.05)
            if not view.show(snapshot):
                log.info("Debug window closed, exiting")
                break
    except KeyboardInterrupt:
        log.info("Interrupted, exiting")
    finally:
        mouse.kill()
        pipeline.stop()
        camera.stop()
        hotkeys.stop()
        for thread in (pipeline, camera):
            if thread.is_alive():
                thread.join(timeout=3.0)
        if view is not None:
            view.close()
    return 1 if failed else 0


def log_to_file(path: Path) -> None:
    """Also write the log to ``path``, keeping one older file of up to 1 MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=1_000_000, backupCount=1, encoding="utf-8"
    )
    handler.setFormatter(logging.getLogger().handlers[0].formatter)
    logging.getLogger().addHandler(handler)


def main() -> int:
    """Parse the command line and start."""
    parser = argparse.ArgumentParser(description="Control the cursor by pointing at a webcam.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--check-camera", action="store_true",
                        help="list cameras, measure resolution and fps, then exit")  # fmt: skip
    parser.add_argument("--drums", action="store_true", help="play drum pads with your fingers")
    parser.add_argument("--body-drums", action="store_true",
                        help="play a full drum kit with arms and feet, sitting 2-3 m away")  # fmt: skip
    parser.add_argument("--kit", choices=KIT_NAMES, help="drum sounds to start with")
    parser.add_argument("--download-sounds", action="store_true",
                        help="download the free drum recordings once, then exit")  # fmt: skip
    parser.add_argument("--no-debug", action="store_true", help="run without the debug window")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    try:
        config = load_config(args.config)
    except (OSError, ConfigError) as error:
        parser.error(str(error))
    if args.check_camera:
        print(camera_report(config.camera))
        return 0
    if args.download_sounds:
        download_samples(resolve(config.drums.samples_folder))
        return 0
    if config.drums.sound_kit not in KIT_NAMES:
        parser.error(f"drums.sound_kit must be one of {KIT_NAMES}")
    if args.kit:
        config = replace(config, drums=replace(config.drums, sound_kit=args.kit))
    if args.no_debug:
        config = replace(config, ui=replace(config.ui, debug_view=False))
    if config.perf.log_file:
        log_to_file(resolve(config.perf.log_file))
    if args.body_drums:
        return run_drums(config, BodyDrums(config))
    if args.drums:
        return run_drums(config, FingerDrums(config))
    return run(config)


if __name__ == "__main__":
    sys.exit(main())
