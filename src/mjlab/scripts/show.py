"""Render a short MuJoCo-Warp rollout and play it on the desktop."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import mediapy as media
import mujoco
import mujoco_warp as mjw

MODEL_XML = """
<mujoco>
  <option timestep="0.01666"/> <!-- ~60 hz -->
  <worldbody>
    <light name="top" pos="0 0 1"/>
    <body name="box_and_sphere" euler="0 0 -30">
      <joint name="swing" type="hinge" axis="1 -1 0" pos="-.2 -.2 -.2"/>
      <geom name="red_box" type="box" size=".2 .2 .2" rgba="1 0 0 1"/>
      <geom name="green_sphere" pos="-.2 -.2 -.2" size=".1" rgba="0 1 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""
model_path = Path("/home/kosimo/bin/notes/mjlab/architecture/example/scene.xml")


def render_frames(num_frames: int) -> list:
    """Run the simulation and return RGB frames."""
    host_model = mujoco.MjModel.from_xml_path(str(model_path))
    host_data = mujoco.MjData(host_model)
    warp_model = mjw.put_model(host_model)
    warp_data = mjw.put_data(host_model, host_data)
    mjw.reset_data(warp_model, warp_data)

    frames = []
    # Close the renderer before Python starts tearing down the glfw module.
    with mujoco.Renderer(host_model, height=240, width=320) as renderer:
        for _ in range(num_frames):
            mjw.step(warp_model, warp_data)
            mjw.get_data_into(host_data, host_model, warp_data)
            renderer.update_scene(host_data)
            frames.append(renderer.render())
    return frames


def open_with_default_player(path: Path) -> bool:
    """Open a media file with the desktop's default application."""
    if sys.platform.startswith("linux"):
        opener = shutil.which("xdg-open")
        if opener is None:
            return False
        command = [opener, str(path)]
    elif sys.platform == "darwin":
        command = ["open", str(path)]
    elif sys.platform == "win32":
        import os

        os.startfile(path)  # type: ignore[attr-defined]
        return True
    else:
        return False

    subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/mjlab_show.mp4"),
        help="Path of the generated video.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Playback framerate.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Simulation duration in seconds.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Only write the video; do not launch a desktop player.",
    )
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.duration <= 0:
        parser.error("--duration must be positive")

    frames = render_frames(max(1, round(args.duration * args.fps)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(args.output, frames, fps=args.fps)
    print(f"Wrote {len(frames)} frames to {args.output}")

    if not args.no_open:
        if open_with_default_player(args.output):
            print("Opened the video with the desktop default player.")
        else:
            print(
                "No desktop opener was found; open the video manually at "
                f"{args.output}"
            )


if __name__ == "__main__":
    main()
