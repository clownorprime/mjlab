"""Render training state without advancing or resetting the training environment."""

import os
import threading
import time
from typing import Literal, cast

import mujoco
import torch
import viser

from mjlab.tasks.setup.env import SetupEnv
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.base import EnvProtocol
from mjlab.viewer.viser.scene import MjlabViserScene

ViewerMode = Literal["none", "auto", "native", "viser"]


class NativeTrainingViewer(NativeMujocoViewer):
    def setup(self) -> None:
        existing_threads = set(threading.enumerate())
        super().setup()
        self._render_threads = [
            thread
            for thread in threading.enumerate()
            if thread not in existing_threads and "_launch_internal" in thread.name
        ]
        # Native rendering also needs a perturbation structure to draw other
        # environments, even when interactive perturbations are disabled.
        self.pert = mujoco.MjvPerturb()

    def close(self) -> None:
        super().close()
        # launch_passive starts a daemon rendering thread; Handle.close only
        # requests exit. Join before environment teardown and GLFW termination.
        for thread in getattr(self, "_render_threads", []):
            thread.join(timeout=5)

    def _safe_key_callback(self, key: int) -> None:
        # Simulation controls belong to the collector during training.
        pass


class TrainingViewer:
    """A throttled observer; PPO's collector owns every simulation step."""

    def __init__(
        self, env: SetupEnv, mode: ViewerMode, fps: float = 30.0, port: int = 8080
    ):
        self.env = env
        self.interval = 1 / fps
        self.next_frame = 0.0
        self.native: NativeTrainingViewer | None = None
        self.server: viser.ViserServer | None = None
        self.scene: MjlabViserScene | None = None
        if mode == "auto":
            mode = "native" if os.environ.get("DISPLAY") else "viser"
        try:
            if mode == "native":
                self.native = NativeTrainingViewer(
                    cast(EnvProtocol, env),
                    lambda obs: torch.zeros(env.num_envs, 30, device=env.device),
                    frame_rate=fps,
                    enable_perturbations=False,
                )
                self.native.setup()
            elif mode == "viser":
                self.server = viser.ViserServer(port=port)
                sim = env.sim
                self.scene = MjlabViserScene(
                    server=self.server,
                    mj_model=sim.mj_model,
                    num_envs=env.num_envs,
                    sim_model=sim.model,
                    expanded_fields=sim.expanded_fields,
                )
                self.scene.env_idx = env.cfg.viewer.env_idx
                self.server.gui.add_markdown(
                    "Training preview. Simulation advances at training speed."
                )
                self.scene.create_scene_gui()
            self.update()
        except BaseException:
            self.close()
            raise

    def update(self) -> None:
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + self.interval
        if self.native is not None and self.native.is_running():
            self.native.sync_env_to_viewer()
        if self.server is not None and self.scene is not None:
            with self.server.atomic():
                self.scene.update(self.env.sim.data)
            self.server.flush()

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
        if self.server is not None:
            self.server.stop()
