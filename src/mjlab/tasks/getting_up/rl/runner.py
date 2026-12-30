import os

import torch
import wandb
from rsl_rl.env.vec_env import VecEnv

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.rl.runner import MjlabOnPolicyRunner


class GettingUpOnPolicyRunner(MjlabOnPolicyRunner):
    """PPO runner for the two getting-up stages."""

    env: RslRlVecEnvWrapper

    def __init__(
        self,
        env: VecEnv,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        registry_name: str | None = None,
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device)
        self.registry_name = registry_name

    def export_policy_to_onnx(
        self, path: str, filename: str = "policy.onnx", verbose: bool = False
    ) -> None:
        os.makedirs(path, exist_ok=True)
        onnx_model = self.alg.get_policy().as_onnx(verbose=verbose)
        onnx_model.to("cpu")
        onnx_model.eval()
        torch.onnx.export(
            onnx_model,
            onnx_model.get_dummy_inputs(),  # type: ignore[operator]
            os.path.join(path, filename),
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=onnx_model.input_names,  # type: ignore[arg-type]
            output_names=onnx_model.output_names,  # type: ignore[arg-type]
            dynamic_axes={},
            dynamo=False,
        )

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        policy_dir, filename, onnx_path = self._get_export_paths(path)
        try:
            self.export_policy_to_onnx(str(policy_dir), filename)
            run_name = "local"
            if self.logger.logger_type in ("wandb", "WandbLogWriter") and wandb.run:
                run_name = wandb.run.name or "local"
            metadata = get_base_metadata(self.env.unwrapped, run_name)
            attach_metadata_to_onnx(str(onnx_path), metadata)
            if (
                self.logger.logger_type in ("wandb", "WandbLogWriter")
                and self.cfg["upload_model"]
            ):
                wandb.save(str(onnx_path), base_path=str(policy_dir))
                if self.registry_name is not None:
                    wandb.run.use_artifact(self.registry_name)  # type: ignore[union-attr]
                    self.registry_name = None
        except Exception as e:
            print(f"[WARN] ONNX export failed (training continues): {e}")
