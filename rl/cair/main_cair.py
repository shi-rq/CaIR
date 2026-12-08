"""Entry point of CaIR training: verl's `main_ppo` (v1 trainer) with the CaIR trainer.

    PYTHONPATH=rl python -m cair.main_cair <hydra overrides>

Config: verl's ppo_trainer.yaml plus the `intrinsic_reward` block (cair/config/cair_trainer.yaml).
"""

from pprint import pprint

import hydra
import ray
from omegaconf import DictConfig, OmegaConf

from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.logging_utils import configure_verl_logging


@ray.remote
class CaIRTaskRunner:
    """verl's TaskRunnerV1, building the CaIR trainer instead of the registered trainer."""

    def run(self, config: DictConfig):
        configure_verl_logging()

        import transfer_queue as tq

        from cair.trainer import CaIRTrainer
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ

        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        tq.init(config.transfer_queue)
        trainer = None
        succeeded = False
        try:
            trainer = CaIRTrainer(config=config)
            trainer.init()
            agent_loop_manager = AgentLoopManagerTQ.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            trainer.fit(agent_loop_manager)
            succeeded = True
        finally:
            try:
                tracking = getattr(trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()


@hydra.main(config_path="config", config_name="cair_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
    assert config.trainer.use_v1 and config.trainer.v1.trainer_mode == "sync", "CaIR runs on verl's v1 sync trainer"
    run_ppo(config, task_runner_class=CaIRTaskRunner)


if __name__ == "__main__":
    main()
