"""CaIR on verl's v1 synchronous PPO trainer.

The only change to verl's training step is one extra stage between rollout and the PPO update:

    rollout + rule reward (verl) -> intrinsic reward (CaIR) -> balance -> old log-prob -> advantage -> update (verl)

For each prompt the auxiliary judge compares the rollout's N responses pair by pair, correlation clustering groups
them, and each response gets r_in = (N - |C_p|) / (N - 1) (`intrinsic_reward/intrinsic_reward_worker.py`). The reward
of a correct response becomes r = r_ex * (1 + beta * r_in); wrong responses (r_ex <= 0) keep r_ex.
With beta = 0 the judge still runs, so the intrinsic-reward metrics can be compared with CaIR's.
"""

import logging
import os

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl import DataProto
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.utils.debug import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


class CaIRTrainer(PPOTrainerSync):
    def __init__(self, config):
        super().__init__(config)
        self.intrinsic_reward_worker = None
        if config.intrinsic_reward.enable:
            from cair.intrinsic_reward.intrinsic_reward_worker import IntrinsicRewardWorker

            self.intrinsic_reward_worker = IntrinsicRewardWorker(
                config=config, gpu_ids=config.intrinsic_reward.get("gpu_ids", None)
            )
        self._same_vocab = None

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """verl's PPOTrainer._step_once with the intrinsic reward added after the rollout (step 2b)."""
        # 1. sample batch from replay buffer (sync mode: the rollout of this step; replicas sleep afterwards)
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps,
                partition_id="train",
                batch_size=sample_batch_size,
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        # 2. [OPTIONAL] compute reward score with colocated reward model
        if self.reward_loop_manager.reward_loop_worker_handles is None:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # 2b. CaIR: combine the rule reward with the intrinsic reward
        if self.intrinsic_reward_worker is not None:
            with marked_timer("intrinsic_reward", timing_raw, color="cyan"):
                batch = self._apply_intrinsic_reward(batch, metrics=metrics)

        # 3. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 4. compute old_log_prob
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            batch = self._compute_old_log_prob(batch, metrics=metrics)

        # 5. [OPTIONAL] compute ref_log_prob
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 6. [OPTIONAL] compute critic values
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)

        # 7. compute advantage and return
        with marked_timer("adv", timing_raw, color="brown"):
            batch = self._compute_advantage(batch, metrics=metrics)

        # 8. [OPTIONAL] update critic
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)

        # 9. update actor
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor(batch, metrics=metrics)

        return batch

    def _to_judge_ids(self, ids: list[torch.Tensor]) -> list[torch.Tensor]:
        """Map policy token ids to judge token ids. The worker decodes the ids with the judge's tokenizer, so a
        policy with another vocabulary (e.g. Llama-3 policy, Qwen judge) is first decoded to text with the policy's
        tokenizer and re-encoded with the judge's. Same vocabulary: the ids are passed unchanged."""
        judge_tokenizer = self.intrinsic_reward_worker.tokenizer
        if self._same_vocab is None:
            self._same_vocab = self.tokenizer.get_vocab() == judge_tokenizer.get_vocab()
            logger.info(f"[CaIR] policy and judge share the vocabulary: {self._same_vocab}")
        if self._same_vocab:
            return ids
        texts = self.tokenizer.batch_decode([x.tolist() for x in ids], skip_special_tokens=True)
        encoded = judge_tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [torch.tensor(x, dtype=torch.int64) for x in encoded]

    def _apply_intrinsic_reward(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        n = self.config.actor_rollout_ref.rollout.n
        beta = self.config.intrinsic_reward.beta
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["prompts", "responses", "rm_scores"]
        )
        prompts = list(data["prompts"].unbind())
        responses = list(data["responses"].unbind())
        rm_scores = list(data["rm_scores"].unbind())

        # The worker expects the N responses of a prompt in consecutive rows. Keys are "{uid}_{session}_{index}".
        uids = [key.split("_")[0] for key in batch.keys]
        order = sorted(range(len(uids)), key=lambda i: (uids[i], i))
        sizes = np.unique([uids[i] for i in order], return_counts=True)[1]
        assert (sizes == n).all(), f"intrinsic reward needs {n} responses per prompt, got group sizes {set(sizes)}"

        judge_tokenizer = self.intrinsic_reward_worker.tokenizer
        pad_id = judge_tokenizer.pad_token_id if judge_tokenizer.pad_token_id is not None else judge_tokenizer.eos_token_id
        judge_prompts = self._to_judge_ids([prompts[i] for i in order])
        judge_responses = self._to_judge_ids([responses[i] for i in order])
        response_lengths = torch.tensor([len(x) for x in judge_responses])
        response_width = max(1, int(response_lengths.max()))
        judge_input = DataProto(
            batch=TensorDict(
                {
                    "prompts": torch.nn.utils.rnn.pad_sequence(
                        judge_prompts, batch_first=True, padding_value=pad_id, padding_side="left"
                    ),
                    "responses": torch.nn.utils.rnn.pad_sequence(
                        judge_responses, batch_first=True, padding_value=pad_id
                    ),
                    "response_mask": self._lengths_to_mask(response_lengths, response_width),
                },
                batch_size=len(order),
            )
        )
        output = self.intrinsic_reward_worker.compute_intrinsic_reward(judge_input, beta=beta)
        metrics.update(output.meta_info.get("metrics", {}))

        # beta * r_in sits at the last response token; back to the batch order
        intrinsic = torch.zeros(len(order))
        intrinsic[torch.tensor(order)] = output.batch["intrinsic_reward"].sum(dim=-1).float()

        # r = r_ex * (1 + beta * r_in) for correct responses (r_ex > 0); the rule reward sits at the last token
        extrinsic = torch.stack([s.sum() for s in rm_scores])
        valid = extrinsic > 0
        scale = 1 + intrinsic * valid.float()
        new_scores = torch.nested.as_nested_tensor(
            [s * scale[i] for i, s in enumerate(rm_scores)], layout=torch.jagged
        )
        tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=tu.get_tensordict({"rm_scores": new_scores})
        )

        metrics["intrinsic_reward/valid_mean"] = intrinsic[valid].mean().item() if valid.any() else 0.0
        metrics["intrinsic_reward/valid_ratio"] = valid.float().mean().item()
        return batch
