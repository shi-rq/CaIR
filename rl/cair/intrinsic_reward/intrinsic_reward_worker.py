"""
Intrinsic Reward Worker with offline vLLM engine.
This worker computes intrinsic rewards for RL training using a temporary vLLM engine
that is created during compute_intrinsic_reward and released afterwards.
"""

import logging
import os
import random
import pulp
import multiprocessing as mp
import numpy as np
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

# NOTE: We will import torch and vLLM later, AFTER modifying CUDA_VISIBLE_DEVICES
# This is CRITICAL because torch caches CUDA device list on first import
# import torch
# from vllm import SamplingParams
# from vllm import LLM
from omegaconf import DictConfig
from verl.utils.config import omega_conf_to_dataclass

# Note: We do NOT set multiprocessing start method at module level here,
# as it would affect PyTorch DataLoader and other multiprocessing operations.
# Instead, we set it only when creating vLLM engine in _create_engine() method,
# and use VLLM_WORKER_MULTIPROC_METHOD environment variable for vLLM.
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.utils.device import get_device_name, is_cuda_available, is_npu_available

from verl import DataProto
from verl.utils.profiler import simple_timer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Judge generation: one vLLM engine per shard, fed dynamically (cair/vllm_dispatch.py). Each engine takes the next
# task's pairs whenever fewer than WAITING_BUFFER requests wait in it, so it runs at full batch while work is left.
WAITING_BUFFER = 64
# The last units of the queue (the shortest tasks) are sent as single prompts, so all engines finish together.
TAIL_SPLIT_UNITS_PER_SHARD = 2


def _solve_clustering_task_entry(args):
    """
    Worker function for parallel clustering optimization.
    Args:
        args: tuple of (llm_judgments, n)
    """
    llm_judgments, n = args
    
    # Handle single response case
    if n <= 1:
        return {
            'response_to_cluster': {0: 0} if n==1 else {},
            'solver_info': {'solver_error_rate': 0.0, 'solver_missing_rate': 0.0},
            'group_novelty_scores': [1.0] * n,
            'cluster_info_str': f"Single response, novelty=1.0",
            'cluster_info': {'num_clusters': n, 'avg_cluster_size': float(n), 'has_multiple_clusters': 0}
        }

    # Consistency flags
    consistency_flags = IntrinsicRewardWorker.parse_consistency_judgments(llm_judgments)
    
    # Solve clustering
    response_to_cluster, solver_info = IntrinsicRewardWorker._solve_clustering_optimization(consistency_flags, n)
    
    # Compute novelty
    group_novelty_scores = IntrinsicRewardWorker._compute_novelty_scores(response_to_cluster, n)
    
    # Format info
    group_cluster_info_str, cluster_info = IntrinsicRewardWorker._format_cluster_info(response_to_cluster, group_novelty_scores, n)
    
    return {
        'response_to_cluster': response_to_cluster,
        'solver_info': solver_info,
        'group_novelty_scores': group_novelty_scores,
        'cluster_info_str': group_cluster_info_str,
        'cluster_info': cluster_info
    }


class IntrinsicRewardWorker:
    """Standalone worker for computing intrinsic rewards using offline vLLM engine.
    
    This worker creates a temporary vLLM engine during compute_intrinsic_reward
    and releases it afterwards to save GPU memory.
    
    Note: This worker bypasses Ray's GPU management by modifying CUDA_VISIBLE_DEVICES
    before importing vLLM. This allows it to access GPUs even when running in a
    Ray process that was not allocated GPU resources.
    """

    def __init__(self, config: DictConfig, gpu_ids: list[int] = None):
        """Initialize the intrinsic reward worker.
        
        Args:
            config: Configuration dict containing intrinsic_reward settings.
            gpu_ids: List of physical GPU IDs to use. If None, will auto-detect.
                     Example: [0, 1, 2, 3] to use GPUs 0-3
        """
        self.config = config
        self.gpu_ids = gpu_ids
        
        # Get cross-verify mode configuration
        self.cross_verify_mode = self.config.intrinsic_reward.get("cross_verify_mode", "complete")
        
        # Load comparison prompt template (intrinsic_reward.compare_template_path; default: compare_template.txt)
        template_path = self.config.intrinsic_reward.get("compare_template_path") or os.path.join(
            os.path.dirname(__file__), 
            "compare_template.txt"
        )
        with open(template_path, "r", encoding="utf-8") as f:
            self.comparison_template = f.read()
        
        # Initialize tokenizer
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.config import HFModelConfig
        model_config = omega_conf_to_dataclass(self.config.intrinsic_reward.model, dataclass_type=HFModelConfig)
        self.tokenizer = model_config.tokenizer
        
        logger.info(f"IntrinsicRewardWorker initialized with mode={self.cross_verify_mode}")

        # The judge engines are started in fresh processes for each compute_intrinsic_reward call and stopped after it
        self.executor = None
        
        # Config caching for worker processes
        self._cached_model_params = None
    
    def _detect_gpus(self):
        """Detect available GPUs if not provided."""
        if self.gpu_ids is not None:
            return

        # Try to get from config
        try:
            n_gpus_per_node = self.config.trainer.n_gpus_per_node
            nnodes = self.config.trainer.nnodes
            if nnodes > 1:
                logger.warning("Multi-node setup detected. Using only GPUs on current node.")
            self.gpu_ids = list(range(n_gpus_per_node))
            logger.info(f"Using GPU count from config: {self.gpu_ids}")
            return
        except (AttributeError, KeyError):
            pass
            
        # Fallback: all GPUs of the node, counted with nvidia-smi (no CUDA initialisation in this process)
        try:
            import subprocess
            output = subprocess.check_output(["nvidia-smi", "-L"]).decode("utf-8")
            gpu_count = len(output.strip().split("\n"))
            self.gpu_ids = list(range(gpu_count))
            logger.info(f"Auto-detected {gpu_count} GPUs via nvidia-smi")
        except Exception:
            logger.warning("Could not detect GPUs via nvidia-smi, defaulting to [0]")
            self.gpu_ids = [0]

    def _prepare_model_params(self):
        """Prepare model parameters for passing to workers."""
        if self._cached_model_params:
            return self._cached_model_params

        rollout_config = omega_conf_to_dataclass(self.config.intrinsic_reward.rollout, dataclass_type=RolloutConfig)
        model_config = omega_conf_to_dataclass(self.config.intrinsic_reward.model, dataclass_type=HFModelConfig)
        
        self._cached_model_params = {
            'model_path': model_config.local_path,
            'tensor_parallel_size': rollout_config.tensor_model_parallel_size,
            'max_model_len': rollout_config.max_model_len,
            'gpu_memory_utilization': rollout_config.gpu_memory_utilization,
            'trust_remote_code': model_config.trust_remote_code
        }
        return self._cached_model_params

    def _create_engine(self):
        """Setup logic before generation (GPU detection, etc)."""
        if self.gpu_ids is None:
            self._detect_gpus()
        
        self._prepare_model_params()
        
        # Calculate shard distribution
        tp_size = self._cached_model_params['tensor_parallel_size']
        total_gpus = len(self.gpu_ids)
        
        if total_gpus < tp_size:
            raise RuntimeError(f"Not enough GPUs ({total_gpus}) for Tensor Parallel size ({tp_size})")
        
        num_shards = total_gpus // tp_size
        self.shards_config = []
        
        for i in range(num_shards):
            start_idx = i * tp_size
            end_idx = start_idx + tp_size
            shard_gpus = self.gpu_ids[start_idx:end_idx]
            self.shards_config.append(shard_gpus)
            
        print(f"[IntrinsicRewardWorker] Configured {num_shards} vLLM shards with TP={tp_size} each.")
        print(f"[IntrinsicRewardWorker] Shard assignments: {self.shards_config}")
        
    def _release_engine(self):
        """Cleanup."""
        # Since we use ProcessPoolExecutor with fresh processes or manage lifecycle in generate,
        # there isn't a persistent engine to release in this implementation.
        # But we can force garbage collection.
        import gc
        gc.collect()

    def generate_responses(self, prompts: list[str], max_tokens: int=2048, group_ids: list[int] = None) -> list[str]:
        """Generate responses (greedy) on all vLLM shards with dynamic dispatch.

        Prompts with the same group id (the pairs of one task) form one unit and go to the same engine, where they
        share the prefix cache. Units are queued longest first and the shortest ones are split into single prompts,
        so the engines finish at about the same time. Responses are returned in the order of `prompts`.
        """
        from cair.vllm_dispatch import VLLMDispatch

        if not hasattr(self, 'shards_config') or not self.shards_config:
            self._create_engine()
        num_shards = len(self.shards_config)
        if num_shards == 0:
            raise RuntimeError("No GPU shards available for generation")
        if not prompts:
            return []

        # Work units: one per group, longest (total prompt characters) first; the last units are split
        if group_ids is None:
            group_ids = list(range(len(prompts)))
        groups = defaultdict(list)
        for index, (gid, prompt) in enumerate(zip(group_ids, prompts)):
            groups[gid].append((index, prompt, 1, None))
        units = sorted(groups.values(), key=lambda u: sum(len(p[1]) for p in u), reverse=True)
        n_split = min(len(units), TAIL_SPLIT_UNITS_PER_SHARD * num_shards)
        units = units[:len(units) - n_split] + [[item] for unit in units[len(units) - n_split:] for item in unit]

        params = self._cached_model_params
        dispatch = VLLMDispatch(
            units, self.shards_config,
            llm_kwargs=dict(model=params['model_path'], tensor_parallel_size=params['tensor_parallel_size'],
                            trust_remote_code=params['trust_remote_code'],
                            gpu_memory_utilization=params['gpu_memory_utilization'],
                            max_model_len=params['max_model_len'], enable_prefix_caching=True, enforce_eager=True),
            sampling_kwargs=dict(temperature=0.0, max_tokens=max_tokens),
            waiting_buffer=WAITING_BUFFER,
        )
        responses = [None] * len(prompts)
        for index, outputs in dispatch:
            responses[index] = outputs[0]["text"]
        missing = sum(r is None for r in responses)
        if missing:
            raise RuntimeError(f"{missing} of {len(prompts)} prompts got no response")

        # load balance / saturation of the judge engines, logged with the step's metrics
        st = dispatch.stats
        self.last_generation_stats = {f"intrinsic_reward/judge_{k}": st[k] for k in
                                      ("starved_frac", "finish_spread_s", "tail_idle_gpu_s", "mean_running",
                                       "mean_kv_usage", "restarts")}
        print(f"[IntrinsicRewardWorker] dispatch: {len(units)} units over {num_shards} shards, sequences per shard "
              f"{st['sequences_per_engine']}, " + ", ".join(f"{k}={v:.3f}" for k, v in self.last_generation_stats.items()))
        return responses

    def create_comparison_prompt(self, task: str, response_1: str, response_2: str, max_response_len: int=8192) -> str:
        """Create a comparison prompt to judge consistency between two responses.
        
        This function fills in the comparison template (loaded from compare_template.txt)
        with the given task and two responses. The template asks the LLM to analyze
        if both responses follow the same pattern.
        
        Args:
            task: The original task/problem statement
            response_1: The first response to compare
            response_2: The second response to compare
            max_response_len: Maximum token length for each response (default: 2048)
            
        Returns:
            A formatted prompt string ready for LLM judgment
            
        Example:
            >>> task = "Solve: 2 + 2 = ?"
            >>> resp_1 = "Step 1: Add 2 and 2. Result: 4"
            >>> resp_2 = "2 + 2 = 4"
            >>> prompt = worker.create_comparison_prompt(task, resp_1, resp_2)
        """
        # Truncate responses if they exceed max_response_len tokens
        tokenizer = self.tokenizer

        # # Truncate to the last boxed only string
        # def truncate_to_last_boxed(s, offset=10):
        #     """Truncate the string to the end of the last \boxed{...} or \boxed ... expression."""
        #     # Find the last occurrence of \boxed or \fbox
        #     idx_boxed = s.rfind("\\boxed")
        #     idx_fbox = s.rfind("\\fbox")
        #     idx = max(idx_boxed, idx_fbox)
            
        #     if idx == -1:
        #         return s
            
        #     # Check if it's the \boxed space format
        #     if idx == idx_boxed and s.startswith("\\boxed ", idx):
        #         content_after = s[idx + len("\\boxed "):]
        #         dollar_idx = content_after.find("$")
        #         if dollar_idx != -1:
        #             return s[:idx + len("\\boxed ") + dollar_idx + offset]
        #         return s
            
        #     # Brace matching for \boxed{...} or \fbox{...}
        #     start_brace = s.find("{", idx)
        #     if start_brace == -1:
        #         return s
            
        #     depth = 0
        #     for i in range(start_brace, len(s)):
        #         if s[i] == "{":
        #             depth += 1
        #         elif s[i] == "}":
        #             depth -= 1
        #             if depth == 0:
        #                 return s[:i + 1 + offset]
        #     return s

        # response_1 = truncate_to_last_boxed(response_1)
        # response_2 = truncate_to_last_boxed(response_2)

        # Tokenize and truncate response_1
        response_1_tokens = tokenizer.encode(response_1)
        if len(response_1_tokens) > max_response_len:
            response_1_tokens = response_1_tokens[:max_response_len]
            response_1 = tokenizer.decode(response_1_tokens, skip_special_tokens=True)
        
        # Tokenize and truncate response_2
        response_2_tokens = tokenizer.encode(response_2)
        if len(response_2_tokens) > max_response_len:
            response_2_tokens = response_2_tokens[:max_response_len]
            response_2 = tokenizer.decode(response_2_tokens, skip_special_tokens=True)
        
        # Fill the template
        content = (self.comparison_template
                  .replace("<TASK>", task)
                  .replace("<RESPONSE_1>", response_1)
                  .replace("<RESPONSE_2>", response_2))

        # Apply chat template
        messages = [
            {"role": "user", "content": content}
        ]

        messages = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return messages
    
    def generate_missing_judgments(
        self, 
        tasks: list[str], 
        responses_list: list[dict[int, str]], 
        llm_judgments_list: list[dict[tuple[int, int], str]]
    ) -> list[dict[tuple[int, int], str]]:
        """Generate LLM judgments for response pairs across multiple tasks in batch.
        
        This function processes multiple tasks in parallel by generating all comparison
        prompts first, then calling vLLM in batch for faster parallel decoding.
        
        Args:
            tasks: List of task/problem statement texts
            responses_list: List of dictionaries, each mapping response index to response text
                - Each dict: {response_idx: response_text}
            llm_judgments_list: List of dictionaries with response pairs and their judgments
                - Each dict: {(response_idx_1, response_idx_2): judgment_text or None}
                - Empty/None values indicate pairs that need judgment
                
        Returns:
            List of updated llm_judgments dictionaries with all missing judgments filled in
            
        Example:
            >>> task = [
            ...     "Solve: 2 + 2 = ?",
            ...     "Solve: 3 + 3 = ?"
            ... ]
            >>> responses = [
            ...     {
            ...         0: "Step 1: Add. Result: 4",
            ...         1: "2 + 2 = 4",
            ...         2: "The answer is four"
            ...     },
            ...     {
            ...         0: "Step 1: Add 3 and 3. Result: 6",
            ...         1: "3 + 3 = 6",
            ...         2: "The answer is six"
            ...     }
            ... ]
            >>> judgments = [
            ...     {
            ...         (0, 1): "",  # Not yet judged
            ...         (0, 2): None,  # Not yet judged
            ...         (1, 2): "Both give correct answer. [YES]"  # Already judged
            ...     },
            ...     {
            ...         (0, 1): "",  # Not yet judged
            ...         (0, 2): None,  # Not yet judged
            ...         (1, 2): "Both give correct answer. [YES]"  # Already judged
            ...     }
            ... ]
            >>> updated = worker.generate_missing_judgments(task, responses, judgments)
            >>> # updated will have all three pairs filled with judgment texts
        """
        # Collect all prompts that need judgment across all tasks
        all_judgment_prompts = []
        prompt_to_task_pair = []  # Track which (task_idx, pair) each prompt corresponds to
        
        for task_idx, (task, responses, llm_judgments) in enumerate(zip(tasks, responses_list, llm_judgments_list)):
            # Find all pairs that need judgment (empty or None values)
            pairs_to_judge = []
            for pair, judgment in llm_judgments.items():
                if not judgment:  # Catches None, empty string, etc.
                    pairs_to_judge.append(pair)
            
            # Create comparison prompts for all pairs that need judgment
            for idx1, idx2 in pairs_to_judge:
                prompt = self.create_comparison_prompt(
                    task=task,
                    response_1=responses[idx1],
                    response_2=responses[idx2]
                )
                all_judgment_prompts.append(prompt)
                prompt_to_task_pair.append((task_idx, (idx1, idx2)))
        
        # If no missing judgments, return original list
        if not all_judgment_prompts:
            return llm_judgments_list
        
        # Generate all judgments in batch using vLLM (parallel decoding)
        judgment_responses = self.generate_responses(
            all_judgment_prompts, group_ids=[task_idx for task_idx, _ in prompt_to_task_pair]
        )
        
        # Fill in the missing judgments for each task
        for (task_idx, pair), judgment_response in zip(prompt_to_task_pair, judgment_responses):
            llm_judgments_list[task_idx][pair] = judgment_response
        
        return llm_judgments_list
    
    @staticmethod
    def parse_consistency_judgments(llm_judgments: dict[tuple[int, int], str]) -> dict[tuple[int, int], int]:
        """Parse LLM judgments of response consistency and convert to numerical flags.
        
        This function analyzes the LLM's text output to determine if two responses follow
        the same pattern. It looks for [YES] or [NO] markers in the judgment text.
        
        Args:
            llm_judgments: Dictionary mapping response index pairs to LLM judgment strings.
                - Key: (response_idx_1, response_idx_2) - tuple of two response indices
                - Value: LLM's judgment text containing analysis and [YES]/[NO] marker
                
        Returns:
            Dictionary mapping response index pairs to consistency flags:
                - 1: Responses follow the same pattern ([YES] found)
                - 0: Responses follow different patterns ([NO] found)
                - -1: No clear judgment found (neither [YES] nor [NO])
                
        Example:
            >>> judgments = {
            ...     (0, 1): "Both responses solve step-by-step. [YES]",
            ...     (0, 2): "Response 1 uses algebra, Response 2 guesses. [NO]",
            ...     (1, 2): "Unclear reasoning in both."
            ... }
            >>> worker.parse_consistency_judgments(judgments)
            {(0, 1): 1, (0, 2): 0, (1, 2): -1}
        """
        consistency_flags = {}
        
        for pair, judgment_text in llm_judgments.items():
            # Look for [YES] or [NO] markers in the judgment text
            if "[YES]" in judgment_text or "{YES}" in judgment_text:
                consistency_flags[pair] = 1
            elif "[NO]" in judgment_text or "{NO}" in judgment_text:
                consistency_flags[pair] = 0
            else:
                # No clear judgment found
                consistency_flags[pair] = -1
        
        return consistency_flags

    def compute_intrinsic_reward(self, data: DataProto, beta: float = None) -> DataProto:
        """Compute intrinsic reward based on response diversity evaluation.
        
        This method evaluates diversity between different responses to the same prompt
        by using LLM-based comparison judgments. Higher diversity leads to higher intrinsic rewards.
        
        Args:
            data: DataProto containing:
                - prompts: Input prompt token IDs (batch_size, prompt_length)
                - responses: Generated response token IDs (batch_size, response_length)
            beta: Optional override for the beta coefficient. If None, uses value from config.
                
        Returns:
            DataProto: The same data object with added field:
                - intrinsic_reward: Intrinsic reward scores (batch_size, response_length)
        """
        # Import torch here (should be safe after _create_engine was called)
        import torch
        
        batch_size = data.batch.batch_size[0]
        response_length = data.batch["responses"].size(1)
        device = data.batch["responses"].device
        
        # Get beta coefficient
        if beta is None:
            beta = self.config.intrinsic_reward.get("beta", 0.3)
        
        # Use the tokenizer initialized in __init__
        tokenizer = self.tokenizer
        
        # Initialize timing dictionary for performance tracking
        timing = {}
        
        # Ensure engine is configured
        # Note: We don't "create" an engine object anymore, but we ensure config is ready
        self._create_engine()
        
        try:
            # Get rollout.n from config to understand the data structure
            rollout_n = self.config.actor_rollout_ref.rollout.n
            
            # batch_size is actually (original_batch_size * rollout.n)
            # We need to group by original prompts
            original_batch_size = batch_size // rollout_n
            
            print(f"Intrinsic reward computation: batch_size={batch_size}, rollout_n={rollout_n}, "
                  f"original_batch_size={original_batch_size}")
            
            # Ensure response_mask exists (needed for finding EOS positions)
            if "response_mask" not in data.batch:
                # Compute response_mask if not already present
                # response_mask marks valid tokens in the response (1 for valid, 0 for padding after EOS)
                attention_mask = data.batch["attention_mask"]
                response_length_batch = data.batch["responses"].shape[-1]
                data.batch["response_mask"] = attention_mask[:, -response_length_batch:]
            
            # Initialize intrinsic rewards tensor
            intrinsic_rewards = torch.zeros(batch_size, response_length, dtype=torch.float32, device=device)
            
            # Collect all groups first for batch processing
            all_tasks = []
            all_responses_list = []
            all_llm_judgments_list = []
            group_info = []  # Store (start_idx, n) for each group
            
            for group_idx in range(original_batch_size):
                # Get indices for this prompt group
                start_idx = group_idx * rollout_n
                end_idx = start_idx + rollout_n
                
                # Decode prompts and responses for this group
                group_prompts = []
                group_responses = []
                
                for i in range(start_idx, end_idx):
                    prompt_text = tokenizer.decode(data.batch["prompts"][i], skip_special_tokens=True)
                    response_text = tokenizer.decode(data.batch["responses"][i], skip_special_tokens=True)
                    group_prompts.append(prompt_text)
                    group_responses.append(response_text)
                
                # Verify all prompts in the group are the same
                base_prompt = group_prompts[0]
                if not all(prompt == base_prompt for prompt in group_prompts):
                    print(f"Warning: Not all prompts in group {group_idx} are identical!")
                
                n = len(group_responses)
                task = group_prompts[0]  # Use the first prompt as the task description
                # Verify all prompts in the same group are identical
                assert all(prompt == task for prompt in group_prompts), f"All prompts in the same group must be identical! Got {len(set(group_prompts))} different prompts."
                
                # Prepare data for batch processing
                all_tasks.append(task)
                response_dict = {i: group_responses[i] for i in range(n)}
                all_responses_list.append(response_dict)
                
                # Generate response pairs based on cross-verify mode
                llm_judgments = self._get_response_pairs_for_mode(n, self.cross_verify_mode)
                all_llm_judgments_list.append(llm_judgments)
                
                group_info.append((start_idx, n))
            
            # Batch generate all LLM judgments with timing
            with simple_timer("generate_missing_judgments", timing):
                all_llm_judgments_list = self.generate_missing_judgments(
                    all_tasks, all_responses_list, all_llm_judgments_list
                )
            
            # Process each group's results and collect solver and cluster metrics
            all_solver_error_rates = []
            all_solver_missing_rates = []
            all_num_clusters = []
            all_avg_cluster_sizes = []
            all_has_multiple_clusters = []
            
            # Track solver timing and collect assigned rewards for statistics
            all_assigned_rewards = []  # List to store all actually assigned reward values (multiplied by beta)
            all_novelty_scores = []  # List to store novelty scores (before multiplying by beta) for metrics
            
            with simple_timer("solve_clustering", timing):
                # Prepare parallel tasks
                solve_tasks = []
                for (start_idx, n), llm_judgments in zip(group_info, all_llm_judgments_list):
                    solve_tasks.append((llm_judgments, n))
                
                # Determine number of workers
                try:
                    import os as _os
                    if hasattr(_os, 'sched_getaffinity'):
                        num_cpus = len(_os.sched_getaffinity(0))
                    else:
                        num_cpus = _os.cpu_count() or 1
                except Exception:
                    num_cpus = 1
                
                # Using a heuristic: 1 worker per 2-4 tasks if tasks are small, but here tasks are heavy (ILP)
                # So we want to utilize all available CPUs
                max_workers = min(num_cpus, len(solve_tasks))
                if max_workers < 1: max_workers = 1
                
                # logger.info(f"Solving clustering optimization with {max_workers} workers for {len(solve_tasks)} tasks")

                # Run parallel execution
                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    results = list(executor.map(_solve_clustering_task_entry, solve_tasks))
                
                # Process results
                for group_idx, (result, (start_idx, n)) in enumerate(zip(results, group_info)):
                    response_to_cluster = result['response_to_cluster']
                    solver_info = result['solver_info']
                    group_novelty_scores = result['group_novelty_scores']
                    group_cluster_info_str = result['cluster_info_str']
                    cluster_info = result['cluster_info']

                    # Collect solver metrics
                    all_solver_error_rates.append(solver_info['solver_error_rate'])
                    all_solver_missing_rates.append(solver_info['solver_missing_rate'])
                
                    # Collect cluster metrics
                    all_num_clusters.append(cluster_info['num_clusters'])
                    all_avg_cluster_sizes.append(cluster_info['avg_cluster_size'])
                    all_has_multiple_clusters.append(cluster_info['has_multiple_clusters'])
                    
                    # Print cluster information for this group
                    if group_idx < 10:
                        print(f"Group {group_idx}: {group_cluster_info_str}")
                    
                    # Assign novelty scores to intrinsic rewards at EOS positions only
                    # Following the same pattern as extrinsic rewards (only at last valid token)
                    for i, novelty_score in enumerate(group_novelty_scores):
                        actual_idx = start_idx + i

                        # Get the position of the last valid token (EOS) for this response
                        response_mask = data.batch["response_mask"][actual_idx]
                        # Find the last True position in the response_mask
                        # We flip the mask and find the first True, then calculate the actual position
                        flipped_mask = response_mask.flip(dims=[0])
                        indices_in_flipped = torch.argmax(flipped_mask.long(), dim=0)
                        last_valid_idx = response_mask.shape[0] - 1 - indices_in_flipped
                        
                        # Only assign intrinsic reward at the last valid token position
                        # Final intrinsic reward = beta * novelty_score
                        final_reward = beta * novelty_score
                        intrinsic_rewards[actual_idx, last_valid_idx] = final_reward
                        
                        # Collect the assigned reward for statistics (multiplied by beta)
                        all_assigned_rewards.append(final_reward)
                        # Collect novelty score (before multiplying by beta) for metrics
                        all_novelty_scores.append(novelty_score)
            
            data.batch["intrinsic_reward"] = intrinsic_rewards
            
            # Compute statistics from novelty scores (before multiplying by beta) for metrics
            if all_novelty_scores:
                reward_mean = sum(all_novelty_scores) / len(all_novelty_scores)
                reward_max = max(all_novelty_scores)
                reward_min = min(all_novelty_scores)
            else:
                reward_mean = 0.0
                reward_max = 0.0
                reward_min = 0.0
            
            # Compute average solver metrics
            avg_solver_error_rate = sum(all_solver_error_rates) / len(all_solver_error_rates) if all_solver_error_rates else 0.0
            avg_solver_missing_rate = sum(all_solver_missing_rates) / len(all_solver_missing_rates) if all_solver_missing_rates else 0.0
            
            # Compute average cluster metrics
            avg_num_clusters = sum(all_num_clusters) / len(all_num_clusters) if all_num_clusters else 0.0
            avg_cluster_size = sum(all_avg_cluster_sizes) / len(all_avg_cluster_sizes) if all_avg_cluster_sizes else 0.0
            num_groups_with_multiple_clusters = sum(all_has_multiple_clusters)
            
            # Create metrics dictionary for logging
            # Store in meta_info["metrics"] so it gets properly merged by DataProto.concat
            # Following the same pattern as actor/critic workers
            
            # Calculate nonzero ratio: novelty scores vs total responses
            # nonzero_ratio: number of novelty scores > 0 divided by total assignments
            total_responses = len(all_novelty_scores)
            nonzero_ratio = (np.count_nonzero(np.array(all_novelty_scores) > 0) / total_responses) if total_responses > 0 else 0.0
            
            intrinsic_metrics = {
                "intrinsic_reward/failed": 0.0,
                "intrinsic_reward/mean": reward_mean,
                "intrinsic_reward/max": reward_max,
                "intrinsic_reward/min": reward_min,
                "intrinsic_reward/nonzero_ratio": nonzero_ratio,
                "intrinsic_reward/beta": beta,
                "intrinsic_reward/num_groups": original_batch_size,
                "intrinsic_reward/solver_error_rate": avg_solver_error_rate,
                "intrinsic_reward/solver_missing_rate": avg_solver_missing_rate,
                "intrinsic_reward/avg_num_clusters": avg_num_clusters,
                "intrinsic_reward/avg_cluster_size": avg_cluster_size,
                "intrinsic_reward/groups_with_multiple_clusters": num_groups_with_multiple_clusters,
                "intrinsic_reward/groups_with_multiple_clusters_ratio": num_groups_with_multiple_clusters / len(all_num_clusters) if all_num_clusters else 0.0,
            }

            # load balance / saturation of the judge engines (see generate_responses)
            intrinsic_metrics.update(getattr(self, "last_generation_stats", {}))

            # Add timing metrics if available (following the timing_s/ convention)
            if timing:
                intrinsic_metrics["timing_s/intrinsic_reward_create_engine"] = timing.get('create_engine', 0)
                intrinsic_metrics["timing_s/intrinsic_reward_generate_judgments"] = timing.get('generate_missing_judgments', 0)
                intrinsic_metrics["timing_s/intrinsic_reward_solve_clustering"] = timing.get('solve_clustering', 0)
                intrinsic_metrics["timing_s/intrinsic_reward_release_engine"] = timing.get('release_engine', 0)
            
            # Store metrics in meta_info["metrics"] so it gets properly merged by DataProto.concat
            # This follows the same pattern as actor/critic workers
            if "metrics" not in data.meta_info:
                data.meta_info["metrics"] = intrinsic_metrics
            else:
                # Merge with existing metrics if any
                data.meta_info["metrics"].update(intrinsic_metrics)
            
            # Print summary for debugging
            timing_str = ""
            if timing:
                timing_str = (f", create_engine={timing.get('create_engine', 0):.2f}s, "
                             f"generate_judgments={timing.get('generate_missing_judgments', 0):.2f}s, "
                             f"solve_clustering={timing.get('solve_clustering', 0):.2f}s, "
                             f"release_engine={timing.get('release_engine', 0):.2f}s")
            print(f"Computed intrinsic rewards: mean={reward_mean:.4f}, "
                  f"max={reward_max:.4f}, min={reward_min:.4f}, "
                  f"beta={beta}, mode={self.cross_verify_mode}, "
                  f"processed {original_batch_size} prompt groups{timing_str}")
            print(f"Solver metrics: avg_error_rate={100 * avg_solver_error_rate:.2f}%, "
                  f"avg_missing_rate={100 * avg_solver_missing_rate:.2f}%")
            print(f"Cluster metrics: avg_num_clusters={avg_num_clusters:.2f}, "
                  f"avg_cluster_size={avg_cluster_size:.2f}, "
                  f"groups_with_multiple_clusters={num_groups_with_multiple_clusters}/{len(all_num_clusters)}")
            
        except Exception as e:
            # By default a failed step stops training: otherwise CaIR would silently train as if beta were 0.
            # With intrinsic_reward.fail_on_error=false the step gets 0 intrinsic reward and intrinsic_reward/failed=1.
            if self.config.intrinsic_reward.get("fail_on_error", True):
                raise
            print(f"!!!!!!! Error computing intrinsic reward: {e}, adding 0 intrinsic reward !!!!!!!")
            import traceback
            traceback.print_exc()
            data.batch["intrinsic_reward"] = torch.zeros(
                batch_size, response_length, dtype=torch.float32, device=device
            )
            data.meta_info.setdefault("metrics", {})["intrinsic_reward/failed"] = 1.0
        finally:
            # Always release the engine to free GPU memory
            with simple_timer("release_engine", timing):
                self._release_engine()
        
        return data
    
    def _get_response_pairs_for_cycle_mode(self, n: int) -> dict:
        """Generate response index pairs for cycle mode.
        
        Args:
            n: Number of responses
            
        Returns:
            Dict with pair tuples as keys and None as values
        """
        return {(i, (i+1) % n): None for i in range(n)}
    
    def _get_response_pairs_for_random_mode(self, n: int, k: int) -> dict:
        """Generate response index pairs for random mode.
        
        Each response is compared with k others drawn at random, so a group needs at most k*N
        judgments instead of N(N-1)/2. A pair drawn from both sides is judged once.
        Pairs that are not judged count as missing (-1) in the clustering.
        
        Args:
            n: Number of responses
            k: Number of random partners per response
            
        Returns:
            Dict with pair tuples as keys and None as values
        """
        pairs = set()
        for i in range(n):
            others = [j for j in range(n) if j != i]
            for j in random.sample(others, min(k, len(others))):
                pairs.add((min(i, j), max(i, j)))
        return {pair: None for pair in sorted(pairs)}
    
    def _get_response_pairs_for_complete_mode(self, n: int) -> dict:
        """Generate response index pairs for complete mode.
        
        Args:
            n: Number of responses
            
        Returns:
            Dict with pair tuples as keys and None as values
        """
        return {(i, j): None for i in range(n) for j in range(i+1, n)}
    
    def _get_response_pairs_for_mode(self, n: int, mode: str) -> dict:
        """Generate response index pairs based on cross-verify mode.
        
        Args:
            n: Number of responses
            mode: Cross-verify mode ("complete", "cycle" (alias "chain"), "random")
            
        Returns:
            Dict with pair tuples as keys and None as values (for generate_missing_judgments)
        """
        if mode in ("cycle", "chain"):
            return self._get_response_pairs_for_cycle_mode(n)
        elif mode == "random":
            k = self.config.intrinsic_reward.get("num_random_pairs", 2)
            return self._get_response_pairs_for_random_mode(n, k)
        elif mode == "complete":
            return self._get_response_pairs_for_complete_mode(n)
        else:
            logger.warning(f"Unknown cross_verify_mode: {mode}, using complete")
            return self._get_response_pairs_for_complete_mode(n)
    
    @staticmethod
    def _solve_clustering_optimization(consistency_flags: dict, n: int) -> dict:
        """Solve clustering optimization problem to group responses into clusters.
        
        This implements the integer programming formulation:
        min Σ w_ij |x_ij - y_ij|
        s.t. x_ii = 1, x_ij = x_ji, x_ij + x_jk - x_ik ≤ 1 ∀i,j,k
        
        Where:
        - y_ij is the LLM consistency judgment (0, 1, or -1)
        - x_ij indicates if responses i,j are in the same cluster
        - w_ij is the weight (1 if y_ij ∈ {0,1}, 0 if y_ij = -1)
        
        Args:
            consistency_flags: Dict mapping (i,j) pairs to consistency values (0, 1, or -1)
            n: Number of responses
            
        Returns:
            Dict with keys:
            - 'response_to_cluster': Dict mapping response index -> cluster id
            - 'error_rate': float, fraction of mismatches among y != -1
            - 'missing_rate': float, fraction of pairs with y == -1
        """
        # 1) Build the integer program
        prob = pulp.LpProblem("corr_clustering", pulp.LpMinimize)
        
        # 2) Create binary vars x[i,j] for i<j
        x = {}
        for i in range(n):
            for j in range(i+1, n):
                x[(i,j)] = pulp.LpVariable(f"x_{i}_{j}", cat="Binary")
        
        # 3) Objective: sum_{i<j} w_ij * |x_ij - y_ij|
        obj_terms = []
        for i in range(n):
            for j in range(i+1, n):
                y = consistency_flags.get((i,j),
                    consistency_flags.get((j,i), -1))
                w = 0 if y == -1 else 1
                if w == 0:
                    continue
                if y == 1:
                    obj_terms.append(1 - x[(i,j)])
                else:  # y == 0
                    obj_terms.append(x[(i,j)])
        prob += pulp.lpSum(obj_terms)
        
        # 4) Triangle constraints to enforce equivalence relation
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    x_ij = x[(i,j)]
                    x_ik = x[(i,k)]
                    x_jk = x[(j,k)]
                    prob += x_ij + x_jk - x_ik <= 1
                    prob += x_ij + x_ik - x_jk <= 1
                    prob += x_ik + x_jk - x_ij <= 1
        
        # 5) Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        if pulp.LpStatus[prob.status] != 'Optimal':
            raise RuntimeError("Clustering IP did not converge to optimal")
        
        # 6) Extract clusters via union-find
        parent = list(range(n))
        def find(u):
            if parent[u] != u:
                parent[u] = find(parent[u])
            return parent[u]
        def union(u, v):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru
        
        for (i,j), var in x.items():
            if var.value() > 0.5:
                union(i, j)
        
        clusters = defaultdict(list)
        for i in range(n):
            clusters[find(i)].append(i)
        
        # 7) Assign any missing node to the largest cluster (should not happen)
        assigned = set().union(*clusters.values())
        if len(assigned) < n:
            root_max = max(clusters, key=lambda r: len(clusters[r]))
            for i in range(n):
                if i not in assigned:
                    clusters[root_max].append(i)
        
        # 8) Build response_to_cluster mapping
        response_to_cluster = {}
        for cid, root in enumerate(clusters):
            for i in clusters[root]:
                response_to_cluster[i] = cid
        
        # 9) Compute metrics
        total_pairs = n * (n - 1) // 2
        missing_count = 0
        non_missing_count = 0
        mismatch_count = 0
        for i in range(n):
            for j in range(i+1, n):
                y = consistency_flags.get((i,j),
                    consistency_flags.get((j,i), -1))
                if y == -1:
                    missing_count += 1
                else:
                    non_missing_count += 1
                    pred = 1 if find(i) == find(j) else 0
                    if pred != y:
                        mismatch_count += 1
        
        error_rate = (mismatch_count / non_missing_count) if non_missing_count > 0 else 0.0
        missing_rate = missing_count / total_pairs if total_pairs > 0 else 0.0
        
        solver_info = {
            'solver_error_rate': error_rate,
            'solver_missing_rate': missing_rate
        }

        return response_to_cluster, solver_info
    
    @staticmethod
    def _compute_novelty_scores(response_to_cluster: dict, n: int) -> list[float]:
        """Compute novelty scores based on cluster sizes.
        
        For response r_i in cluster C_p:
        novelty(r_i) = (N - |C_p|) / (N - 1)
        
        Args:
            response_to_cluster: Dict mapping response index to cluster id
            n: Total number of responses
            
        Returns:
            List of novelty scores for each response
        """
        # Count cluster sizes
        cluster_sizes = {}
        for resp_idx, cluster_id in response_to_cluster.items():
            cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1
        
        # Compute novelty scores
        novelty_scores = []
        for i in range(n):
            cluster_id = response_to_cluster[i]
            cluster_size = cluster_sizes[cluster_id]
            
            if n == 1:
                novelty_score = 1.0
            else:
                # novelty = (N - |C_p|) / (N - 1)
                novelty_score = (n - cluster_size) / (n - 1)
            
            novelty_scores.append(novelty_score)
        
        return novelty_scores
    
    @staticmethod
    def _format_cluster_info(response_to_cluster: dict, novelty_scores: list[float], n: int) -> tuple:
        """Format cluster information into a readable string and compute cluster statistics.
        
        Args:
            response_to_cluster: Dict mapping response index to cluster id
            novelty_scores: List of novelty scores for each response
            n: Total number of responses
            
        Returns:
            Tuple of (formatted_string, cluster_info_dict)
            cluster_info_dict contains:
                - num_clusters: number of clusters
                - avg_cluster_size: average cluster size
                - has_multiple_clusters: 1 if num_clusters > 1, else 0
        """
        # Count cluster sizes and members
        cluster_to_responses = {}
        for resp_idx, cluster_id in response_to_cluster.items():
            if cluster_id not in cluster_to_responses:
                cluster_to_responses[cluster_id] = []
            cluster_to_responses[cluster_id].append(resp_idx)
        
        # Calculate cluster statistics
        num_clusters = len(cluster_to_responses)
        cluster_sizes = [len(members) for members in cluster_to_responses.values()]
        avg_cluster_size = sum(cluster_sizes) / num_clusters if num_clusters > 0 else 0.0
        has_multiple_clusters = 1 if num_clusters > 1 else 0
        
        # Sort clusters by size (largest first)
        sorted_clusters = sorted(cluster_to_responses.items(), key=lambda x: len(x[1]), reverse=True)
        
        cluster_info_parts = []
        cluster_info_parts.append(f"{num_clusters} clusters from {n} responses")
        
        for cluster_id, members in sorted_clusters:
            size = len(members)
            # Get novelty score (should be same for all members in cluster)
            novelty = novelty_scores[members[0]]
            members_str = ",".join(map(str, members))
            cluster_info_parts.append(f"Cluster{cluster_id}[{size}]: responses({members_str}) novelty={novelty:.3f}")
        
        cluster_info_dict = {
            'num_clusters': num_clusters,
            'avg_cluster_size': avg_cluster_size,
            'has_multiple_clusters': has_multiple_clusters,
        }
        
        return " | ".join(cluster_info_parts), cluster_info_dict


def compute_format_reward(data: DataProto, tokenizer, reward_value: float = 0.1) -> DataProto:
    """Compute format reward based on presence of exactly one <think> ... </think> block.
    
    Args:
        data: DataProto containing:
            - responses: Generated response token IDs (batch_size, response_length)
        tokenizer: Tokenizer for decoding responses
        reward_value: Reward value to assign for correct format
            
    Returns:
        DataProto: The same data object with added field:
            - format_reward: Format reward scores (batch_size, response_length)
    """
    import torch
    batch_size = data.batch.batch_size[0]
    responses = data.batch["responses"]
    response_length = responses.size(1)
    device = responses.device
    
    # Decode responses
    responses_str = tokenizer.batch_decode(responses, skip_special_tokens=True)
    
    # Initialize format rewards tensor (token-level)
    format_rewards = torch.zeros(batch_size, response_length, dtype=torch.float32, device=device)
    
    # Ensure response_mask exists to find the last token
    if "response_mask" not in data.batch:
        attention_mask = data.batch["attention_mask"]
        data.batch["response_mask"] = attention_mask[:, -response_length:]
    
    response_mask = data.batch["response_mask"]
    last_token_indices = (response_mask.sum(dim=-1) - 1).to(torch.long)
    
    for i, response_str in enumerate(responses_str):
        # Check format: exactly one <think> and one </think>, in correct order
        if response_str.count('<think>') == 1 and response_str.count('</think>') == 1:
            if response_str.find('<think>') < response_str.find('</think>'):
                # Assign reward to the last token of the response
                format_rewards[i, last_token_indices[i]] = reward_value
    
    data.batch["format_reward"] = format_rewards

    # Add metrics
    format_rewards_np = format_rewards.sum(dim=-1).cpu().numpy()
    nonzero_ratio = np.count_nonzero(format_rewards_np > 0) / batch_size if batch_size > 0 else 0.0
    
    format_metrics = {
        "format_reward/mean": np.mean(format_rewards_np),
        "format_reward/nonzero_ratio": nonzero_ratio,
    }
    
    if "metrics" not in data.meta_info:
        data.meta_info["metrics"] = format_metrics
    else:
        data.meta_info["metrics"].update(format_metrics)

    return data