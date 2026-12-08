"""Rule-based rewards (r_ex) of the paper's datasets. Set as verl's custom reward function:

    reward.custom_reward_function.path=rl/cair/reward_score.py  reward.custom_reward_function.name=compute_score

Every score is 1.0 (correct) or 0.0 (wrong):
- math (DAPO-Math-17k, MATH, AIME2025) and SuperGPQA: the content of the last \\boxed{} must equal the answer
  (verl's `math_reward`; for SuperGPQA the answer is the option letter);
- Codeforces: the code in the last ```python block must pass all test cases (verl's `prime_code` test runner,
  each solution in an isolated process, see code_exec.py).

Other data sources fall back to verl's default scorers.
"""

from verl.utils.reward_score import default_compute_score, math_reward

BOXED_ANSWER_SOURCES = {
    "math_dapo",  # DAPO-Math-17k
    "DigitalLearningGmbH/MATH-lighteval",
    "lighteval/MATH",
    "HuggingFaceH4/MATH-500",
    "opencompass/AIME2025",
    "HuggingFaceH4/aime_2024",
    "m-a-p/SuperGPQA",
}
CODE_SOURCES = {"codeforces"}


def code_score(solution_str: str, ground_truth) -> float:
    """1.0 if the last ```python block passes all test cases, else 0.0 (same verdict as verl's
    prime_code.compute_score(continuous=False)); each call runs in an isolated process (cair/code_exec.py)."""
    from cair.code_exec import extract_code, run_tests

    return float(run_tests(extract_code(solution_str), ground_truth))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    if data_source in BOXED_ANSWER_SOURCES:
        return float(math_reward.compute_score(solution_str, ground_truth))
    if data_source in CODE_SOURCES:
        return code_score(solution_str, ground_truth)
    res = default_compute_score(data_source, solution_str, ground_truth, extra_info=extra_info, **kwargs)
    return res if isinstance(res, dict) else float(res)
