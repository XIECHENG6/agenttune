"""
Evaluation script for agent reasoning capabilities.

Metrics:
- Task Success Rate: Did the agent produce a final answer?
- Tool Selection Accuracy: Did it call the expected tools?
- Step Efficiency: How many steps did it take?
- Average tool call accuracy (name + args)

Usage:
    python -m src.evaluation.evaluate --model_id Qwen/Qwen2.5-3B-Instruct --adapter_path ./output/agent_qwen25_3b
"""

import argparse
import json
import torch
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def evaluate_agent(agent_runtime, eval_tasks, verbose=True):
    """
    Run the agent on evaluation tasks and compute metrics.

    Args:
        agent_runtime: An AgentRuntime instance.
        eval_tasks: List of task dicts with "task", "expected_tools", "min_steps", "max_steps".
        verbose: Print progress.

    Returns:
        Dict of aggregate metrics and list of per-task results.
    """
    results = []

    for i, task_def in enumerate(eval_tasks):
        result = agent_runtime.run(task_def["task"])

        # Collect tools that were actually called
        called_tools = []
        for step in result.steps:
            if step.step_type == "action" and step.action:
                called_tools.append(step.action.get("name", ""))

        expected = set(task_def.get("expected_tools", []))
        called = set(called_tools)

        task_result = {
            "task": task_def["task"],
            "success": result.success,
            "answer": result.answer,
            "total_steps": result.total_steps,
            "error": result.error,
            "expected_tools": list(expected),
            "called_tools": called_tools,
            "tool_selection_correct": expected.issubset(called),
            "all_tools_correct": expected == called,
            "steps_in_range": (task_def.get("min_steps", 1) <= result.total_steps <= task_def.get("max_steps", 5)),
        }
        results.append(task_result)

        if verbose and (i + 1) % 5 == 0:
            success_rate = sum(r["success"] for r in results) / len(results)
            print(f"  [{i+1}/{len(eval_tasks)}] Success rate: {success_rate:.1%}")

    # Aggregate metrics
    n = len(results)
    metrics = {
        "Task Success Rate": sum(r["success"] for r in results) / n,
        "Tool Selection Acc": sum(r["tool_selection_correct"] for r in results) / n,
        "Exact Tool Match": sum(r["all_tools_correct"] for r in results) / n,
        "Step Efficiency": sum(r["steps_in_range"] for r in results) / n,
        "Avg Steps": sum(r["total_steps"] for r in results) / n,
    }

    return metrics, results


def print_metrics(metrics, title="Evaluation Results"):
    print("=" * 55)
    print(title)
    print("=" * 55)
    for metric, value in metrics.items():
        if isinstance(value, float) and value <= 1.0 and metric != "Avg Steps":
            bar = "█" * int(value * 30) + "░" * (30 - int(value * 30))
            print(f"  {metric:<22} {bar} {value:.1%}")
        else:
            print(f"  {metric:<22} {value:.2f}")
    print("=" * 55)


def print_comparison(base_metrics, ft_metrics):
    print("=" * 65)
    print("Zero-Shot vs Fine-Tuned Comparison")
    print("=" * 65)
    print(f"  {'Metric':<22} {'Zero-Shot':>12} {'Fine-Tuned':>12} {'Delta':>10}")
    print("-" * 65)
    for metric in ft_metrics:
        bv = base_metrics[metric]
        fv = ft_metrics[metric]
        delta = fv - bv
        arrow = "+" if delta > 0 else ""
        if metric == "Avg Steps":
            print(f"  {metric:<22} {bv:>11.2f} {fv:>11.2f} {arrow}{delta:>9.2f}")
        else:
            print(f"  {metric:<22} {bv:>11.1%} {fv:>11.1%} {arrow}{delta:>9.1%}")
    print("=" * 65)


def load_model_and_evaluate(model_id, adapter_path, eval_tasks, max_seq_length=2048):
    """Load a model (with optional adapter) and run agent evaluation."""
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 if torch.cuda.is_available() else False

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    if adapter_path:
        print(f"Loading adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()

    # Build agent runtime
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from agent.tools import ToolRegistry
    from agent.runtime import AgentRuntime

    tool_registry = ToolRegistry()
    agent = AgentRuntime(model, tokenizer, tool_registry, max_seq_length=max_seq_length)

    print(f"Evaluating on {len(eval_tasks)} tasks...")
    metrics, results = evaluate_agent(agent, eval_tasks)
    return metrics, results, model, tokenizer


def main(args):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.build_dataset import EVAL_TASKS

    tasks = EVAL_TASKS[:args.num_tasks] if args.num_tasks else EVAL_TASKS

    if args.adapter_path:
        metrics, results, _, _ = load_model_and_evaluate(
            args.model_id, args.adapter_path, tasks)
        print_metrics(metrics, f"Fine-Tuned {args.model_id}")
    else:
        metrics, results, _, _ = load_model_and_evaluate(
            args.model_id, None, tasks)
        print_metrics(metrics, f"Zero-Shot {args.model_id}")

    # Print failure details
    failures = [r for r in results if not r["success"]]
    if failures:
        print(f"\nFailures ({len(failures)}/{len(results)}):")
        for r in failures[:5]:
            print(f"  Task: {r['task'][:80]}...")
            print(f"  Error: {r['error']}")
            print(f"  Called: {r['called_tools']}")
            print()

    if args.save_path:
        with open(args.save_path, "w") as f:
            json.dump({"metrics": metrics, "results": results}, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {args.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--num_tasks", type=int, default=None)
    parser.add_argument("--save_path", type=str, default=None)
    args = parser.parse_args()
    main(args)
