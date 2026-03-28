"""
ReAct agent runtime — executes multi-step reasoning with tool calls.

The agent follows the ReAct pattern:
  Thought → Action → Observation → Thought → ... → Answer
"""

import json
import re
import torch
from dataclasses import dataclass, field


@dataclass
class AgentStep:
    step_num: int
    thought: str = ""
    action: dict = None
    observation: dict = None
    answer: str = ""
    step_type: str = ""  # "action" or "answer"


@dataclass
class AgentResult:
    success: bool
    answer: str
    steps: list = field(default_factory=list)
    total_steps: int = 0
    error: str = ""


class AgentRuntime:
    """ReAct agent powered by a fine-tuned language model."""

    def __init__(self, model, tokenizer, tool_registry,
                 max_steps=5, max_new_tokens=512, max_seq_length=2048):
        self.model = model
        self.tokenizer = tokenizer
        self.tools = tool_registry
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        self.max_seq_length = max_seq_length

        # Collect stop token ids
        self.eos_ids = [tokenizer.eos_token_id]
        for tok in ["<|im_end|>", "<|endoftext|>"]:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid != tokenizer.unk_token_id and tid not in self.eos_ids:
                self.eos_ids.append(tid)

    def run(self, user_query):
        """Execute the full ReAct loop and return an AgentResult."""
        tool_prompt = self.tools.format_for_prompt()

        system = f"""You are a helpful assistant that solves tasks step by step using available tools.

Available tools:
{tool_prompt}

Instructions:
- Think step by step about what to do
- To use a tool: Thought: <your reasoning>\\nAction: {{"name": "tool_name", "arguments": {{...}}}}
- After receiving an Observation, continue reasoning
- When you have the final answer: Thought: <your reasoning>\\nAnswer: <your response>
- Be concise and precise in your tool calls"""

        context = f"### System:\n{system}\n\n### User:\n{user_query}\n\n### Assistant:\n"

        steps = []
        for step_num in range(self.max_steps):
            generated = self._generate(context)
            parsed = self._parse_output(generated)

            step = AgentStep(step_num=step_num + 1)
            step.thought = parsed.get("thought", "")

            if parsed["type"] == "answer":
                step.step_type = "answer"
                step.answer = parsed["content"]
                steps.append(step)
                return AgentResult(success=True, answer=parsed["content"],
                                   steps=steps, total_steps=step_num + 1)

            elif parsed["type"] == "action":
                step.step_type = "action"
                step.action = parsed["content"]
                tool_name = parsed["content"].get("name", "")
                tool_args = parsed["content"].get("arguments", {})
                observation = self.tools.execute(tool_name, tool_args)
                step.observation = observation
                steps.append(step)

                obs_str = json.dumps(observation, ensure_ascii=False)
                context += f"{generated}\nObservation: {obs_str}\n"

            else:
                steps.append(step)
                return AgentResult(success=False, answer="", steps=steps,
                                   total_steps=step_num + 1,
                                   error=f"Parse failed: {generated[:200]}")

        return AgentResult(success=False, answer="", steps=steps,
                           total_steps=self.max_steps, error="Max steps reached")

    def _generate(self, context):
        inputs = self.tokenizer(
            context, return_tensors="pt", truncation=True,
            max_length=self.max_seq_length,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.eos_ids,
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Truncate at "Observation:" — model should not generate this
        if "Observation:" in text:
            text = text[:text.index("Observation:")].strip()
        return text

    def _parse_output(self, text):
        result = {"type": "unknown", "thought": "", "content": ""}

        thought_match = re.search(r'Thought:\s*(.*?)(?=\nAction:|\nAnswer:|\Z)', text, re.DOTALL)
        if thought_match:
            result["thought"] = thought_match.group(1).strip()

        # Check for Answer first (takes priority if both present)
        answer_match = re.search(r'Answer:\s*(.*)', text, re.DOTALL)
        if answer_match:
            result["type"] = "answer"
            result["content"] = answer_match.group(1).strip()
            return result

        # Check for Action
        action_match = re.search(r'Action:\s*(\{.*)', text, re.DOTALL)
        if action_match:
            action_json = self._extract_json(action_match.group(1))
            if action_json and "name" in action_json:
                result["type"] = "action"
                result["content"] = action_json
                return result

        # Fallback: bare JSON with "name" field
        fallback = self._extract_json(text)
        if fallback and "name" in fallback:
            result["type"] = "action"
            result["content"] = fallback
            return result

        return result

    def _extract_json(self, text):
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        depth = 0
        start = None
        for i, ch in enumerate(text):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        start = None
        return None
