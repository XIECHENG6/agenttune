"""
Format agent trajectories into ReAct-style training text for QLoRA fine-tuning.
"""

import json


def format_tools_for_system_prompt(tool_definitions):
    """Format tool definitions into a readable list for the system prompt."""
    lines = []
    for tool in tool_definitions:
        params = tool["parameters"]["properties"]
        required = tool["parameters"].get("required", [])
        param_parts = []
        for name, info in params.items():
            opt = "" if name in required else "?"
            param_parts.append(f"{name}{opt}: {info['type']}")
        lines.append(f"- {tool['name']}({', '.join(param_parts)}): {tool['description']}")
    return "\n".join(lines)


def build_system_prompt(tool_definitions):
    """Build the full system prompt with tool descriptions and instructions."""
    tools_str = format_tools_for_system_prompt(tool_definitions)
    return f"""You are a helpful assistant that solves tasks step by step using available tools.

Available tools:
{tools_str}

Instructions:
- Think step by step about what to do
- To use a tool: Thought: <your reasoning>\\nAction: {{"name": "tool_name", "arguments": {{...}}}}
- After receiving an Observation, continue reasoning
- When you have the final answer: Thought: <your reasoning>\\nAnswer: <your response>
- Be concise and precise in your tool calls"""


def format_trajectory(trajectory, tool_definitions, eos_token=""):
    """
    Convert a trajectory dict into a training text string.

    Args:
        trajectory: Dict with "task" and "steps" fields.
                    Steps have "type" (thought/action/observation/answer) and "content".
        tool_definitions: List of tool definition dicts.
        eos_token: Token to append at the end of the training text.

    Returns:
        Dict with "text" field.
    """
    system_prompt = build_system_prompt(tool_definitions)

    assistant_parts = []
    for step in trajectory["steps"]:
        stype = step["type"]
        content = step["content"]
        if stype == "thought":
            assistant_parts.append(f"Thought: {content}")
        elif stype == "action":
            assistant_parts.append(f"Action: {json.dumps(content, ensure_ascii=False)}")
        elif stype == "observation":
            obs = json.dumps(content, ensure_ascii=False) if isinstance(content, dict) else str(content)
            assistant_parts.append(f"Observation: {obs}")
        elif stype == "answer":
            assistant_parts.append(f"Answer: {content}")

    assistant_text = "\n".join(assistant_parts)

    text = f"""### System:
{system_prompt}

### User:
{trajectory['task']}

### Assistant:
{assistant_text}{eos_token}"""

    return {"text": text}


def parse_react_output(text):
    """Parse a model's ReAct output into structured steps."""
    import re
    steps = []
    pattern = r'(Thought|Action|Observation|Answer):\s*'
    parts = re.split(pattern, text)

    i = 1
    while i < len(parts) - 1:
        marker = parts[i]
        content = parts[i + 1].strip()
        if marker == "Action":
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                pass
        elif marker == "Observation":
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                pass
        steps.append({"type": marker.lower(), "content": content})
        i += 2
    return steps
