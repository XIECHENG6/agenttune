"""
Gradio web demo for the AgentTune agent.

Usage:
    python demo/app.py --model_id Qwen/Qwen2.5-3B-Instruct --adapter_path ./output/agent_qwen25_3b
"""

import argparse
import json
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from agent.tools import ToolRegistry, SimulatedToolExecutor
from agent.runtime import AgentRuntime


def load_agent(model_id, adapter_path=None):
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 if torch.cuda.is_available() else False
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map='auto',
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    tool_registry = ToolRegistry()
    return AgentRuntime(model, tokenizer, tool_registry)


def format_steps(result):
    lines = []
    for step in result.steps:
        lines.append(f'**Step {step.step_num}**')
        if step.thought:
            lines.append(f'Thought: {step.thought}')
        if step.action:
            lines.append(f'Action: `{json.dumps(step.action, ensure_ascii=False)}`')
        if step.observation:
            lines.append(f'Observation: `{json.dumps(step.observation, ensure_ascii=False)[:200]}`')
        if step.answer:
            lines.append(f'Answer: {step.answer}')
        lines.append('')
    return '\n'.join(lines)


def create_demo(agent):
    def respond(message, history):
        result = agent.run(message)
        steps_md = format_steps(result)
        answer = result.answer if result.success else f'Error: {result.error}'
        return f'{answer}\n\n---\n**Agent Trace** ({result.total_steps} steps):\n\n{steps_md}'

    tools_info = agent.tools.format_for_prompt()

    demo = gr.ChatInterface(
        fn=respond,
        title='AgentTune Demo',
        description=f'Multi-step agent powered by a fine-tuned small LLM.\n\nAvailable tools:\n```\n{tools_info}\n```',
        examples=[
            "What's the weather in Tokyo? If it's cold, recommend a ramen place.",
            'Look up Apple stock and calculate how much 100 shares would cost.',
            "I'm in Paris. Check the weather, find a French restaurant, and get walking directions from the Eiffel Tower.",
        ],
        retry_btn=None,
        undo_btn=None,
    )
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen2.5-3B-Instruct')
    parser.add_argument('--adapter_path', type=str, default=None)
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args()

    print(f'Loading agent: {args.model_id}')
    agent = load_agent(args.model_id, args.adapter_path)
    demo = create_demo(agent)
    demo.launch(share=args.share)
