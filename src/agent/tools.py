"""
Tool definitions and simulated implementations for agent training and evaluation.

Tools are defined in a structured format and can be:
1. Simulated (deterministic responses for training data generation & offline eval)
2. Connected to real APIs (for live demos)
"""

import json
import random


TOOL_DEFINITIONS = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}
            },
            "required": ["city"]
        }
    },
    {
        "name": "search_web",
        "description": "Search the web for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The math expression to evaluate"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_stock_price",
        "description": "Get the current stock price for a ticker symbol",
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Stock ticker symbol (e.g., AAPL)"}
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "search_restaurant",
        "description": "Search for restaurants near a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or address"},
                "cuisine": {"type": "string", "description": "Type of cuisine"},
                "price_range": {"type": "string", "enum": ["budget", "moderate", "expensive"], "description": "Price range"}
            },
            "required": ["location", "cuisine"]
        }
    },
    {
        "name": "translate_text",
        "description": "Translate text to another language",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to translate"},
                "target_language": {"type": "string", "description": "Target language"},
                "source_language": {"type": "string", "description": "Source language"}
            },
            "required": ["text", "target_language"]
        }
    },
    {
        "name": "get_news",
        "description": "Get recent news articles on a topic",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "News topic to search for"},
                "count": {"type": "integer", "description": "Number of articles to return"}
            },
            "required": ["topic"]
        }
    },
    {
        "name": "get_directions",
        "description": "Get directions between two locations",
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Starting location"},
                "destination": {"type": "string", "description": "Destination location"},
                "mode": {"type": "string", "enum": ["driving", "walking", "transit"], "description": "Travel mode"}
            },
            "required": ["origin", "destination"]
        }
    },
    {
        "name": "send_email",
        "description": "Send an email to a recipient",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Email body text"}
            },
            "required": ["to", "subject", "body"]
        }
    },
    {
        "name": "set_reminder",
        "description": "Set a reminder for a specific time",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {"type": "string", "description": "When to remind (e.g., '2024-03-15 14:00')"},
                "message": {"type": "string", "description": "Reminder message"}
            },
            "required": ["time", "message"]
        }
    },
]


def format_tools_for_prompt(tools=None):
    """Format tool definitions into a readable string for system prompts."""
    if tools is None:
        tools = TOOL_DEFINITIONS
    lines = []
    for tool in tools:
        params = tool["parameters"]["properties"]
        required = tool["parameters"].get("required", [])
        param_parts = []
        for name, info in params.items():
            opt = "" if name in required else "?"
            param_parts.append(f"{name}{opt}: {info['type']}")
        lines.append(f"- {tool['name']}({', '.join(param_parts)}): {tool['description']}")
    return "\n".join(lines)


class SimulatedToolExecutor:
    """Execute tools with simulated responses for training data generation and eval."""

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def execute(self, name, arguments):
        handler = getattr(self, f"_exec_{name}", None)
        if handler is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return handler(arguments)
        except Exception as e:
            return {"error": str(e)}

    def _exec_get_weather(self, args):
        city = args.get("city", "Unknown")
        unit = args.get("unit", "celsius")
        temp = self.rng.randint(-5, 38)
        if unit == "fahrenheit":
            temp = int(temp * 9 / 5 + 32)
        return {
            "city": city, "temperature": temp, "unit": unit,
            "condition": self.rng.choice(["sunny", "cloudy", "rainy", "partly cloudy", "snowy"]),
            "humidity": self.rng.randint(20, 90),
        }

    def _exec_search_web(self, args):
        q = args.get("query", "")
        return {"results": [
            {"title": f"Result about {q}", "snippet": f"Detailed information about {q}..."},
            {"title": f"{q} - Wikipedia", "snippet": f"Overview of {q}..."},
        ]}

    def _exec_calculator(self, args):
        expr = args.get("expression", "0")
        allowed = set("0123456789.+-*/() ")
        if all(c in allowed for c in expr):
            try:
                return {"expression": expr, "result": round(eval(expr), 4)}
            except Exception:
                pass
        return {"error": f"Cannot evaluate: {expr}"}

    def _exec_get_stock_price(self, args):
        symbol = args.get("symbol", "???").upper()
        price = round(self.rng.uniform(10, 500), 2)
        change = round(self.rng.uniform(-5, 5), 2)
        return {"symbol": symbol, "price": price, "change": change,
                "change_percent": round(change / price * 100, 2), "currency": "USD"}

    def _exec_search_restaurant(self, args):
        loc = args.get("location", "")
        cuisine = args.get("cuisine", "")
        names = {
            "chinese": ["Golden Dragon", "Jade Palace"], "japanese": ["Sakura Sushi", "Tokyo Ramen"],
            "italian": ["La Bella Vita", "Trattoria Roma"], "french": ["Le Petit Cler", "Café de Flore"],
            "ramen": ["Ichiran Ramen", "Ippudo"], "hotpot": ["Haidilao", "Little Sheep"],
            "cafe": ["Blue Bottle Coffee", "The Coffee House"],
        }
        name = self.rng.choice(names.get(cuisine.lower(), [f"Best {cuisine} in {loc}"]))
        return {"name": name, "location": loc, "cuisine": cuisine,
                "rating": round(self.rng.uniform(3.5, 5.0), 1),
                "address": f"{self.rng.randint(1, 999)} Main Street, {loc}"}

    def _exec_translate_text(self, args):
        return {"original": args.get("text", ""), "translated": f"[{args.get('target_language', '')} translation of: {args.get('text', '')}]",
                "source_language": args.get("source_language", "auto"), "target_language": args.get("target_language", "")}

    def _exec_get_news(self, args):
        topic = args.get("topic", "")
        count = min(args.get("count", 3), 5)
        articles = [
            {"title": f"Breaking: New developments in {topic}", "source": "Reuters"},
            {"title": f"{topic}: What experts are saying", "source": "AP News"},
            {"title": f"Analysis: The future of {topic}", "source": "Bloomberg"},
            {"title": f"In-depth: How {topic} is changing the world", "source": "BBC"},
            {"title": f"{topic} update: Latest trends and insights", "source": "CNN"},
        ]
        return {"topic": topic, "articles": articles[:count]}

    def _exec_get_directions(self, args):
        mode = args.get("mode", "driving")
        durations = {"driving": (15, 90), "walking": (30, 180), "transit": (20, 120)}
        lo, hi = durations.get(mode, (15, 90))
        dur = self.rng.randint(lo, hi)
        return {"origin": args.get("origin", ""), "destination": args.get("destination", ""),
                "mode": mode, "duration_minutes": dur, "distance_km": round(dur * 0.8, 1)}

    def _exec_send_email(self, args):
        return {"status": "sent", "to": args.get("to", ""), "subject": args.get("subject", ""),
                "message_id": f"msg_{self.rng.randint(10000, 99999)}"}

    def _exec_set_reminder(self, args):
        return {"status": "set", "time": args.get("time", ""), "message": args.get("message", ""),
                "reminder_id": f"rem_{self.rng.randint(1000, 9999)}"}


class ToolRegistry:
    """Registry that manages tool definitions and execution."""

    def __init__(self, executor=None, tools=None):
        self.executor = executor or SimulatedToolExecutor()
        self.tools = {t["name"]: t for t in (tools or TOOL_DEFINITIONS)}

    def execute(self, name, arguments):
        if name not in self.tools:
            return {"error": f"Unknown tool: {name}"}
        return self.executor.execute(name, arguments)

    def get_definitions(self):
        return list(self.tools.values())

    def list_tools(self):
        return list(self.tools.keys())

    def format_for_prompt(self):
        return format_tools_for_prompt(list(self.tools.values()))
