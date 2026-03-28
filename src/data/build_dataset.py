"""
Build training datasets for agent fine-tuning.
Contains seed trajectories and dataset construction utilities.
"""

import json
import random
from datasets import Dataset


# ======================================================================
# Seed Trajectories — hand-crafted multi-step agent examples
# These define the training format and serve as initial training data.
# For production training, generate more data using generate_trajectories().
# ======================================================================

SEED_TRAJECTORIES = [
    # ---- 2-step tasks ----
    {
        "task": "What's the weather in Tokyo? If it's below 15°C, recommend a ramen restaurant nearby.",
        "tools_used": ["get_weather", "search_restaurant"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I need to check the weather in Tokyo first."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Tokyo", "temperature": 8, "unit": "celsius", "condition": "cloudy", "humidity": 65}},
            {"type": "thought", "content": "It's 8°C, below 15°C. I should recommend a ramen restaurant."},
            {"type": "action", "content": {"name": "search_restaurant", "arguments": {"location": "Tokyo", "cuisine": "ramen"}}},
            {"type": "observation", "content": {"name": "Ichiran Ramen", "location": "Tokyo", "cuisine": "ramen", "rating": 4.6, "address": "1-22-7 Jinnan, Shibuya"}},
            {"type": "thought", "content": "I have the weather and restaurant info."},
            {"type": "answer", "content": "Tokyo is currently 8°C and cloudy. Since it's quite cold, I recommend Ichiran Ramen in Shibuya (rated 4.6) — perfect for warming up!"},
        ],
    },
    {
        "task": "How much is Apple stock right now? Calculate how much 50 shares would cost.",
        "tools_used": ["get_stock_price", "calculator"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I'll look up Apple's current stock price first."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "AAPL"}}},
            {"type": "observation", "content": {"symbol": "AAPL", "price": 178.52, "change": 2.35, "change_percent": 1.33, "currency": "USD"}},
            {"type": "thought", "content": "Apple is at $178.52. Now I need to calculate 50 × $178.52."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "50 * 178.52"}}},
            {"type": "observation", "content": {"expression": "50 * 178.52", "result": 8926.0}},
            {"type": "thought", "content": "I have the total cost."},
            {"type": "answer", "content": "Apple (AAPL) is at $178.52, up 1.33% today. 50 shares would cost $8,926.00."},
        ],
    },
    {
        "task": "Search for recent AI news and translate the top headline to Chinese.",
        "tools_used": ["get_news", "translate_text"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "Let me search for recent AI news first."},
            {"type": "action", "content": {"name": "get_news", "arguments": {"topic": "artificial intelligence", "count": 3}}},
            {"type": "observation", "content": {"topic": "artificial intelligence", "articles": [{"title": "OpenAI Announces GPT-5 with Advanced Reasoning", "source": "Reuters"}, {"title": "AI Agents Transform Enterprise Workflows", "source": "Bloomberg"}]}},
            {"type": "thought", "content": "The top headline is about GPT-5. I'll translate it to Chinese."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "OpenAI Announces GPT-5 with Advanced Reasoning", "target_language": "Chinese"}}},
            {"type": "observation", "content": {"original": "OpenAI Announces GPT-5 with Advanced Reasoning", "translated": "OpenAI发布具有高级推理能力的GPT-5", "target_language": "Chinese"}},
            {"type": "thought", "content": "I have the news and translation."},
            {"type": "answer", "content": "Top AI news: \"OpenAI Announces GPT-5 with Advanced Reasoning\" (Reuters)\n\nChinese translation: OpenAI发布具有高级推理能力的GPT-5"},
        ],
    },
    {
        "task": "I need to get from Times Square to JFK Airport by taxi. How long will it take? Also check the weather — should I bring an umbrella?",
        "tools_used": ["get_directions", "get_weather"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I need to check directions and weather. Let me get directions first."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Times Square, New York", "destination": "JFK Airport, New York", "mode": "driving"}}},
            {"type": "observation", "content": {"origin": "Times Square, New York", "destination": "JFK Airport, New York", "mode": "driving", "duration_minutes": 55, "distance_km": 28.5}},
            {"type": "thought", "content": "About 55 minutes by taxi. Now let me check the weather."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "New York"}}},
            {"type": "observation", "content": {"city": "New York", "temperature": 12, "unit": "celsius", "condition": "rainy", "humidity": 85}},
            {"type": "thought", "content": "It's rainy — they should bring an umbrella."},
            {"type": "answer", "content": "The taxi ride from Times Square to JFK takes about 55 minutes (28.5 km). And yes, bring an umbrella — it's rainy in New York at 12°C with 85% humidity."},
        ],
    },
    {
        "task": "Send an email to bob@company.com about tomorrow's meeting, and set a reminder for me at 9 AM.",
        "tools_used": ["send_email", "set_reminder"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I need to send the email and set a reminder. Let me send the email first."},
            {"type": "action", "content": {"name": "send_email", "arguments": {"to": "bob@company.com", "subject": "Tomorrow's Meeting", "body": "Hi Bob, just a reminder about our meeting tomorrow. Please let me know if you need to reschedule."}}},
            {"type": "observation", "content": {"status": "sent", "to": "bob@company.com", "subject": "Tomorrow's Meeting", "message_id": "msg_58392"}},
            {"type": "thought", "content": "Email sent. Now I'll set the reminder."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-03-16 09:00", "message": "Meeting with Bob today"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-03-16 09:00", "message": "Meeting with Bob today", "reminder_id": "rem_7823"}},
            {"type": "thought", "content": "Both tasks done."},
            {"type": "answer", "content": "Done! Email sent to bob@company.com about tomorrow's meeting, and reminder set for 9:00 AM."},
        ],
    },
    {
        "task": "Translate 'Where is the nearest train station?' to Japanese, then get directions from Tokyo Station to Shibuya by train.",
        "tools_used": ["translate_text", "get_directions"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I'll translate the phrase first, then get the directions."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "Where is the nearest train station?", "target_language": "Japanese"}}},
            {"type": "observation", "content": {"original": "Where is the nearest train station?", "translated": "[Japanese translation of: Where is the nearest train station?]", "target_language": "Japanese"}},
            {"type": "thought", "content": "Got the translation. Now let me get directions."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Tokyo Station", "destination": "Shibuya Station", "mode": "transit"}}},
            {"type": "observation", "content": {"origin": "Tokyo Station", "destination": "Shibuya Station", "mode": "transit", "duration_minutes": 25, "distance_km": 7.2}},
            {"type": "thought", "content": "I have both the translation and directions."},
            {"type": "answer", "content": "'Where is the nearest train station?' in Japanese is: 最寄りの駅はどこですか？\n\nTokyo Station to Shibuya takes about 25 minutes by train (7.2 km)."},
        ],
    },
    # ---- 3-step tasks ----
    {
        "task": "I'm planning a trip to Paris. Check the weather, find a French restaurant, and get walking directions from the Eiffel Tower to the restaurant.",
        "tools_used": ["get_weather", "search_restaurant", "get_directions"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "Three things to do: check weather, find restaurant, get directions. Starting with weather."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Paris", "temperature": 22, "unit": "celsius", "condition": "sunny", "humidity": 45}},
            {"type": "thought", "content": "Great weather — 22°C and sunny. Now let me find a French restaurant."},
            {"type": "action", "content": {"name": "search_restaurant", "arguments": {"location": "Paris", "cuisine": "french", "price_range": "moderate"}}},
            {"type": "observation", "content": {"name": "Le Petit Cler", "location": "Paris", "cuisine": "french", "rating": 4.7, "address": "29 Rue Cler, 7th arrondissement"}},
            {"type": "thought", "content": "Found Le Petit Cler. Now let me get walking directions from the Eiffel Tower."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Eiffel Tower, Paris", "destination": "29 Rue Cler, Paris", "mode": "walking"}}},
            {"type": "observation", "content": {"origin": "Eiffel Tower, Paris", "destination": "29 Rue Cler, Paris", "mode": "walking", "duration_minutes": 12, "distance_km": 0.9}},
            {"type": "thought", "content": "I have all the information for a complete recommendation."},
            {"type": "answer", "content": "Paris is 22°C and sunny — perfect for a trip! I recommend Le Petit Cler (rated 4.7) at 29 Rue Cler. It's just a 12-minute walk (0.9 km) from the Eiffel Tower."},
        ],
    },
    {
        "task": "What's Tesla stock at? If under $300, calculate how many shares I can buy with $5000. Then set a reminder to check again tomorrow.",
        "tools_used": ["get_stock_price", "calculator", "set_reminder"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "Let me check Tesla's stock price first."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "TSLA"}}},
            {"type": "observation", "content": {"symbol": "TSLA", "price": 245.80, "change": -3.20, "change_percent": -1.28, "currency": "USD"}},
            {"type": "thought", "content": "Tesla is at $245.80, under $300. I'll calculate how many shares $5000 can buy."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "5000 / 245.80"}}},
            {"type": "observation", "content": {"expression": "5000 / 245.80", "result": 20.3417}},
            {"type": "thought", "content": "About 20 shares. Now let me set a reminder for tomorrow."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-03-16 09:30", "message": "Check TSLA stock price — was $245.80 yesterday"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-03-16 09:30", "message": "Check TSLA stock price — was $245.80 yesterday", "reminder_id": "rem_4521"}},
            {"type": "thought", "content": "All done."},
            {"type": "answer", "content": "Tesla (TSLA) is at $245.80 (down 1.28%). With $5,000 you could buy about 20 shares. Reminder set for tomorrow at 9:30 AM to check again."},
        ],
    },
    # ---- More 2-step tasks ----
    {
        "task": "What's the temperature in Moscow? Convert it to Fahrenheit.",
        "tools_used": ["get_weather", "calculator"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I need to get the temperature in Moscow first."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Moscow", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Moscow", "temperature": -5, "unit": "celsius", "condition": "snowy", "humidity": 80}},
            {"type": "thought", "content": "Moscow is -5°C. To convert: F = C × 9/5 + 32."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "-5 * 9 / 5 + 32"}}},
            {"type": "observation", "content": {"expression": "-5 * 9 / 5 + 32", "result": 23.0}},
            {"type": "thought", "content": "I have both Celsius and Fahrenheit."},
            {"type": "answer", "content": "Moscow is -5°C (23°F) and snowy with 80% humidity. Bundle up!"},
        ],
    },
    {
        "task": "Find the latest tech news and email a summary to my colleague at alice@work.com.",
        "tools_used": ["get_news", "send_email"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "Let me search for tech news first."},
            {"type": "action", "content": {"name": "get_news", "arguments": {"topic": "technology", "count": 3}}},
            {"type": "observation", "content": {"topic": "technology", "articles": [{"title": "Apple Unveils New AI Features", "source": "Reuters"}, {"title": "Cloud Computing Market Surges", "source": "Bloomberg"}]}},
            {"type": "thought", "content": "Got the news. Now I'll email a summary to Alice."},
            {"type": "action", "content": {"name": "send_email", "arguments": {"to": "alice@work.com", "subject": "Tech News Roundup", "body": "Hi Alice, here's today's tech news:\n1. Apple Unveils New AI Features (Reuters)\n2. Cloud Computing Market Surges (Bloomberg)"}}},
            {"type": "observation", "content": {"status": "sent", "to": "alice@work.com", "subject": "Tech News Roundup", "message_id": "msg_73921"}},
            {"type": "thought", "content": "News found and email sent."},
            {"type": "answer", "content": "Found 2 tech articles and emailed the summary to alice@work.com. Headlines: Apple's new AI features and cloud computing market growth."},
        ],
    },
    {
        "task": "Search the web for Python 3.12 new features, then translate the key highlights to Korean.",
        "tools_used": ["search_web", "translate_text"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I'll search for Python 3.12 features first."},
            {"type": "action", "content": {"name": "search_web", "arguments": {"query": "Python 3.12 new features"}}},
            {"type": "observation", "content": {"results": [{"title": "What's New in Python 3.12", "snippet": "Key features: improved error messages, per-interpreter GIL, f-string improvements..."}, {"title": "Python 3.12 Release Notes", "snippet": "Performance improvements of up to 5%..."}]}},
            {"type": "thought", "content": "Got the features. Now I'll translate the highlights to Korean."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "Python 3.12 features: improved error messages, per-interpreter GIL, f-string improvements, 5% performance boost", "target_language": "Korean"}}},
            {"type": "observation", "content": {"original": "Python 3.12 features: improved error messages, per-interpreter GIL, f-string improvements, 5% performance boost", "translated": "[Korean translation of: Python 3.12 features: improved error messages, per-interpreter GIL, f-string improvements, 5% performance boost]", "target_language": "Korean"}},
            {"type": "thought", "content": "I have the search results and translation."},
            {"type": "answer", "content": "Python 3.12 key features: improved error messages, per-interpreter GIL, f-string improvements, and ~5% performance boost.\n\nKorean: Python 3.12 주요 기능: 개선된 오류 메시지, 인터프리터별 GIL, f-문자열 개선, 5% 성능 향상."},
        ],
    },
    {
        "task": "Check Google stock price and email the info to my broker at broker@finance.com.",
        "tools_used": ["get_stock_price", "send_email"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "Let me check Google's stock price first."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "GOOGL"}}},
            {"type": "observation", "content": {"symbol": "GOOGL", "price": 142.65, "change": 1.20, "change_percent": 0.85, "currency": "USD"}},
            {"type": "thought", "content": "Got the price. Now email it to the broker."},
            {"type": "action", "content": {"name": "send_email", "arguments": {"to": "broker@finance.com", "subject": "GOOGL Stock Update", "body": "Hi, Google (GOOGL) is currently at $142.65, up 0.85% today. Please advise on next steps."}}},
            {"type": "observation", "content": {"status": "sent", "to": "broker@finance.com", "subject": "GOOGL Stock Update", "message_id": "msg_45218"}},
            {"type": "thought", "content": "Price checked and email sent."},
            {"type": "answer", "content": "Google (GOOGL) is at $142.65, up 0.85% today. I've emailed the update to your broker at broker@finance.com."},
        ],
    },
    {
        "task": "Find a sushi restaurant in San Francisco and get driving directions from the Golden Gate Bridge to it.",
        "tools_used": ["search_restaurant", "get_directions"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I'll find a sushi restaurant first, then get directions."},
            {"type": "action", "content": {"name": "search_restaurant", "arguments": {"location": "San Francisco", "cuisine": "sushi"}}},
            {"type": "observation", "content": {"name": "Sushi Ran", "location": "San Francisco", "cuisine": "sushi", "rating": 4.5, "address": "107 Caledonia St, Sausalito"}},
            {"type": "thought", "content": "Found Sushi Ran. Now let me get directions from Golden Gate Bridge."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Golden Gate Bridge, San Francisco", "destination": "107 Caledonia St, Sausalito", "mode": "driving"}}},
            {"type": "observation", "content": {"origin": "Golden Gate Bridge", "destination": "107 Caledonia St, Sausalito", "mode": "driving", "duration_minutes": 10, "distance_km": 4.2}},
            {"type": "thought", "content": "Got restaurant and directions."},
            {"type": "answer", "content": "I recommend Sushi Ran (rated 4.5) at 107 Caledonia St, Sausalito. It's just a 10-minute drive (4.2 km) from the Golden Gate Bridge."},
        ],
    },
    {
        "task": "Calculate the area of a circle with radius 7.5 meters, then set a reminder to buy materials.",
        "tools_used": ["calculator", "set_reminder"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "Area of a circle = π × r². Let me calculate."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "3.14159 * 7.5 * 7.5"}}},
            {"type": "observation", "content": {"expression": "3.14159 * 7.5 * 7.5", "result": 176.7146}},
            {"type": "thought", "content": "The area is about 176.7 m². Let me set a reminder."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-03-20 10:00", "message": "Buy materials for 176.7 m² circular area project"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-03-20 10:00", "message": "Buy materials for 176.7 m² circular area project", "reminder_id": "rem_3391"}},
            {"type": "thought", "content": "Calculation done and reminder set."},
            {"type": "answer", "content": "A circle with radius 7.5m has an area of approximately 176.7 m². I've set a reminder for March 20 at 10 AM to buy materials."},
        ],
    },
    {
        "task": "Check the weather in Dubai and translate the forecast to Arabic.",
        "tools_used": ["get_weather", "translate_text"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "Let me check the weather in Dubai first."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Dubai", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Dubai", "temperature": 38, "unit": "celsius", "condition": "sunny", "humidity": 25}},
            {"type": "thought", "content": "Dubai is 38°C and sunny. I'll translate the forecast to Arabic."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "Dubai is 38 degrees Celsius and sunny with 25% humidity", "target_language": "Arabic"}}},
            {"type": "observation", "content": {"original": "Dubai is 38 degrees Celsius and sunny with 25% humidity", "translated": "[Arabic translation of: Dubai is 38 degrees Celsius and sunny with 25% humidity]", "target_language": "Arabic"}},
            {"type": "thought", "content": "Got weather and translation."},
            {"type": "answer", "content": "Dubai is 38°C and sunny with 25% humidity.\n\nIn Arabic: دبي 38 درجة مئوية ومشمسة مع رطوبة 25%."},
        ],
    },
    {
        "task": "How long does it take to walk from the Louvre to Notre Dame? Set a reminder for the trip.",
        "tools_used": ["get_directions", "set_reminder"],
        "num_steps": 2,
        "steps": [
            {"type": "thought", "content": "I'll get walking directions first."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Louvre Museum, Paris", "destination": "Notre Dame Cathedral, Paris", "mode": "walking"}}},
            {"type": "observation", "content": {"origin": "Louvre Museum, Paris", "destination": "Notre Dame Cathedral, Paris", "mode": "walking", "duration_minutes": 18, "distance_km": 1.5}},
            {"type": "thought", "content": "18 minutes walking. Let me set a reminder for the trip."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-04-01 14:00", "message": "Walk from Louvre to Notre Dame - 18 min walk, 1.5 km"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-04-01 14:00", "message": "Walk from Louvre to Notre Dame - 18 min walk, 1.5 km", "reminder_id": "rem_5582"}},
            {"type": "thought", "content": "Directions and reminder ready."},
            {"type": "answer", "content": "Walking from the Louvre to Notre Dame takes about 18 minutes (1.5 km). I've set a reminder for April 1 at 2 PM for the trip."},
        ],
    },
    # ---- More 3-step tasks ----
    {
        "task": "Find the latest news about electric vehicles, translate the top headline to German, and email it to hans@company.de.",
        "tools_used": ["get_news", "translate_text", "send_email"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "Three tasks: get EV news, translate headline, email it. Starting with news."},
            {"type": "action", "content": {"name": "get_news", "arguments": {"topic": "electric vehicles", "count": 3}}},
            {"type": "observation", "content": {"topic": "electric vehicles", "articles": [{"title": "Tesla Cuts Prices Across All Models", "source": "Reuters"}, {"title": "BYD Overtakes Tesla in Global EV Sales", "source": "Bloomberg"}]}},
            {"type": "thought", "content": "Top headline: Tesla price cuts. Translating to German."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "Tesla Cuts Prices Across All Models", "target_language": "German"}}},
            {"type": "observation", "content": {"original": "Tesla Cuts Prices Across All Models", "translated": "Tesla senkt die Preise für alle Modelle", "target_language": "German"}},
            {"type": "thought", "content": "Got the translation. Now email to Hans."},
            {"type": "action", "content": {"name": "send_email", "arguments": {"to": "hans@company.de", "subject": "EV News: Tesla senkt die Preise", "body": "Hallo Hans,\n\nTop EV news: Tesla Cuts Prices Across All Models (Reuters)\nGerman: Tesla senkt die Preise für alle Modelle"}}},
            {"type": "observation", "content": {"status": "sent", "to": "hans@company.de", "subject": "EV News: Tesla senkt die Preise", "message_id": "msg_82910"}},
            {"type": "thought", "content": "All three steps done."},
            {"type": "answer", "content": "Top EV headline: \"Tesla Cuts Prices Across All Models\" (Reuters). Translated to German: \"Tesla senkt die Preise für alle Modelle\". Email sent to hans@company.de."},
        ],
    },
    {
        "task": "Compare Amazon and Microsoft stock prices. Which is more expensive? Calculate the ratio.",
        "tools_used": ["get_stock_price", "get_stock_price", "calculator"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "I need both stock prices, then calculate the ratio."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "AMZN"}}},
            {"type": "observation", "content": {"symbol": "AMZN", "price": 185.30, "change": 2.10, "change_percent": 1.15, "currency": "USD"}},
            {"type": "thought", "content": "Amazon is $185.30. Now let me check Microsoft."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "MSFT"}}},
            {"type": "observation", "content": {"symbol": "MSFT", "price": 415.60, "change": -1.40, "change_percent": -0.34, "currency": "USD"}},
            {"type": "thought", "content": "MSFT ($415.60) is more expensive than AMZN ($185.30). Let me calculate the ratio."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "415.60 / 185.30"}}},
            {"type": "observation", "content": {"expression": "415.60 / 185.30", "result": 2.2423}},
            {"type": "thought", "content": "Microsoft is about 2.24x more expensive per share."},
            {"type": "answer", "content": "Microsoft (MSFT) at $415.60 is more expensive than Amazon (AMZN) at $185.30. MSFT is about 2.24× the price of AMZN per share."},
        ],
    },
    {
        "task": "Check the weather in Sydney, find a good cafe there, and get walking directions from the Opera House.",
        "tools_used": ["get_weather", "search_restaurant", "get_directions"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "Three things: weather, cafe, directions. Starting with weather."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Sydney", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Sydney", "temperature": 26, "unit": "celsius", "condition": "sunny", "humidity": 55}},
            {"type": "thought", "content": "Sydney is 26°C and sunny. Great for a walk. Let me find a cafe."},
            {"type": "action", "content": {"name": "search_restaurant", "arguments": {"location": "Sydney", "cuisine": "cafe"}}},
            {"type": "observation", "content": {"name": "The Coffee House", "location": "Sydney", "cuisine": "cafe", "rating": 4.3, "address": "55 George St, The Rocks"}},
            {"type": "thought", "content": "Found a cafe. Now let me get walking directions from the Opera House."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Sydney Opera House", "destination": "55 George St, The Rocks, Sydney", "mode": "walking"}}},
            {"type": "observation", "content": {"origin": "Sydney Opera House", "destination": "55 George St, The Rocks", "mode": "walking", "duration_minutes": 8, "distance_km": 0.6}},
            {"type": "thought", "content": "All info gathered."},
            {"type": "answer", "content": "Sydney is 26°C and sunny — perfect for a walk! The Coffee House (rated 4.3) at 55 George St, The Rocks is just an 8-minute walk (0.6 km) from the Opera House."},
        ],
    },
    {
        "task": "Search the web for the population of Japan, calculate what 1% of that is, and set a reminder to research it further.",
        "tools_used": ["search_web", "calculator", "set_reminder"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "I'll search for Japan's population, calculate 1%, then set a reminder."},
            {"type": "action", "content": {"name": "search_web", "arguments": {"query": "current population of Japan"}}},
            {"type": "observation", "content": {"results": [{"title": "Japan Population 2024", "snippet": "Japan's current population is approximately 124.5 million..."}, {"title": "Japan Demographics", "snippet": "Japan faces declining population..."}]}},
            {"type": "thought", "content": "About 124.5 million. Let me calculate 1%."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "124500000 * 0.01"}}},
            {"type": "observation", "content": {"expression": "124500000 * 0.01", "result": 1245000.0}},
            {"type": "thought", "content": "1% is 1.245 million. Let me set a reminder for further research."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-03-18 15:00", "message": "Research Japan population decline - 1% = 1.245 million people"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-03-18 15:00", "message": "Research Japan population decline - 1% = 1.245 million people", "reminder_id": "rem_6734"}},
            {"type": "thought", "content": "All three tasks done."},
            {"type": "answer", "content": "Japan's population is approximately 124.5 million. 1% of that is about 1.245 million people. I've set a reminder for March 18 at 3 PM to research this further."},
        ],
    },
    {
        "task": "Get directions from LAX to Hollywood by driving, check the weather, and find a Mexican restaurant nearby.",
        "tools_used": ["get_directions", "get_weather", "search_restaurant"],
        "num_steps": 3,
        "steps": [
            {"type": "thought", "content": "Three tasks: directions, weather, restaurant. Starting with directions."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "LAX Airport", "destination": "Hollywood, Los Angeles", "mode": "driving"}}},
            {"type": "observation", "content": {"origin": "LAX Airport", "destination": "Hollywood, Los Angeles", "mode": "driving", "duration_minutes": 35, "distance_km": 22.5}},
            {"type": "thought", "content": "35 minutes driving. Let me check the weather in LA."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "Los Angeles", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "Los Angeles", "temperature": 28, "unit": "celsius", "condition": "sunny", "humidity": 30}},
            {"type": "thought", "content": "28°C and sunny. Now a Mexican restaurant in Hollywood."},
            {"type": "action", "content": {"name": "search_restaurant", "arguments": {"location": "Hollywood, Los Angeles", "cuisine": "mexican"}}},
            {"type": "observation", "content": {"name": "El Compadre", "location": "Hollywood", "cuisine": "mexican", "rating": 4.4, "address": "7408 Sunset Blvd"}},
            {"type": "thought", "content": "All info ready."},
            {"type": "answer", "content": "LAX to Hollywood is about 35 minutes driving (22.5 km). LA weather: 28°C and sunny. For Mexican food, try El Compadre (rated 4.4) at 7408 Sunset Blvd, Hollywood."},
        ],
    },
    # ---- 1-step tasks (baseline) ----
    {
        "task": "What's the weather like in London right now?",
        "tools_used": ["get_weather"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "I need to check the weather in London."},
            {"type": "action", "content": {"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}}},
            {"type": "observation", "content": {"city": "London", "temperature": 15, "unit": "celsius", "condition": "partly cloudy", "humidity": 72}},
            {"type": "thought", "content": "I have the weather info."},
            {"type": "answer", "content": "London is currently 15°C and partly cloudy with 72% humidity."},
        ],
    },
    {
        "task": "Calculate a 15% tip on a $85 dinner bill.",
        "tools_used": ["calculator"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "I need to calculate 15% of $85."},
            {"type": "action", "content": {"name": "calculator", "arguments": {"expression": "85 * 0.15"}}},
            {"type": "observation", "content": {"expression": "85 * 0.15", "result": 12.75}},
            {"type": "thought", "content": "The tip is $12.75."},
            {"type": "answer", "content": "A 15% tip on $85 is $12.75, making the total $97.75."},
        ],
    },
    {
        "task": "Search the web for the latest iPhone model.",
        "tools_used": ["search_web"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "Let me search for the latest iPhone."},
            {"type": "action", "content": {"name": "search_web", "arguments": {"query": "latest iPhone model 2024"}}},
            {"type": "observation", "content": {"results": [{"title": "iPhone 16 Pro Max - Apple", "snippet": "The most advanced iPhone ever with A18 Pro chip..."}, {"title": "iPhone 16 Review", "snippet": "Apple's newest lineup features improved cameras..."}]}},
            {"type": "thought", "content": "Found the answer."},
            {"type": "answer", "content": "The latest iPhone model is the iPhone 16 Pro Max, featuring the A18 Pro chip and improved cameras."},
        ],
    },
    {
        "task": "Translate 'Thank you very much' to Portuguese.",
        "tools_used": ["translate_text"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "I need to translate the phrase to Portuguese."},
            {"type": "action", "content": {"name": "translate_text", "arguments": {"text": "Thank you very much", "target_language": "Portuguese"}}},
            {"type": "observation", "content": {"original": "Thank you very much", "translated": "Muito obrigado", "target_language": "Portuguese"}},
            {"type": "thought", "content": "Got the translation."},
            {"type": "answer", "content": "'Thank you very much' in Portuguese is 'Muito obrigado'."},
        ],
    },
    {
        "task": "What's NVIDIA stock price right now?",
        "tools_used": ["get_stock_price"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "Let me check NVIDIA's current stock price."},
            {"type": "action", "content": {"name": "get_stock_price", "arguments": {"symbol": "NVDA"}}},
            {"type": "observation", "content": {"symbol": "NVDA", "price": 875.30, "change": 12.50, "change_percent": 1.45, "currency": "USD"}},
            {"type": "thought", "content": "Got the price."},
            {"type": "answer", "content": "NVIDIA (NVDA) is currently at $875.30, up $12.50 (1.45%) today."},
        ],
    },
    {
        "task": "What's the latest news about the Olympics?",
        "tools_used": ["get_news"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "Let me search for Olympics news."},
            {"type": "action", "content": {"name": "get_news", "arguments": {"topic": "Olympics", "count": 3}}},
            {"type": "observation", "content": {"topic": "Olympics", "articles": [{"title": "Paris 2024 Olympics Break Viewership Records", "source": "AP News"}, {"title": "New Sports Added for 2028 LA Olympics", "source": "Reuters"}]}},
            {"type": "thought", "content": "Got the news."},
            {"type": "answer", "content": "Latest Olympics news:\n1. Paris 2024 Olympics broke viewership records (AP News)\n2. New sports added for 2028 LA Olympics (Reuters)"},
        ],
    },
    {
        "task": "How do I get from the Colosseum to Vatican City by transit?",
        "tools_used": ["get_directions"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "I need to get transit directions."},
            {"type": "action", "content": {"name": "get_directions", "arguments": {"origin": "Colosseum, Rome", "destination": "Vatican City", "mode": "transit"}}},
            {"type": "observation", "content": {"origin": "Colosseum, Rome", "destination": "Vatican City", "mode": "transit", "duration_minutes": 30, "distance_km": 4.8}},
            {"type": "thought", "content": "Got the directions."},
            {"type": "answer", "content": "From the Colosseum to Vatican City by transit takes about 30 minutes (4.8 km). Take the Metro Line B and then transfer."},
        ],
    },
    {
        "task": "Set a reminder for my dentist appointment at 3 PM tomorrow.",
        "tools_used": ["set_reminder"],
        "num_steps": 1,
        "steps": [
            {"type": "thought", "content": "I need to set a reminder for the dentist appointment."},
            {"type": "action", "content": {"name": "set_reminder", "arguments": {"time": "2024-03-16 15:00", "message": "Dentist appointment"}}},
            {"type": "observation", "content": {"status": "set", "time": "2024-03-16 15:00", "message": "Dentist appointment", "reminder_id": "rem_9912"}},
            {"type": "thought", "content": "Reminder is set."},
            {"type": "answer", "content": "Done! Reminder set for your dentist appointment tomorrow at 3:00 PM."},
        ],
    },
]


# Tasks for evaluation (no trajectories — the agent must solve them)
EVAL_TASKS = [
    # ---- 1-step tasks (10 tasks, one per tool) ----
    {"task": "What's the weather in Berlin right now?",
     "expected_tools": ["get_weather"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Search the web for the best programming languages to learn in 2024.",
     "expected_tools": ["search_web"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Calculate 1234 * 5678.",
     "expected_tools": ["calculator"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "What's the current price of Tesla stock?",
     "expected_tools": ["get_stock_price"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Find a Thai restaurant in Bangkok.",
     "expected_tools": ["search_restaurant"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Translate 'I love programming' to Japanese.",
     "expected_tools": ["translate_text"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Find the latest news about renewable energy.",
     "expected_tools": ["get_news"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "How do I get from the Eiffel Tower to the Louvre by walking?",
     "expected_tools": ["get_directions"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Send an email to john@example.com saying the meeting is at 2 PM.",
     "expected_tools": ["send_email"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    {"task": "Set a reminder at 8 AM tomorrow to call the dentist.",
     "expected_tools": ["set_reminder"], "min_steps": 1, "max_steps": 1, "complexity": 1},
    # ---- 2-step tasks (12 tasks, varied tool combinations) ----
    {"task": "What's the weather in Berlin? If it's cold (below 10°C), find a cozy German restaurant.",
     "expected_tools": ["get_weather", "search_restaurant"], "min_steps": 1, "max_steps": 2, "complexity": 2},
    {"task": "Look up Microsoft stock price and calculate the value of 100 shares.",
     "expected_tools": ["get_stock_price", "calculator"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Get me directions from Central Park to Brooklyn Bridge by walking. What's the weather like for the walk?",
     "expected_tools": ["get_directions", "get_weather"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Search for news about SpaceX and translate the top headline to Japanese.",
     "expected_tools": ["get_news", "translate_text"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Search for Italian restaurants in Rome and email the best option to maria@email.com.",
     "expected_tools": ["search_restaurant", "send_email"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "What's 2847 * 391? Then calculate 15% of that result.",
     "expected_tools": ["calculator"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Check the weather in Seoul and translate the forecast to Korean.",
     "expected_tools": ["get_weather", "translate_text"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Search the web for Python FastAPI tutorial and email the link to dev@team.com.",
     "expected_tools": ["search_web", "send_email"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Look up Amazon stock price and email the info to portfolio@invest.com.",
     "expected_tools": ["get_stock_price", "send_email"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Find a French restaurant in Montreal and get walking directions from Old Port.",
     "expected_tools": ["search_restaurant", "get_directions"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Translate 'Good morning, how are you?' to both Spanish and French.",
     "expected_tools": ["translate_text"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    {"task": "Calculate the square root of 144, then set a reminder to verify the answer.",
     "expected_tools": ["calculator", "set_reminder"], "min_steps": 2, "max_steps": 2, "complexity": 2},
    # ---- 3-step tasks (8 tasks, complex multi-tool) ----
    {"task": "Check the weather in New York, London, and Tokyo. Which one is the warmest?",
     "expected_tools": ["get_weather"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Find the latest AI news, translate the top headline to Chinese, and email it to researcher@lab.edu.",
     "expected_tools": ["get_news", "translate_text", "send_email"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Check the weather in Rome, find a pizza restaurant, and get walking directions from the Colosseum.",
     "expected_tools": ["get_weather", "search_restaurant", "get_directions"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Look up both Apple and Google stock prices, then calculate which one is more expensive per share.",
     "expected_tools": ["get_stock_price", "calculator"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Search the web for Rust programming advantages, translate the summary to Spanish, and set a reminder to study it.",
     "expected_tools": ["search_web", "translate_text", "set_reminder"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Get transit directions from Shinjuku to Akihabara, check the weather in Tokyo, and find a ramen restaurant in Akihabara.",
     "expected_tools": ["get_directions", "get_weather", "search_restaurant"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Calculate 25% of 8400, then calculate 10% of that result, then set a reminder with the final amount.",
     "expected_tools": ["calculator", "set_reminder"], "min_steps": 3, "max_steps": 3, "complexity": 3},
    {"task": "Find a seafood restaurant in Seattle, email the details to friend@gmail.com, and set a reminder for the dinner reservation.",
     "expected_tools": ["search_restaurant", "send_email", "set_reminder"], "min_steps": 3, "max_steps": 3, "complexity": 3},
]


def build_dataset_from_trajectories(trajectories, tool_definitions, eos_token="",
                                     shuffle=True, seed=42):
    """Build a HuggingFace Dataset from trajectory dicts."""
    from .react_formatter import format_trajectory

    formatted = []
    for traj in trajectories:
        item = format_trajectory(traj, tool_definitions, eos_token=eos_token)
        formatted.append(item)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(formatted)

    return Dataset.from_list(formatted)


def generate_trajectories(seed_trajectories, tool_executor, num_samples=100, seed=42):
    """
    Generate more training data by re-executing seed trajectories
    with varied tool responses.

    Note: This produces data with the same reasoning but different observations.
    For truly diverse data, use an API model (GPT-4 / Claude) to generate
    new trajectories. See notebooks/01_Agent_FineTune.ipynb for an example.
    """
    rng = random.Random(seed)
    generated = []

    for i in range(num_samples):
        base = rng.choice(seed_trajectories)

        # Re-run with different simulated outputs
        from ..agent.tools import SimulatedToolExecutor
        sim = SimulatedToolExecutor(seed=rng.randint(0, 100000))

        new_steps = []
        for step in base["steps"]:
            if step["type"] == "observation":
                continue  # Will be replaced
            new_steps.append(step)
            if step["type"] == "action":
                result = sim.execute(step["content"]["name"], step["content"]["arguments"])
                new_steps.append({"type": "observation", "content": result})

        generated.append({
            "task": base["task"],
            "tools_used": base["tools_used"],
            "num_steps": base["num_steps"],
            "steps": new_steps,
        })

    return generated
