import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

profile = json.load(open("profile.json", encoding="utf-8"))
search = profile["searches"][0]

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{
        "role": "user",
        "content": f"Use web search to find current public job listings for: {search}. "
                   "List up to 5 with title, company, location and URL. Only real results from your search."
    }],
    tools=[{"type": "browser_search"}],
    tool_choice="required",
    reasoning_effort="low",
    max_completion_tokens=6000,
)

choice = response.choices[0]
print("finish_reason:", choice.finish_reason)
print("usage:", response.usage)
print("executed_tools:", getattr(choice.message, "executed_tools", None) is not None)
print("\n--- MODEL REPLY ---")
print(choice.message.content)