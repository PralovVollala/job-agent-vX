import json
from search import stage1_search, client, EXTRACT_MODEL, EXTRACT_PROMPT

profile = json.load(open("profile.json", encoding="utf-8"))
search = profile["searches"][0]

print("=== STAGE 1: search ===")
text, model = stage1_search(search, profile["settings"]["models"])
print("model used:", model)
print("length of answer:", len(text))
print(text[:2500])

print("\n=== STAGE 2: extract ===")
response = client.chat.completions.create(
    model=EXTRACT_MODEL,
    messages=[{"role": "user", "content": EXTRACT_PROMPT.format(text=text)}],
    response_format={"type": "json_object"},
    temperature=0,
)
print(response.choices[0].message.content)