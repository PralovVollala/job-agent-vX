import os
import re
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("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"))

# Stage 2 preferences, best first. The first one that is live is used.
PREFERRED_EXTRACTORS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
SKIP_WORDS = ["whisper", "guard", "tts", "orpheus", "playai", "embed", "safeguard", "compound", "allam"]

SEARCH_PROMPT = """Use web search to find CURRENT public job listings for:

{search}

List up to 8 real listings from your search results. For each one give:
title | company | location | full URL | posted date (if shown) | one-line summary

Rules: only listings that really appeared in your search results, with the exact URL.
Never invent jobs, companies or links. If you find none, say "NO RESULTS".
"""

EXTRACT_PROMPT = """Convert the job listings in the text below into JSON.
Return an object: {{"jobs": [{{"title": "", "company": "", "location": "", "url": "", "posted": "", "summary": ""}}]}}
Use ONLY information present in the text. Do not add or guess anything.
Use "" for anything missing. If the text has no listings, return {{"jobs": []}}.

TEXT:
{text}
"""

_live_cache = []


def live_models():
    """Ask Groq which models exist right now (cached for the run)."""
    global _live_cache
    if not _live_cache:
        try:
            _live_cache = [m.id for m in client.models.list().data]
        except Exception as e:
            print(f"  could not list models: {str(e)[:120]}")
    return _live_cache


def extractor_candidates():
    """Preferred models that are live first, then any other live chat model."""
    live = live_models()
    if not live:
        return PREFERRED_EXTRACTORS
    ordered = [m for m in PREFERRED_EXTRACTORS if m in live]
    others = [m for m in live
              if m not in ordered and not any(w in m.lower() for w in SKIP_WORDS)]
    return ordered + others


def clean_answer(text):
    """Remove citation markers like 【0†L3-L9】 that the search tool glues onto text."""
    return re.sub(r"【[^】]*】", "", text or "")


def clean_url(url):
    return str(url or "").strip().rstrip(".,;)|>]")


def stage1_search(search, models):
    """Let a gpt-oss model search the web. Try each model in order."""
    for model in models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": SEARCH_PROMPT.format(search=search)}],
                tools=[{"type": "browser_search"}],
                tool_choice="required",
                reasoning_effort="low",
                max_completion_tokens=6000,
            )
            return clean_answer(response.choices[0].message.content), model
        except Exception as e:
            print(f"  [search:{model}] failed: {str(e)[:500]}")
    return "", ""

def strip_think(text):
    """Some models print reasoning inside <think>...</think>. Remove it."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json_object(text):
    text = strip_think(text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def stage2_extract(text):
    """Turn the free-text answer into a list of job dicts. Try several models."""
    if not text or "NO RESULTS" in text.upper()[:200]:
        return []
    for model in extractor_candidates()[:4]:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": EXTRACT_PROMPT.format(text=text)}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            data = parse_json_object(response.choices[0].message.content)
            jobs = data.get("jobs", [])
            print(f"  [extract:{model}] parsed {len(jobs)} jobs")
            return [j for j in jobs if isinstance(j, dict)]
        except Exception as e:
            print(f"  [extract:{model}] failed: {str(e)[:150]}")
    print("  ALL extraction models failed")
    return []


def grounded(jobs, text):
    """Keep only jobs whose URL really appears in the search answer."""
    kept = []
    for job in jobs:
        job["url"] = clean_url(job.get("url"))
        if job["url"].startswith("http") and job["url"] in text:
            kept.append(job)
        else:
            print(f"  dropped ungrounded job: {str(job.get('title'))[:50]}")
    return kept


def search_jobs(search, models):
    text, model = stage1_search(search, models)
    if not text:
        print(f"  no answer from search for: {search}")
        return []
    jobs = grounded(stage2_extract(text), text)
    print(f"  [{model}] {len(jobs)} jobs for: {search}")
    return jobs


if __name__ == "__main__":
    profile = json.load(open("profile.json", encoding="utf-8"))
    jobs = search_jobs(profile["searches"][0], profile["settings"]["models"])
    print(json.dumps(jobs[:3], indent=2, ensure_ascii=False))