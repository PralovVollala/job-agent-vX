import json
import os
import re
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse

import requests

from search import search_jobs

HEADERS = {"User-Agent": "Mozilla/5.0 (job-agent personal project)"}


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def clean_text(text):
    text = re.sub(r"<[^>]+>", "", str(text or ""))
    return re.sub(r"\s+", " ", text).strip()


def source_of(url):
    host = urlparse(url).netloc.lower().replace("www.", "")
    for name in ["naukri", "linkedin", "indeed", "foundit", "glassdoor", "instahyre", "hirist"]:
        if name in host:
            return name
    return host or "other"


def normalize(raw, search):
    url = str(raw.get("url", "")).strip()
    return {
                "title": re.sub(r"\s*\((duplicate|repost|reposted)[^)]*\)", "", clean_text(raw.get("title")), flags=re.I),
        "company": clean_text(raw.get("company")) or "Unknown",
        "location": clean_text(raw.get("location")),
        "url": url,
        "posted": clean_text(raw.get("posted")),
        "summary": clean_text(raw.get("summary")),
        "source": source_of(url),
        "found_via": search,
        "first_seen": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


def parse_posted(text):
    """Understand '2026-12-10', '3 days ago', 'today'. Return None if unreadable."""
    t = text.lower().strip()
    if not t:
        return None
    now = datetime.now(timezone.utc)
    if "today" in t or "just now" in t or "hour" in t:
        return now
    m = re.search(r"(\d+)\s*day", t)
    if m:
        return now - timedelta(days=int(m.group(1)))
    m = re.search(r"(\d+)\s*week", t)
    if m:
        return now - timedelta(weeks=int(m.group(1)))
    m = re.search(r"\d{4}-\d{2}-\d{2}", t)
    if m:
        try:
            return datetime.strptime(m.group(0), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def is_recent(job, max_days):
    posted = parse_posted(job["posted"])
    if posted is None:
        return True  # unknown age: keep it, it can't be checked
    return posted >= datetime.now(timezone.utc) - timedelta(days=max_days)


def is_relevant(job, keywords):
    title = job["title"].lower()
    return any(k.lower() in title for k in keywords)


def dedupe_key(job):
    raw = f"{job['title']}{job['company']}{job['location']}".lower()
    return re.sub(r"[^a-z0-9]", "", raw)


def remove_duplicates(jobs):
    seen, unique = set(), []
    for job in jobs:
        key = dedupe_key(job)
        if key not in seen:
            seen.add(key)
            unique.append(job)
    return unique


def link_is_alive(url):
    """Reject only clearly dead links. Sites that block bots (403/999) are kept."""
    if not url.startswith("http"):
        return False
    try:
        r = requests.get(url, headers=HEADERS, timeout=10, stream=True, allow_redirects=True)
        r.close()
        return r.status_code not in (404, 410)
    except requests.RequestException:
        return False


def run():
    profile = load_json("profile.json", {})
    s = profile["settings"]
    history = load_json("jobs.json", [])
    print(f"History: {len(history)} jobs already saved\n")

    # 1. Search with AI (first N lines for now; rotation comes in the automation chunk)
    new_jobs = []
    for search in profile["searches"][: s["searches_per_run"]]:
        raw_jobs = search_jobs(search, s["models"])
        new_jobs += [normalize(r, search) for r in raw_jobs]
        time.sleep(15)
    print(f"\nFound by AI search:   {len(new_jobs)}")

    # 2. Clean
    new_jobs = [j for j in new_jobs if j["title"] and j["url"]]
    print(f"With title and URL:   {len(new_jobs)}")
    new_jobs = [j for j in new_jobs if is_recent(j, s["max_post_age_days"])]
    print(f"After removing old:   {len(new_jobs)}")
    new_jobs = [j for j in new_jobs if is_relevant(j, s["title_keywords"])]
    print(f"After relevance:      {len(new_jobs)}")

    # 3. Merge with history (history first, so first_seen is kept) and dedupe
    known_urls = {j["url"] for j in history}
    fresh = [j for j in new_jobs if j["url"] not in known_urls]
    merged = remove_duplicates(history + fresh)
    print(f"New after merge:      {len(merged) - len(history)}")

    # 4. Check links of NEW jobs only
    checked = []
    for job in merged:
        if job["url"] in known_urls or link_is_alive(job["url"]):
            checked.append(job)
        else:
            print(f"  dropped dead link: {job['url'][:80]}")
    print(f"After link check:     {len(checked)}")

    # 5. Drop jobs first seen longer ago than the keep window
    cutoff = (datetime.now(timezone.utc) - timedelta(days=s["max_post_age_days"])).strftime("%Y-%m-%d")
    checked = [j for j in checked if j["first_seen"] >= cutoff]

    save_json("jobs.json", checked)
    print(f"\nSaved {len(checked)} jobs to jobs.json\n")

    for job in checked[-5:]:
        print(f"- {job['title']} | {job['company']} | {job['location']} | {job['source']}")


if __name__ == "__main__":
    run()