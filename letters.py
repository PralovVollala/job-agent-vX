import re
import time

from search import client, extractor_candidates, strip_think
from pipeline import load_json, save_json

LETTER_PROMPT = """Write a short cover letter (120 to 150 words, 3 short paragraphs) for this job.

CANDIDATE (the ONLY facts you may use)
Name: {name}
Email: {email}
Summary: {summary}
Skills: {skills}

JOB
Title: {title}
Company: {company}
Location: {location}
Listing text: {job_summary}

Rules:
- Use ONLY facts from the candidate section. Do not invent employers, degrees, numbers, projects, achievements or tools.
- Do not claim anything about the company beyond the listing text.
- Start with "Dear Hiring Manager,"
- End with exactly:
Regards,
{name}
{email}
- No placeholders like [Company]. Plain text only, no markdown.
- Do NOT claim achievements, results, team leadership, industries, awards or years in a role unless the candidate section says so.
- Do NOT mention an attached resume or a phone number.
- Describe skills and experience only as the summary states them.
"""

total_tokens_used = 0


def write_letter(job, profile):
    """Ask Groq for one letter. Try a few models. Returns text or ''."""
    global total_tokens_used
    prompt = LETTER_PROMPT.format(
        name=profile["name"],
        email=profile["email"],
        summary=profile["summary"],
        skills=", ".join(profile["core_skills"]),
        title=job["title"],
        company=job["company"],
        location=job["location"],
        job_summary=job["summary"],
    )
    for model in extractor_candidates()[:3]:
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4,
                max_completion_tokens=1200,
            )
            if "gpt-oss" in model:
                kwargs["reasoning_effort"] = "low"
            response = client.chat.completions.create(**kwargs)
            total_tokens_used += response.usage.total_tokens
            text = strip_think(response.choices[0].message.content)
            if text:
                print(f"  [letter:{model}] {response.usage.total_tokens} tokens")
                return text
        except Exception as e:
            print(f"  [letter:{model}] failed: {str(e)[:200]}")
    return ""


def check_letter(letter, profile, job):
    """Code-level safety net. Returns a list of problems (empty = looks fine)."""
    problems = []

    allowed_text = " ".join([
        profile["summary"], profile["name"], profile["email"],
        job["title"], job["company"], job["location"], job["summary"],
    ])
    allowed_numbers = set(re.findall(r"\d+", allowed_text))
    extra = set(re.findall(r"\d+", letter)) - allowed_numbers
    if extra:
        problems.append(f"numbers not in profile or job: {sorted(extra)}")

    emails = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", letter))
    if emails - {profile["email"]}:
        problems.append(f"unknown email: {sorted(emails - {profile['email']})}")

    if re.search(r"\[[^\]]+\]", letter):
        problems.append("contains a [placeholder]")

    word_count = len(letter.split())
    if word_count > 220:
        problems.append(f"too long: {word_count} words")

    return problems


def run():
    profile = load_json("profile.json", {})
    s = profile["settings"]
    jobs = load_json("jobs.json", [])

    eligible = [j for j in jobs
                if j.get("score", 0) >= s["min_score_for_letter"] and "letter" not in j]
    eligible.sort(key=lambda j: j["score"], reverse=True)
    todo = eligible[: s["max_letters_per_run"]]
    print(f"{len(eligible)} jobs eligible (score >= {s['min_score_for_letter']}), writing {len(todo)}\n")

    for job in todo:
        print(f"Writing for: {job['title']} | {job['company']} (score {job['score']})")
        letter = write_letter(job, profile)
        if not letter:
            print("  no letter produced, will retry next run")
            continue
        problems = check_letter(letter, profile, job)
        job["letter"] = letter
        job["letter_ok"] = not problems
        job["letter_problems"] = problems
        if problems:
            print("  CHECK FAILED:", "; ".join(problems))
        time.sleep(3)

    save_json("jobs.json", jobs)
    print(f"\nTokens used this run: {total_tokens_used}")

    for job in todo:
        if "letter" in job:
            status = "OK" if job["letter_ok"] else "NEEDS REVIEW"
            print(f"\n=== {job['title']} | {job['company']} [{status}] ===")
            print(job["letter"])


if __name__ == "__main__":
    run()