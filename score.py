import json
import re
import time

from search import client, extractor_candidates, parse_json_object
from pipeline import load_json, save_json

SENIORITY_WORDS = ["director", "vice president", "vp", "avp", "head", "senior manager",
                   "lead", "principal", "sr. manager", "associate vice president"]

SCORE_PROMPT = """You are scoring job listings for one candidate.

CANDIDATE
Target roles: {roles}
Skills: {skills}
Preferred cities: {cities}
Summary: {summary}

JOBS (numbered)
{jobs}

For EACH job give:
- score: integer 0-100 (fit of seniority, role type, skills and city)
- reason: one short sentence
- missing_skills: skills, tools or certifications the job text asks for that are NOT in the candidate's skills.
  Never list job titles. If the text is too short to tell, return [].
- reason: must mention something specific to THIS job (its title, company or focus). Do not reuse the same sentence for different jobs.

Be strict: a junior role for a senior candidate, or an unrelated field, must score below 40.
Use only the information given. Never invent job details.

Reply with ONLY this JSON object:
{{"results": [{{"id": 1, "score": 0, "reason": "", "missing_skills": []}}]}}
"""


def skill_variants(skill):
    """'IT General Controls (ITGC)' -> ['it general controls', 'itgc']"""
    parts = [p.strip().lower() for p in re.split(r"[()]", skill) if p.strip()]
    return parts or [skill.lower()]


def keyword_score(job, profile):
    """0-100 score from simple rules. Always works, no AI needed."""
    text = f"{job['title']} {job['summary']}".lower()
    title = job["title"].lower()

    hits = sum(1 for s in profile["core_skills"]
               if any(v in text for v in skill_variants(s)))
    skill_part = min(hits / 3, 1) * 40                       # 3 skill matches = full marks

    kw = profile["settings"]["title_keywords"]
    title_part = 30 if any(k.lower() in title for k in kw) else 0

    senior_part = 15 if any(w in title for w in SENIORITY_WORDS) else 0

    location = job["location"].lower()
    cities = [c.lower() for c in profile["cities"]]
    city_part = 15 if any(c in location for c in cities if c != "remote") or \
        ("remote" in location and "remote" in cities) else 0

    return round(skill_part + title_part + senior_part + city_part)


def ai_score_batch(batch, profile):
    """Ask Groq to score a small batch of jobs. Returns {job_number: result}."""
    listing = "\n".join(
        f"{i}. {j['title']} | {j['company']} | {j['location']} | {j['summary']}"
        for i, j in enumerate(batch, start=1)
    )
    prompt = SCORE_PROMPT.format(
        roles=", ".join(profile["target_roles"]),
        skills=", ".join(profile["core_skills"]),
        cities=", ".join(profile["cities"]),
        summary=profile["summary"],
        jobs=listing,
    )
    for model in extractor_candidates()[:4]:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0,
                max_completion_tokens=3000,
            )
            data = parse_json_object(response.choices[0].message.content)
            results = {int(r["id"]): r for r in data["results"]}
            if set(results) != set(range(1, len(batch) + 1)):
                raise ValueError(f"got ids {sorted(results)} for {len(batch)} jobs")
            print(f"  [score:{model}] scored {len(results)} of {len(batch)} jobs")
            return results
        except Exception as e:
            print(f"  [score:{model}] failed: {str(e)[:200]}")
    return {}


def run():
    profile = load_json("profile.json", {})
    jobs = load_json("jobs.json", [])
    todo = [j for j in jobs if "score" not in j]
    print(f"{len(jobs)} jobs saved, {len(todo)} need scoring\n")

    for start in range(0, len(todo), 5):
        batch = todo[start:start + 5]
        ai = ai_score_batch(batch, profile)
        for i, job in enumerate(batch, start=1):
            kw = keyword_score(job, profile)
            result = ai.get(i)
            if result and isinstance(result.get("score"), (int, float)):
                ai_value = max(0, min(100, int(result["score"])))
                job["score"] = round(0.3 * kw + 0.7 * ai_value)
                job["score_source"] = "ai+keywords"
                job["reason"] = str(result.get("reason", ""))
                job["missing_skills"] = [str(s) for s in result.get("missing_skills", [])][:6]
            else:
                job["score"] = kw
                job["score_source"] = "keywords"
                job["reason"] = "AI scoring unavailable; keyword score only."
                job["missing_skills"] = []
            job["keyword_score"] = kw
        time.sleep(3)

    save_json("jobs.json", jobs)

    print("\nRanked jobs:")
    for job in sorted(jobs, key=lambda j: j["score"], reverse=True):
        print(f"{job['score']:>3} | {job['title'][:45]} | {job['company'][:25]} | {job['score_source']}")
        print(f"      {job['reason']}")
        if job["missing_skills"]:
            print(f"      missing: {', '.join(job['missing_skills'])}")


if __name__ == "__main__":
    run()