#!/usr/bin/env python3
"""Daily AI news agent: finds what happened in AI yesterday, fact-checks every
story independently, and emails the 10 most important verified items.

Pipeline
  1. Research: Claude searches the web for AI news published on the target date
     and returns a list of candidate stories with source URLs.
  2. Verify: every candidate goes to a separate, skeptical fact-checker call.
     The checker must find a primary source (company post, paper, filing, government
     page) AND an independent reputable outlet. It checks the date, numbers and names.
     Only stories that pass are kept, rewritten using only confirmed facts.
  3. Select: dedupe, rank by importance, keep the top 10. If fewer than 10 pass,
     run another research round that skips what was already seen. It never pads
     the list with unverified items.
  4. Deliver: email (SMTP) and/or write an archive page under ai-digest/.

Usage
  python agent.py                      # yesterday, in DIGEST_TZ
  python agent.py --date 2026-12-13    # a given day
  python agent.py --no-email           # write files only
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import html
import json
import os
import re
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

import anthropic
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- config

MODEL = os.environ.get("DIGEST_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("DIGEST_EFFORT", "high")  # low | medium | high | xhigh | max
TARGET_ITEMS = int(os.environ.get("DIGEST_ITEMS", "10"))
MAX_RESEARCH_ROUNDS = int(os.environ.get("DIGEST_MAX_ROUNDS", "3"))
VERIFY_WORKERS = int(os.environ.get("DIGEST_VERIFY_WORKERS", "4"))
TZ = ZoneInfo(os.environ.get("DIGEST_TZ") or "UTC")

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "ai-digest"

BETAS = ["server-side-fallback-2026-07-01"]
WEB_TOOLS = [
    {"type": "web_search_20260318", "name": "web_search", "max_uses": 25},
    {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 15},
]

client = anthropic.Anthropic(max_retries=4)

Category = Literal[
    "Models & Products",
    "Research",
    "Funding & Business",
    "Policy & Regulation",
    "Hardware & Infrastructure",
    "Safety & Security",
    "Open Source",
    "Other",
]

# --------------------------------------------------------------------------- schemas


class Candidate(BaseModel):
    headline: str
    summary: str = Field(description="2-3 sentences: what happened, who, key numbers")
    event_date: str = Field(description="YYYY-MM-DD the news was first published/announced")
    category: Category
    source_urls: List[str] = Field(description="URLs found, primary source first")


class CandidateList(BaseModel):
    candidates: List[Candidate]


class Verification(BaseModel):
    verdict: Literal["verified", "unverified", "false", "wrong_date", "not_news"]
    reasoning: str = Field(description="What was checked and what was found")
    headline: str = Field(description="Accurate headline, corrected if needed")
    summary: str = Field(description="2-3 sentences containing only confirmed facts")
    why_it_matters: str = Field(description="One sentence on significance")
    event_date: str
    category: Category
    primary_source_url: Optional[str] = Field(
        description="Official/original source: company post, paper, filing, gov page"
    )
    corroborating_urls: List[str] = Field(
        description="Independent reputable outlets that confirm the story"
    )
    corrections: List[str] = Field(
        description="Claims from the candidate that were wrong or unsupported"
    )
    importance: int = Field(description="1-10: how much this matters to the AI field")


VerifiedItem = Verification


class Ranking(BaseModel):
    ordered_indices: List[int] = Field(
        description="Indices of the chosen items, most important first, no duplicate stories"
    )


# --------------------------------------------------------------------------- prompts

RESEARCH_SYSTEM = """You are a senior AI news researcher. You find real, significant news \
from the AI industry and research world for a single target date. You use web search and \
fetch to find stories; you never rely on memory for news.

What counts:
- Model or product launches/updates from AI labs and major tech companies
- Notable research papers or benchmark results (with a paper, model card or official post)
- Funding rounds, acquisitions, partnerships, earnings items about AI (with amounts)
- Government policy, regulation, lawsuits, court rulings about AI
- Chips, data centers, compute deals
- Safety incidents, security issues, major open-source releases

What does NOT count: opinion pieces, rumours or "sources say" speculation without \
confirmation, listicles, tutorials, SEO content farms, minor vendor press releases, \
stories that were first published on a different date and merely re-covered.

Prefer primary sources (official company blogs/newsrooms, arXiv, GitHub releases, SEC \
filings, government sites) and reputable outlets (Reuters, Bloomberg, AP, FT, WSJ, NYT, \
The Verge, TechCrunch, Ars Technica, Wired, The Information, CNBC, MIT Technology Review)."""

RESEARCH_PROMPT = """Target date: {date} ({weekday}).

Find AI news that was first published or announced on {date}. Cast a wide net across \
the categories in your instructions: search per category and per major company \
(OpenAI, Anthropic, Google/DeepMind, Meta, Microsoft, Apple, Amazon, NVIDIA, xAI, \
Mistral, DeepSeek, Alibaba/Qwen, and others), plus regulators and research.

Return {n} distinct candidate stories, the most significant first. For each: headline, \
2-3 sentence summary with the key facts and numbers, the event date, a category, and the \
source URLs you actually saw (primary source first).
{exclude}
Finish with the full list as JSON in a ```json block of the form \
{{"candidates": [{{"headline": ..., "summary": ..., "event_date": "YYYY-MM-DD", \
"category": ..., "source_urls": [...]}}]}}."""

VERIFY_SYSTEM = """You are a meticulous, skeptical fact-checker for an AI news briefing. \
Your job is to stop anything inaccurate from reaching the reader. You check claims \
against sources using web search and fetch; you never rely on memory for facts about \
recent events.

Rules:
1. Find the PRIMARY source (the company's own announcement, the paper, the filing, the \
court or government document). Fetch it and read it.
2. Find at least ONE INDEPENDENT reputable outlet that reports the same story.
3. Check the date: the story must have first been published/announced on the target \
date (allow for time-zone spill-over of a few hours). Older news re-reported that day \
is "wrong_date".
4. Check every specific claim: names, numbers, amounts, model names, dates. Anything \
you cannot confirm goes in corrections and is left out of the summary.
5. Verdicts:
   - verified: happened, on the target date, confirmed by a primary source AND an \
independent reputable outlet (if there is genuinely no primary source, e.g. a \
regulator leak, two independent reputable outlets are required).
   - unverified: could not get the required confirmation.
   - false: the sources contradict the story.
   - wrong_date: real but not from the target date.
   - not_news: opinion, rumour, tutorial, marketing fluff or trivial.
6. Write the summary using only facts you confirmed. Neutral tone, no hype."""

VERIFY_PROMPT = """Target date: {date}

Fact-check this candidate story:

Headline: {headline}
Summary: {summary}
Claimed date: {event_date}
Category: {category}
URLs given: {urls}

Investigate, then report your verdict, reasoning, corrected headline and summary, why \
it matters, event date, category, primary source URL, corroborating URLs, corrections, \
and an importance score from 1-10 (10 = field-changing, 1 = trivial)."""

RANK_PROMPT = """These fact-checked AI news items are from {date}. Choose the {n} that \
matter most to someone who follows the AI field closely, and order them by importance. \
If two items cover the same underlying story, keep only the better-sourced one. Aim for \
a mix of categories when importance is similar.

{items}"""

STRUCTURE_SYSTEM = """Convert the research notes you are given into the requested \
structure. Copy facts and URLs exactly as they appear in the notes. Do not add any facts, \
URLs or items that are not in the notes."""


# --------------------------------------------------------------------------- Claude calls


def _text_of(message) -> str:
    return "\n".join(b.text for b in message.content if getattr(b, "type", "") == "text")


def run_with_web(system: str, prompt: str) -> Optional[str]:
    """Run one task with server-side web search/fetch. Returns Claude's final text,
    or None if the request was refused."""
    messages = [{"role": "user", "content": prompt}]
    for _ in range(8):  # resume long server-tool turns (pause_turn)
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=64000,
            system=system,
            messages=messages,
            tools=WEB_TOOLS,
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT},
            betas=BETAS,
            fallbacks="default",
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            return None
        if msg.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": msg.content})
            continue
        return _text_of(msg)
    return _text_of(msg)


def structure(notes: str, schema: type[BaseModel]) -> Optional[BaseModel]:
    """Turn free-text notes into a validated pydantic object (no tools, no new facts)."""
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=STRUCTURE_SYSTEM,
        messages=[{"role": "user", "content": notes}],
        output_format=schema,
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
        betas=BETAS,
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        return None
    return resp.parsed_output


def _json_block(text: str, schema: type[BaseModel]) -> Optional[BaseModel]:
    m = re.findall(r"```json\s*(.*?)```", text, re.S)
    if not m:
        return None
    try:
        return schema.model_validate(json.loads(m[-1]))
    except Exception:
        return None


# --------------------------------------------------------------------------- pipeline


def research(date: dt.date, n: int, seen: List[str]) -> List[Candidate]:
    exclude = ""
    if seen:
        listed = "\n".join(f"- {h}" for h in seen)
        exclude = (
            "\nThese stories were already found; do NOT return them again, find "
            f"different ones:\n{listed}\n"
        )
    prompt = RESEARCH_PROMPT.format(
        date=date.isoformat(), weekday=date.strftime("%A"), n=n, exclude=exclude
    )
    text = run_with_web(RESEARCH_SYSTEM, prompt)
    if not text:
        return []
    parsed = _json_block(text, CandidateList) or structure(text, CandidateList)
    return parsed.candidates if parsed else []


def verify(date: dt.date, c: Candidate) -> Optional[VerifiedItem]:
    prompt = VERIFY_PROMPT.format(
        date=date.isoformat(),
        headline=c.headline,
        summary=c.summary,
        event_date=c.event_date,
        category=c.category,
        urls=", ".join(c.source_urls) or "(none)",
    )
    notes = run_with_web(VERIFY_SYSTEM, prompt)
    if not notes:
        return None
    v = structure(f"Fact-check report:\n\n{notes}", Verification)
    if not v:
        return None
    log(f"  [{v.verdict:>10}] {c.headline}")
    # Code-level gates on top of the model's verdict.
    if v.verdict != "verified":
        return None
    if not v.corroborating_urls or (not v.primary_source_url and len(v.corroborating_urls) < 2):
        log(f"  [  rejected] {c.headline}: not enough independent sources")
        return None
    try:
        delta = abs((dt.date.fromisoformat(v.event_date) - date).days)
    except ValueError:
        delta = 99
    if delta > 1:  # allow one day for time-zone spill-over
        log(f"  [  rejected] {c.headline}: dated {v.event_date}")
        return None
    return v


def rank(date: dt.date, items: List[VerifiedItem], n: int) -> List[VerifiedItem]:
    if len(items) <= 1:
        return items
    listing = "\n".join(
        f"[{i}] ({it.category}, importance {it.importance}) {it.headline} :: {it.summary}"
        for i, it in enumerate(items)
    )
    r = structure(RANK_PROMPT.format(date=date.isoformat(), n=n, items=listing), Ranking)
    if not r:
        return sorted(items, key=lambda x: -x.importance)[:n]
    seen, out = set(), []
    for i in r.ordered_indices:
        if 0 <= i < len(items) and i not in seen:
            seen.add(i)
            out.append(items[i])
    return out[:n]


def build_digest(date: dt.date) -> tuple[List[VerifiedItem], dict]:
    verified: List[VerifiedItem] = []
    seen_headlines: List[str] = []
    stats = {"candidates": 0, "verified": 0, "rounds": 0}

    for rnd in range(1, MAX_RESEARCH_ROUNDS + 1):
        stats["rounds"] = rnd
        want = max(TARGET_ITEMS * 2, 20) if rnd == 1 else (TARGET_ITEMS - len(verified)) * 2 + 4
        log(f"Research round {rnd}: looking for ~{want} candidates")
        cands = research(date, want, seen_headlines)
        cands = [c for c in cands if c.headline not in seen_headlines]
        seen_headlines += [c.headline for c in cands]
        stats["candidates"] += len(cands)
        log(f"  {len(cands)} candidates; fact-checking...")

        with cf.ThreadPoolExecutor(max_workers=VERIFY_WORKERS) as pool:
            for res in pool.map(lambda c: _safe_verify(date, c), cands):
                if res:
                    verified.append(res)
        stats["verified"] = len(verified)
        log(f"  {len(verified)} verified so far")
        if len(verified) >= TARGET_ITEMS + 2 or not cands:
            break

    final = rank(date, verified, TARGET_ITEMS)
    return final, stats


def _safe_verify(date, c):
    try:
        return verify(date, c)
    except anthropic.APIError as e:
        log(f"  [     error] {c.headline}: {e.__class__.__name__}")
        return None


# --------------------------------------------------------------------------- output


def render_markdown(date: dt.date, items: List[VerifiedItem], stats: dict) -> str:
    lines = [f"# AI Daily Brief — {date:%A, %B %-d, %Y}", ""]
    for i, it in enumerate(items, 1):
        lines += [
            f"## {i}. {it.headline}",
            f"*{it.category}*",
            "",
            it.summary,
            "",
            f"**Why it matters:** {it.why_it_matters}",
            "",
        ]
        srcs = ([f"[Primary source]({it.primary_source_url})"] if it.primary_source_url else [])
        srcs += [f"[{_domain(u)}]({u})" for u in it.corroborating_urls[:3]]
        lines += ["Sources: " + " · ".join(srcs), ""]
    lines += [_footer(stats, len(items))]
    return "\n".join(lines)


def _footer(stats: dict, n: int) -> str:
    note = (
        f"{stats['candidates']} candidate stories were found; {stats['verified']} passed "
        f"fact-checking (primary source + independent outlet + date check)."
    )
    if n < TARGET_ITEMS:
        note += f" Only {n} items met the bar today; the brief was not padded."
    return note


def _domain(url: str) -> str:
    m = re.match(r"https?://(?:www\.)?([^/]+)", url)
    return m.group(1) if m else url


CSS = """
body{font:17px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:#1a1a1a;background:#fafaf8;margin:0}
.wrap{max-width:720px;margin:0 auto;padding:32px 20px}
h1{font-size:28px;margin:0 0 4px}.sub{color:#666;margin:0 0 28px}
.item{background:#fff;border:1px solid #e6e4df;border-radius:10px;padding:18px 20px;margin:0 0 14px}
.item h2{font-size:19px;margin:0 0 4px;line-height:1.35}
.cat{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#8a6d3b}
.item p{margin:10px 0}.why{color:#444}
.src{font-size:14px}.src a{color:#2557a7;margin-right:10px}
.foot{color:#777;font-size:14px;margin-top:24px}
a{color:#2557a7}
"""


def render_html(date: dt.date, items: List[VerifiedItem], stats: dict, archive_link: str = "") -> str:
    e = html.escape
    parts = []
    for i, it in enumerate(items, 1):
        links = []
        if it.primary_source_url:
            links.append(f'<a href="{e(it.primary_source_url)}">Primary source</a>')
        links += [f'<a href="{e(u)}">{e(_domain(u))}</a>' for u in it.corroborating_urls[:3]]
        parts.append(
            f'<div class="item"><div class="cat">{e(it.category)}</div>'
            f"<h2>{i}. {e(it.headline)}</h2><p>{e(it.summary)}</p>"
            f'<p class="why"><b>Why it matters:</b> {e(it.why_it_matters)}</p>'
            f'<div class="src">{"".join(links)}</div></div>'
        )
    more = f' · <a href="{e(archive_link)}">Archive</a>' if archive_link else ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Daily Brief — {date.isoformat()}</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>AI Daily Brief</h1>
<p class="sub">{date:%A, %B %-d, %Y} · {len(items)} fact-checked stories{more}</p>
{''.join(parts)}<p class="foot">{e(_footer(stats, len(items)))}</p></div></body></html>"""


def write_archive(date: dt.date, items, stats) -> None:
    ARCHIVE_DIR.mkdir(exist_ok=True)
    (ARCHIVE_DIR / f"{date}.md").write_text(render_markdown(date, items, stats))
    (ARCHIVE_DIR / f"{date}.json").write_text(
        json.dumps({"date": str(date), "stats": stats,
                    "items": [i.model_dump() for i in items]}, indent=2)
    )
    (ARCHIVE_DIR / f"{date}.html").write_text(render_html(date, items, stats, "./"))
    days = sorted((p.stem for p in ARCHIVE_DIR.glob("*.html") if p.stem != "index"), reverse=True)
    rows = "".join(f'<li><a href="{d}.html">{d}</a></li>' for d in days)
    (ARCHIVE_DIR / "index.html").write_text(
        f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Daily Brief — Archive</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>AI Daily Brief</h1><p class="sub">Archive</p>
<ul>{rows}</ul></div></body></html>"""
    )
    log(f"Wrote archive to {ARCHIVE_DIR}")


def send_email(date: dt.date, items, stats) -> None:
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("EMAIL_TO")
    if not (host and to):
        log("SMTP_HOST / EMAIL_TO not set; skipping email")
        return
    user = os.environ.get("SMTP_USER", "")
    port = int(os.environ.get("SMTP_PORT") or "465")
    msg = EmailMessage()
    msg["Subject"] = f"AI Daily Brief — {date:%b %-d}: {len(items)} verified stories"
    msg["From"] = os.environ.get("EMAIL_FROM", user)
    msg["To"] = to
    msg.set_content(render_markdown(date, items, stats))
    msg.add_alternative(render_html(date, items, stats, os.environ.get("ARCHIVE_URL", "")), subtype="html")
    if port == 465:
        with smtplib.SMTP_SSL(host, port) as s:
            s.login(user, os.environ["SMTP_PASSWORD"])
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, port) as s:
            s.starttls()
            s.login(user, os.environ["SMTP_PASSWORD"])
            s.send_message(msg)
    log(f"Emailed {to}")


def log(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default: yesterday in DIGEST_TZ)")
    ap.add_argument("--no-email", action="store_true")
    ap.add_argument("--no-archive", action="store_true")
    a = ap.parse_args()

    date = (dt.date.fromisoformat(a.date) if a.date
            else dt.datetime.now(TZ).date() - dt.timedelta(days=1))
    log(f"Building AI brief for {date} with {MODEL} (effort {EFFORT})")

    items, stats = build_digest(date)
    log(f"Final: {len(items)} items")
    if not items:
        log("No verified items; nothing sent.")
        return 1

    if not a.no_archive:
        write_archive(date, items, stats)
    if not a.no_email:
        send_email(date, items, stats)
    print(render_markdown(date, items, stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
