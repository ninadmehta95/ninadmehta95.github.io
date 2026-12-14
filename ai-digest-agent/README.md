# AI Daily Brief agent

Every morning this agent finds what happened in AI the day before. It fact-checks each story and emails you the 10 most important verified items. A copy of each brief is also saved under `ai-digest/` on this site.

## How it works

1. **Research.** Claude searches the web for AI news first published on the target date. It covers models and products, research, funding, policy, chips, safety and open source, and returns about 20 candidate stories.
2. **Fact-check.** Each candidate goes to a separate, skeptical fact-checking call, which:
   - fetches the **primary source** (company post, paper, filing, government page)
   - finds at least one **independent reputable outlet** reporting the same thing
   - checks the **date**, so older news re-reported yesterday is dropped
   - checks names, numbers and amounts, then rewrites the summary using only confirmed facts

   The code then applies hard rules on top of Claude's verdict: the story must be marked "verified", must have an independent source, and must be dated within a day of the target date.
3. **Select.** Duplicates are removed and the 10 most important stories are kept. If fewer than 10 pass, another research round looks for different stories (up to 3 rounds). **The brief is never padded with unverified items.** If only 8 stories pass, you get 8, and the footer says so.
4. **Deliver.** You get an HTML + plain-text email, and `ai-digest/YYYY-MM-DD.{html,md,json}` is committed to the repo.

## Setup (one time)

In the GitHub repo, go to **Settings → Secrets and variables → Actions**.

**Secrets:**

| Name | Value |
|---|---|
| `ANTHROPIC_API_KEY` | A key from https://platform.claude.com (Settings → API keys) |
| `SMTP_HOST` | `smtp.gmail.com` |
| `SMTP_PORT` | `465` |
| `SMTP_USER` | your Gmail address |
| `SMTP_PASSWORD` | a Gmail **App Password** (Google Account → Security → 2-Step Verification → App passwords), not your normal password |
| `EMAIL_TO` | where the brief should go |

**Variables (optional):**

| Name | Example | Purpose |
|---|---|---|
| `DIGEST_TZ` | `Asia/Kolkata` | Defines "yesterday" (default UTC) |
| `ARCHIVE_URL` | `https://ninadmehta95.github.io/ai-digest/` | Archive link in the email |

Then go to **Actions → AI Daily Brief → Run workflow** to test it right away.

## Schedule

`.github/workflows/ai-digest.yml` runs at 06:17 UTC daily. Cron times are always in UTC, so edit the `cron` line to move the run time. A run takes about 10–30 minutes.

## Run locally

```bash
pip install -r ai-digest-agent/requirements.txt
```

```bash
export ANTHROPIC_API_KEY=...
```

```bash
python ai-digest-agent/agent.py --no-email --date 2026-12-13
```

## Tuning (environment variables)

| Variable | Default | |
|---|---|---|
| `DIGEST_MODEL` | `claude-opus-5-5` | Model for every step |
| `DIGEST_EFFORT` | `high` | `medium` is cheaper and faster but checks less deeply |
| `DIGEST_ITEMS` | `10` | Items per brief |
| `DIGEST_MAX_ROUNDS` | `3` | Maximum research rounds |
| `DIGEST_VERIFY_WORKERS` | `4` | Fact-checks run in parallel |

## Cost

Each run makes about 20–30 Claude calls with web search, mostly for fact-checking. Expect a few US dollars per day at the defaults: tokens plus web searches at $10 per 1,000. Lowering `DIGEST_EFFORT` to `medium` reduces the cost.
