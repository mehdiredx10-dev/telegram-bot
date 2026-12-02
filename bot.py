"""
Safest-pick football bot for Telegram.

Send it a match ("Arsenal vs Chelsea") or a coupon (one match per line).
It estimates each outcome's probability with a Poisson goals model built from
this season's results (football-data.org) and replies with the safest options.

Setup
  1. pip install -r requirements.txt
  2. Create a bot with @BotFather and copy the token.
  3. Get a free key at https://www.football-data.org/client/register
  4. export TELEGRAM_BOT_TOKEN=...   export FOOTBALL_DATA_KEY=...
     (or put both in a .env file next to this script)
  5. python bot.py
"""
import difflib
import html
import math
import os
import re
import time
import unicodedata
from collections import defaultdict
from datetime import date, timedelta

import httpx

API = "https://api.football-data.org/v4"
SHRINK = 2.0          # pseudo-matches pulling team ratings toward the league average
MAX_SAFE_P = 0.90     # above this the price is too small to be worth a bet
_cache = {}


# ---------- data ----------
async def api_get(path, params=None, ttl=3600):
    key = (path, tuple(sorted((params or {}).items())))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(
            API + path,
            params=params,
            headers={"X-Auth-Token": os.environ["FOOTBALL_DATA_KEY"]},
        )
    if r.status_code == 429:
        raise RuntimeError("The data provider’s rate limit was reached. Try again in a minute.")
    if r.status_code in (401, 403):
        raise RuntimeError("The data provider rejected the request. Check your API key and plan.")
    r.raise_for_status()
    data = r.json()
    _cache[key] = (time.time(), data)
    return data


async def upcoming_matches():
    start = date.today()
    data = await api_get(
        "/matches",
        {"dateFrom": start.isoformat(), "dateTo": (start + timedelta(days=9)).isoformat()},
        ttl=900,
    )
    return [m for m in data.get("matches", []) if m["status"] in ("SCHEDULED", "TIMED")]


# ---------- team name matching ----------
def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|afc|sc|ac|as|ssc|club|de|the)\b", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def name_score(query, team):
    q = norm(query)
    best = 0.0
    for cand in (team.get("name"), team.get("shortName"), team.get("tla")):
        if not cand:
            continue
        c = norm(cand)
        score = difflib.SequenceMatcher(None, q, c).ratio()
        qt, ct = q.split(), c.split()
        if qt and all(any(w.startswith(t) for w in ct) for t in qt):
            score = max(score, 0.9)
        best = max(best, score)
    return best


def find_match(home_q, away_q, matches):
    best, best_score = None, 0.0
    for m in matches:
        a = name_score(home_q, m["homeTeam"])
        b = name_score(away_q, m["awayTeam"])
        if min(a, b) >= 0.6 and a + b > best_score:
            best, best_score = m, a + b
    return best


# ---------- model ----------
def build_stats(finished):
    st = defaultdict(lambda: dict(hf=0, ha=0, hn=0, af=0, aa=0, an=0))
    hg = ag = n = 0
    for m in finished:
        ft = m["score"]["fullTime"]
        h, a = ft["home"], ft["away"]
        if h is None or a is None:
            continue
        hid, aid = m["homeTeam"]["id"], m["awayTeam"]["id"]
        st[hid]["hf"] += h; st[hid]["ha"] += a; st[hid]["hn"] += 1
        st[aid]["af"] += a; st[aid]["aa"] += h; st[aid]["an"] += 1
        hg += h; ag += a; n += 1
    if n == 0:
        return st, 1.5, 1.2
    return st, max(hg / n, 0.3), max(ag / n, 0.3)


def expected_goals(st, avg_h, avg_a, hid, aid):
    h, a, k = st[hid], st[aid], SHRINK
    att_h = (h["hf"] + k * avg_h) / ((h["hn"] + k) * avg_h)
    def_a = (a["aa"] + k * avg_h) / ((a["an"] + k) * avg_h)
    att_a = (a["af"] + k * avg_a) / ((a["an"] + k) * avg_a)
    def_h = (h["ha"] + k * avg_a) / ((h["hn"] + k) * avg_a)
    return avg_h * att_h * def_a, avg_a * att_a * def_h


def pmf(lam, n=11):
    return [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(n)]


def market_probs(lh, la, home, away):
    ph, pa = pmf(lh), pmf(la)
    w = d = l = o15 = o25 = o35 = btts = total = 0.0
    for i, pi in enumerate(ph):
        for j, pj in enumerate(pa):
            p = pi * pj
            total += p
            if i > j: w += p
            elif i == j: d += p
            else: l += p
            if i + j >= 2: o15 += p
            if i + j >= 3: o25 += p
            if i + j >= 4: o35 += p
            if i > 0 and j > 0: btts += p
    w, d, l, o15, o25, o35, btts = (x / total for x in (w, d, l, o15, o25, o35, btts))
    return {
        f"{home} to win": w,
        "Draw": d,
        f"{away} to win": l,
        f"{home} or draw (1X)": w + d,
        f"Draw or {away} (X2)": d + l,
        "Either team wins (12)": w + l,
        "Over 1.5 goals": o15,
        "Under 3.5 goals": 1 - o35,
        "Over 2.5 goals": o25,
        "Under 2.5 goals": 1 - o25,
        "Both teams score": btts,
        "Not both teams score": 1 - btts,
    }


async def analyze(match):
    code = match["competition"]["code"]
    data = await api_get(f"/competitions/{code}/matches", {"status": "FINISHED"}, ttl=6 * 3600)
    st, avg_h, avg_a = build_stats(data.get("matches", []))
    hid, aid = match["homeTeam"]["id"], match["awayTeam"]["id"]
    lh, la = expected_goals(st, avg_h, avg_a, hid, aid)
    home = match["homeTeam"].get("shortName") or match["homeTeam"]["name"]
    away = match["awayTeam"].get("shortName") or match["awayTeam"]["name"]
    probs = market_probs(lh, la, home, away)
    base = market_probs(avg_h, avg_a, home, away)  # what an average match looks like
    # Rank by safety, boosted by how much safer this match is than an average one,
    # so the picks differ from match to match instead of always being the same goal lines.
    ranked = sorted(
        ((n, p) for n, p in probs.items() if 0.60 <= p <= MAX_SAFE_P),
        key=lambda x: -(2 * x[1] - base[x[0]]),
    )
    picks = ranked[:3] or sorted(probs.items(), key=lambda x: -x[1])[:3]
    hs, aw = st[hid], st[aid]
    form = dict(
        home=(hs["hf"] / hs["hn"], hs["ha"] / hs["hn"], hs["hn"]) if hs["hn"] else None,
        away=(aw["af"] / aw["an"], aw["aa"] / aw["an"], aw["an"]) if aw["an"] else None,
    )
    sample = min(hs["hn"], aw["an"])
    return dict(match=match, home=home, away=away, lh=lh, la=la, picks=picks,
                probs=probs, form=form, sample=sample,
                top=max(probs.items(), key=lambda x: x[1]))


# ---------- formatting ----------
def format_result(r):
    m = r["match"]
    when = m["utcDate"][:16].replace("T", " ")
    lines = [
        f"⚽ <b>{html.escape(r['home'])} vs {html.escape(r['away'])}</b>",
        f"{html.escape(m['competition']['name'])}, {when} UTC",
        f"Expected goals: {r['lh']:.1f} to {r['la']:.1f}",
        "Win / draw / win: "
        + " / ".join(f"{r['probs'][k]:.0%}" for k in (f"{r['home']} to win", "Draw", f"{r['away']} to win")),
    ]
    for side, team, label in (("home", r["home"], "at home"), ("away", r["away"], "away")):
        f = r["form"][side]
        if f:
            lines.append(f"{html.escape(team)} {label}: scores {f[0]:.1f}, concedes {f[1]:.1f} ({f[2]} played)")
    lines += ["", "<b>Safest options</b>"]
    for i, (name, p) in enumerate(r["picks"], 1):
        lines.append(f"{i}. {html.escape(name)}: {p:.0%} (fair odds {1 / p:.2f})")
    if r["top"][1] > MAX_SAFE_P:
        lines.append(f"Near-certain: {html.escape(r['top'][0])} ({r['top'][1]:.0%}), but it pays almost nothing.")
    lines.append("")
    lines.append("Only worth taking if 1xbet pays more than the fair odds.")
    if r["sample"] == 0:
        lines.append("⚠️ No season results were loaded for these teams, so these numbers are just league averages.")
    elif r["sample"] < 6:
        lines.append("⚠️ Few matches played by these teams in this competition, so treat this as rough.")
    return "\n".join(lines)


def format_coupon(results):
    prob = 1.0
    lines = ["<b>Coupon summary</b>"]
    for r in results:
        name, p = r["picks"][0]
        prob *= p
        lines.append(f"• {html.escape(r['home'])} vs {html.escape(r['away'])}: {html.escape(name)} ({p:.0%})")
    lines.append("")
    lines.append(f"Chance all {len(results)} win: {prob:.0%} (fair odds {1 / prob:.2f})")
    lines.append("Every extra pick makes the coupon riskier. One miss loses the whole bet.")
    return "\n".join(lines)


# ---------- telegram ----------
SPLIT = re.compile(r"\s+(?:vs\.?|v|-|–|—)\s+", re.I)

HELP = (
    "Send me a match or a coupon and I’ll pick the safest options.\n\n"
    "One match: <code>Arsenal vs Chelsea</code>\n"
    "A coupon: one match per line (up to 8)\n\n"
    "I cover the matches in the next 9 days from the major leagues and the Champions League. "
    "Probabilities come from a statistical model, not a guarantee."
)


async def start(update, context):
    await update.message.reply_text(HELP, parse_mode="HTML")


async def on_text(update, context):
    lines = [l.strip() for l in update.message.text.splitlines() if l.strip()][:8]
    try:
        matches = await upcoming_matches()
    except Exception as e:
        await update.message.reply_text(f"Couldn’t load fixtures: {e}")
        return
    results = []
    for line in lines:
        parts = SPLIT.split(line)
        if len(parts) != 2:
            await update.message.reply_text(f"Couldn’t read “{line}”. Use the format Team A vs Team B.")
            continue
        m = find_match(parts[0], parts[1], matches)
        if not m:
            await update.message.reply_text(
                f"No upcoming match found for “{line}” in the next 9 days. Check the team names."
            )
            continue
        try:
            r = await analyze(m)
        except Exception as e:
            await update.message.reply_text(f"Couldn’t analyze “{line}”: {e}")
            continue
        results.append(r)
        await update.message.reply_text(format_result(r), parse_mode="HTML")
    if len(results) > 1:
        await update.message.reply_text(format_coupon(results), parse_mode="HTML")


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from telegram.ext import Application, CommandHandler, MessageHandler, filters

    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()


if __name__ == "__main__":
    main()
