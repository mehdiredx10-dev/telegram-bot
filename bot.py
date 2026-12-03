"""
Football "safest pick" Telegram bot, v2.

Send a match ("Arsenal vs Chelsea"), a coupon (one match per line) or a photo
of a coupon. The bot estimates every outcome's probability with a goals model
(recent matches count more, low scores corrected) and replies with the safest
options. Add 1xbet's three 1X2 odds after a match to check if they are worth it.

Environment variables
  TELEGRAM_BOT_TOKEN   required, from @BotFather
  FOOTBALL_DATA_KEY    required, free key from football-data.org
  ANTHROPIC_API_KEY    optional, lets the bot read coupon photos
  ALLOWED_USER_IDS     optional, comma-separated Telegram IDs allowed to use it
  CLAUDE_MODEL         optional, model used for photos (default claude-haiku-5-5)
"""
import asyncio
import base64
import difflib
import html
import logging
import math
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import httpx

log = logging.getLogger("bot")

FD_API = "https://api.football-data.org/v4"
CLAUDE_API = "https://api.anthropic.com/v1/messages"
SHRINK = 1.5            # pseudo-matches pulling team ratings toward the league average
HALF_LIFE_DAYS = 75.0   # a match this old counts half as much as one played today
RHO = -0.08             # Dixon-Coles correction for low-scoring results
MIN_P, MAX_SAFE_P = 0.60, 0.90
CALLS_PER_MIN = 8       # the free data plan allows 10
MAX_LINES = 8

_cache = {}
_calls = deque()
_rl_lock = None


class DataError(Exception):
    """An error whose message is safe to show to the user."""


def esc(s):
    return html.escape(str(s))


# ---------- data provider ----------
def _lock():
    global _rl_lock
    if _rl_lock is None:
        _rl_lock = asyncio.Lock()
    return _rl_lock


async def _throttle():
    async with _lock():
        while True:
            now = time.monotonic()
            while _calls and now - _calls[0] > 60:
                _calls.popleft()
            if len(_calls) < CALLS_PER_MIN:
                _calls.append(now)
                return
            await asyncio.sleep(max(0.5, 60 - (now - _calls[0]) + 0.1))


async def api_get(path, params=None, ttl=3600):
    key = (path, tuple(sorted((params or {}).items())))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    headers = {"X-Auth-Token": os.environ["FOOTBALL_DATA_KEY"]}
    last = DataError("The data provider isn’t responding. Try again in a minute.")
    for attempt in range(3):
        await _throttle()
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                r = await client.get(FD_API + path, params=params, headers=headers)
        except httpx.HTTPError:
            await asyncio.sleep(2)
            continue
        if r.status_code == 429:
            last = DataError("The data provider’s rate limit was reached. Try again in a minute.")
            await asyncio.sleep(15 * (attempt + 1))
            continue
        if r.status_code == 401:
            raise DataError("The football-data.org key was rejected. Check FOOTBALL_DATA_KEY.")
        if r.status_code == 403:
            raise DataError("That competition isn’t included in the free data plan.")
        if r.status_code >= 500:
            await asyncio.sleep(3)
            continue
        if r.status_code != 200:
            raise DataError(f"The data provider returned an error ({r.status_code}).")
        data = r.json()
        _cache[key] = (time.time(), data)
        return data
    if hit:
        return hit[1]  # stale data is better than none
    raise last


def parse_dt(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


async def upcoming_matches():
    start = datetime.now(timezone.utc).date()
    data = await api_get(
        "/matches",
        {"dateFrom": start.isoformat(), "dateTo": (start + timedelta(days=9)).isoformat()},
        ttl=900,
    )
    return [m for m in data.get("matches", []) if m.get("status") in ("SCHEDULED", "TIMED")]


# ---------- reading user input ----------
ODDS3 = re.compile(r"(\d+[.,]\d+)\s+(\d+[.,]\d+)\s+(\d+[.,]\d+)\s*$")
SEP = re.compile(r"\s+(?:vs\.?|v\.?|x|-|–|—)\s+", re.I)


def parse_line(line):
    """'Team A vs Team B [odds1 oddsX odds2]' -> (home, away, odds or None)."""
    line = line.strip()
    odds = None
    m = ODDS3.search(line)
    if m:
        vals = [float(x.replace(",", ".")) for x in m.groups()]
        if all(1.01 <= v <= 100 for v in vals):
            odds = vals
            line = line[: m.start()]
    line = re.sub(r"^\s*\d+\s*[.)]\s*", "", line)
    line = re.sub(r"^[^\w]+", "", line)
    line = line.strip(" |:@-–—\t")
    parts = SEP.split(line)
    if len(parts) != 2:
        return None
    home, away = parts[0].strip(), parts[1].strip()
    if len(home) < 2 or len(away) < 2:
        return None
    return home, away, odds


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|afc|sc|ac|as|ssc|club|de|the)\b", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


ALIASES = {"utd": "united", "spurs": "tottenham", "wolves": "wolverhampton", "barca": "barcelona",
           "psg": "paris saint germain", "gunners": "arsenal", "inter": "internazionale", "juve": "juventus"}


def name_score(query, team):
    q = " ".join(ALIASES.get(t, t) for t in norm(query).split())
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
    """Best fixture for the two names, trying both orders. -> (match, swapped) or None."""
    best, best_score, best_swapped = None, 0.0, False
    for m in matches:
        a = name_score(home_q, m["homeTeam"])
        b = name_score(away_q, m["awayTeam"])
        if min(a, b) >= 0.6 and a + b > best_score:
            best, best_score, best_swapped = m, a + b, False
        a = name_score(away_q, m["homeTeam"])
        b = name_score(home_q, m["awayTeam"])
        if min(a, b) >= 0.6 and a + b > best_score:
            best, best_score, best_swapped = m, a + b, True
    return (best, best_swapped) if best else None


# ---------- model ----------
def build_stats(finished, now=None):
    now = now or datetime.now(timezone.utc)
    st = defaultdict(lambda: dict(hf=0.0, ha=0.0, hn=0.0, af=0.0, aa=0.0, an=0.0, hc=0, ac=0))
    form = defaultdict(list)
    rows = []
    for m in finished:
        ft = (m.get("score") or {}).get("fullTime") or {}
        h, a = ft.get("home"), ft.get("away")
        if h is None or a is None:
            continue
        rows.append((parse_dt(m.get("utcDate", "")) or now, m, h, a))
    rows.sort(key=lambda r: r[0])
    hg = ag = n = 0.0
    for d, m, h, a in rows:
        w = 0.5 ** (max((now - d).total_seconds() / 86400, 0.0) / HALF_LIFE_DAYS)
        hid, aid = m["homeTeam"]["id"], m["awayTeam"]["id"]
        st[hid]["hf"] += w * h; st[hid]["ha"] += w * a; st[hid]["hn"] += w; st[hid]["hc"] += 1
        st[aid]["af"] += w * a; st[aid]["aa"] += w * h; st[aid]["an"] += w; st[aid]["ac"] += 1
        hg += w * h; ag += w * a; n += w
        form[hid].append("W" if h > a else "D" if h == a else "L")
        form[aid].append("W" if a > h else "D" if a == h else "L")
    if n == 0:
        return st, form, 1.5, 1.2
    return st, form, max(hg / n, 0.3), max(ag / n, 0.3)


def expected_goals(st, avg_h, avg_a, hid, aid):
    h, a, k = st[hid], st[aid], SHRINK
    att_h = (h["hf"] + k * avg_h) / ((h["hn"] + k) * avg_h)
    def_a = (a["aa"] + k * avg_h) / ((a["an"] + k) * avg_h)
    att_a = (a["af"] + k * avg_a) / ((a["an"] + k) * avg_a)
    def_h = (h["ha"] + k * avg_a) / ((h["hn"] + k) * avg_a)
    clamp = lambda x: min(max(x, 0.2), 4.5)
    return clamp(avg_h * att_h * def_a), clamp(avg_a * att_a * def_h)


def pmf(lam, n=11):
    return [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(n)]


def tau(i, j, lh, la):
    if i == 0 and j == 0: return 1 - lh * la * RHO
    if i == 0 and j == 1: return 1 + lh * RHO
    if i == 1 and j == 0: return 1 + la * RHO
    if i == 1 and j == 1: return 1 - RHO
    return 1.0


def market_probs(lh, la, home, away):
    ph, pa = pmf(lh), pmf(la)
    w = d = l = o15 = o25 = o35 = btts = total = 0.0
    for i, pi in enumerate(ph):
        for j, pj in enumerate(pa):
            p = pi * pj * tau(i, j, lh, la)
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


def confidence(sample):
    return "High" if sample >= 12 else "Medium" if sample >= 6 else "Low"


async def analyze(match, odds=None, swapped=False):
    code = (match.get("competition") or {}).get("code")
    if not code:
        raise DataError("That match has no competition data.")
    data = await api_get(f"/competitions/{code}/matches", {"status": "FINISHED"}, ttl=6 * 3600)
    st, form, avg_h, avg_a = build_stats(data.get("matches", []))
    hid, aid = match["homeTeam"]["id"], match["awayTeam"]["id"]
    lh, la = expected_goals(st, avg_h, avg_a, hid, aid)
    home = match["homeTeam"].get("shortName") or match["homeTeam"]["name"]
    away = match["awayTeam"].get("shortName") or match["awayTeam"]["name"]
    probs = market_probs(lh, la, home, away)
    base = market_probs(avg_h, avg_a, home, away)  # an average match in this league
    # Pick by safety, boosted by how much safer this match is than an average one,
    # so the picks differ from match to match.
    ranked = sorted(
        ((n, p) for n, p in probs.items() if MIN_P <= p <= MAX_SAFE_P),
        key=lambda x: -(2 * x[1] - base[x[0]]),
    )[:3] or sorted(probs.items(), key=lambda x: -x[1])[:3]
    picks = sorted(ranked, key=lambda x: -x[1])
    n_home = st[hid]["hc"] + st[hid]["ac"]
    n_away = st[aid]["hc"] + st[aid]["ac"]
    sample = min(n_home, n_away)
    return dict(
        match=match, home=home, away=away, lh=lh, la=la, probs=probs, picks=picks,
        top=max(probs.items(), key=lambda x: x[1]), swapped=swapped,
        odds=odds, n_home=n_home, n_away=n_away, sample=sample, conf=confidence(sample),
        hform="".join(form[hid][-5:]) or "n/a", aform="".join(form[aid][-5:]) or "n/a",
    )


# ---------- formatting ----------
def value_block(r):
    keys = [f"{r['home']} to win", "Draw", f"{r['away']} to win"]
    names = [r["home"], "Draw", r["away"]]
    out = ["", "<b>Your 1xbet odds</b>"]
    best = None
    for nm, k, od in zip(names, keys, r["odds"]):
        p = r["probs"][k]
        ev = p * od - 1
        out.append(f"{esc(nm)} @ {od:.2f}: chance {p:.0%}, expected return {ev:+.0%}")
        if best is None or ev > best[1]:
            best = (nm, ev, od)
    margin = sum(1 / x for x in r["odds"]) - 1
    out.append(f"1xbet margin on this market: {margin:.1%}")
    if best[1] >= 0.05:
        out.append(f"Best value: {esc(best[0])} @ {best[2]:.2f} (model estimate, not a guarantee).")
    else:
        out.append("No value at these odds. Skip the 1X2 bet.")
    return out


def format_result(r):
    m = r["match"]
    dt = parse_dt(m.get("utcDate", ""))
    when = dt.strftime("%a %d %b, %H:%M UTC") if dt else ""
    comp = esc((m.get("competition") or {}).get("name", ""))
    sub = f"{comp}, {when}" + (" (home/away order corrected)" if r["swapped"] else "")
    pr = r["probs"]
    lines = [
        f"⚽ <b>{esc(r['home'])} vs {esc(r['away'])}</b>",
        sub,
        f"Expected goals: {r['lh']:.1f} to {r['la']:.1f}",
        f"Win / draw / win: {pr[r['home'] + ' to win']:.0%} / {pr['Draw']:.0%} / {pr[r['away'] + ' to win']:.0%}",
        f"Form (last 5): {esc(r['home'])} {r['hform']}, {esc(r['away'])} {r['aform']}",
        f"Data confidence: {r['conf']} ({r['n_home']} and {r['n_away']} matches played)",
        "",
        "<b>Safest options</b>",
    ]
    for i, (name, p) in enumerate(r["picks"], 1):
        lines.append(f"{i}. {esc(name)}: {p:.0%} (fair odds {1 / p:.2f})")
    if r["top"][1] > MAX_SAFE_P:
        lines.append(f"Near-certain: {esc(r['top'][0])} ({r['top'][1]:.0%}), but it pays almost nothing.")
    if r["odds"]:
        lines += value_block(r)
    else:
        lines += ["", "Only worth taking if 1xbet pays more than the fair odds."]
    if r["sample"] == 0:
        lines.append("⚠️ No season results were loaded for these teams, so this is just a league average.")
    elif r["sample"] < 6:
        lines.append("⚠️ Few matches played so far, so treat this as rough.")
    return "\n".join(lines)


def format_coupon(results):
    legs = [(r, r["picks"][0]) for r in results]
    prob = math.prod(p for _, (_, p) in legs)
    lines = ["<b>Coupon summary</b>"]
    for r, (name, p) in legs:
        lines.append(f"• {esc(r['home'])} vs {esc(r['away'])}: {esc(name)} ({p:.0%})")
    lines += ["", f"Chance all {len(legs)} win: {prob:.0%} (fair odds {1 / prob:.2f})"]
    if len(legs) >= 3:
        wr, (_, wp) = min(legs, key=lambda x: x[1][1])
        lines.append(
            f"Weakest leg: {esc(wr['home'])} vs {esc(wr['away'])} ({wp:.0%}). "
            f"Without it the chance rises to {prob / wp:.0%}."
        )
    lines.append("Every extra pick adds risk, and one miss loses the whole coupon.")
    return "\n".join(lines)


def format_best(results, scanned, skipped):
    lines = [f"<b>Safest picks, next 48 hours</b> ({scanned} matches scanned)"]
    for i, r in enumerate(results, 1):
        name, p = r["picks"][0]
        dt = parse_dt(r["match"].get("utcDate", ""))
        when = dt.strftime("%a %H:%M UTC") if dt else ""
        lines.append(
            f"\n{i}. <b>{esc(r['home'])} vs {esc(r['away'])}</b> ({when})\n"
            f"{esc(name)}: {p:.0%}, fair odds {1 / p:.2f}, confidence {r['conf']}"
        )
    if skipped:
        lines.append(f"\n{skipped} match(es) skipped because there wasn’t enough data.")
    lines.append("\nSend any match by name for the full breakdown.")
    return "\n".join(lines)


HELP = (
    "Send me a match or a coupon and I’ll pick the safest options.\n\n"
    "One match: <code>Arsenal vs Chelsea</code>\n"
    "A coupon: one match per line (up to 8)\n"
    "Check value: add 1xbet’s 1X2 odds, like <code>Arsenal vs Chelsea 1.85 3.60 4.20</code>\n"
    "A photo of a coupon also works if the owner added a photo-reading key.\n\n"
    "/best shows the safest picks in the next 48 hours\n"
    "/matches lists upcoming fixtures\n\n"
    "I cover the major leagues and the Champions League. "
    "Probabilities come from a statistical model, not a guarantee."
)


# ---------- telegram plumbing ----------
def split_text(t, limit=3800):
    out, cur = [], ""
    for line in t.split("\n"):
        if cur and len(cur) + len(line) + 1 > limit:
            out.append(cur)
            cur = ""
        cur += ("\n" if cur else "") + line
    if cur:
        out.append(cur)
    return out or [t]


async def send(update, text):
    msg = update.effective_message
    if msg is None:
        return
    for chunk in split_text(text):
        try:
            await msg.reply_text(chunk, parse_mode="HTML")
        except Exception:
            try:
                await msg.reply_text(re.sub(r"<[^>]+>", "", html.unescape(chunk)))
            except Exception:
                log.exception("Could not send a message")


async def typing(update, context):
    try:
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    except Exception:
        pass


def allowed(update):
    ids = [x for x in os.environ.get("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if x]
    if not ids:
        return True
    user = update.effective_user
    return bool(user) and str(user.id) in ids


async def process_lines(update, context, lines):
    await typing(update, context)
    try:
        matches = await upcoming_matches()
    except DataError as e:
        await send(update, f"Couldn’t load fixtures: {esc(e)}")
        return
    except Exception:
        log.exception("fixtures failed")
        await send(update, "Couldn’t load fixtures right now. Try again in a minute.")
        return
    results, readable = [], 0
    for line in lines[:MAX_LINES]:
        parsed = parse_line(line)
        if not parsed:
            await send(update, f"Couldn’t read “{esc(line)}”. Use the format Team A vs Team B.")
            continue
        readable += 1
        home_q, away_q, odds = parsed
        found = find_match(home_q, away_q, matches)
        if not found:
            await send(update, f"No upcoming match found for “{esc(home_q)} vs {esc(away_q)}” in the next 9 days. "
                               "Check the team names, or send /matches to see the fixtures.")
            continue
        m, swapped = found
        if swapped and odds:
            odds = [odds[2], odds[1], odds[0]]
        try:
            await typing(update, context)
            r = await analyze(m, odds, swapped)
            text = format_result(r)
        except DataError as e:
            await send(update, f"Couldn’t analyze “{esc(home_q)} vs {esc(away_q)}”: {esc(e)}")
            continue
        except Exception:
            log.exception("analysis failed for %s", line)
            await send(update, f"Couldn’t analyze “{esc(home_q)} vs {esc(away_q)}”. Try again in a minute.")
            continue
        results.append(r)
        await send(update, text)
    if len(results) > 1:
        await send(update, format_coupon(results))
    if lines[MAX_LINES:]:
        await send(update, f"I only read the first {MAX_LINES} lines.")
    if readable == 0 and len(lines) == 1:
        await send(update, HELP)


async def start(update, context):
    if allowed(update):
        await send(update, HELP)


async def my_id(update, context):
    user = update.effective_user
    if user:
        await send(update, f"Your Telegram ID: <code>{user.id}</code>")


async def matches_cmd(update, context):
    if not allowed(update):
        return
    await typing(update, context)
    try:
        matches = await upcoming_matches()
    except DataError as e:
        await send(update, f"Couldn’t load fixtures: {esc(e)}")
        return
    except Exception:
        log.exception("matches failed")
        await send(update, "Couldn’t load fixtures right now. Try again in a minute.")
        return
    matches.sort(key=lambda m: m.get("utcDate", ""))
    if not matches:
        await send(update, "No upcoming matches found in the competitions I cover.")
        return
    lines = ["<b>Upcoming matches</b>"]
    for m in matches[:15]:
        dt = parse_dt(m.get("utcDate", ""))
        when = dt.strftime("%a %d %b %H:%M") if dt else ""
        h = m["homeTeam"].get("shortName") or m["homeTeam"]["name"]
        a = m["awayTeam"].get("shortName") or m["awayTeam"]["name"]
        code = (m.get("competition") or {}).get("code", "")
        lines.append(f"{when}  {esc(h)} vs {esc(a)} ({esc(code)})")
    await send(update, "\n".join(lines))


async def best_cmd(update, context):
    if not allowed(update):
        return
    await typing(update, context)
    try:
        matches = await upcoming_matches()
    except DataError as e:
        await send(update, f"Couldn’t load fixtures: {esc(e)}")
        return
    except Exception:
        log.exception("best failed")
        await send(update, "Couldn’t load fixtures right now. Try again in a minute.")
        return
    cutoff = datetime.now(timezone.utc) + timedelta(hours=48)
    soon = sorted(
        (m for m in matches if (parse_dt(m.get("utcDate", "")) or cutoff) <= cutoff),
        key=lambda m: m.get("utcDate", ""),
    )[:12]
    if not soon:
        await send(update, "No matches found in the next 48 hours in the competitions I cover.")
        return
    await send(update, f"Scanning {len(soon)} matches. This can take up to a minute.")
    results, skipped = [], 0
    for m in soon:
        await typing(update, context)
        try:
            r = await analyze(m)
        except Exception as e:
            if not isinstance(e, DataError):
                log.exception("analysis failed in /best")
            skipped += 1
            continue
        if r["sample"] < 6:
            skipped += 1
            continue
        results.append(r)
    results.sort(key=lambda r: -r["picks"][0][1])
    if not results:
        await send(update, "Not enough data to rank these matches yet. Try again later.")
        return
    await send(update, format_best(results[:5], len(soon), skipped))


async def claude_extract(image_bytes):
    body = {
        "model": os.environ.get("CLAUDE_MODEL") or "claude-haiku-5-5",
        "max_tokens": 600,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.b64encode(image_bytes).decode()}},
                {"type": "text", "text": (
                    "This is a photo or screenshot of a football betting coupon. List every football "
                    "match on it, one per line, formatted exactly as 'Home Team vs Away Team' using the "
                    "team names as printed. Output only those lines. If there are no matches, output NONE.")},
            ],
        }],
    }
    headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"].strip(),
               "anthropic-version": "2023-06-01", "content-type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(CLAUDE_API, json=body, headers=headers)
    except httpx.HTTPError:
        raise DataError("Couldn’t reach the photo reader. Try again in a minute.")
    if r.status_code == 401:
        raise DataError("The photo-reading key was rejected. Check ANTHROPIC_API_KEY.")
    if r.status_code != 200:
        raise DataError(f"The photo reader returned an error ({r.status_code}).")
    text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    return [l.strip() for l in text.splitlines() if l.strip() and l.strip().upper() != "NONE"]


async def on_text(update, context):
    if not allowed(update) or update.effective_message is None:
        return
    lines = [l for l in (update.effective_message.text or "").splitlines() if l.strip()]
    if lines:
        await process_lines(update, context, lines)


async def on_photo(update, context):
    msg = update.effective_message
    if not allowed(update) or msg is None or not msg.photo:
        return
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        await send(update, "I can’t read photos yet. Type the matches as text, one per line.")
        return
    await typing(update, context)
    try:
        file = await context.bot.get_file(msg.photo[-1].file_id)
        data = bytes(await file.download_as_bytearray())
        lines = await claude_extract(data)
    except DataError as e:
        await send(update, esc(e))
        return
    except Exception:
        log.exception("photo failed")
        await send(update, "Couldn’t read that photo. Try a clearer one, or type the matches.")
        return
    if not lines:
        await send(update, "I couldn’t find any matches in that photo. Try a clearer one, or type the matches.")
        return
    await send(update, "I read these matches:\n" + "\n".join(esc(l) for l in lines[:MAX_LINES]))
    await process_lines(update, context, lines)


async def on_error(update, context):
    log.error("Unhandled error", exc_info=context.error)
    try:
        msg = getattr(update, "effective_message", None)
        if msg:
            await msg.reply_text("Something went wrong on my side. Please try again in a minute.")
    except Exception:
        pass


async def post_init(app):
    from telegram import BotCommand
    try:
        await app.bot.set_my_commands([
            BotCommand("best", "Safest picks in the next 48 hours"),
            BotCommand("matches", "Upcoming matches"),
            BotCommand("help", "How to use the bot"),
        ])
    except Exception:
        log.warning("Couldn’t set the command menu")


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("TELEGRAM_BOT_TOKEN", "FOOTBALL_DATA_KEY", "ANTHROPIC_API_KEY"):
        if name in os.environ:
            os.environ[name] = os.environ[name].strip()
    missing = [k for k in ("TELEGRAM_BOT_TOKEN", "FOOTBALL_DATA_KEY") if not os.environ.get(k)]
    if missing:
        sys.exit("Missing variable(s): " + ", ".join(missing) + ". Add them in Railway under Variables.")

    from telegram.ext import Application, CommandHandler, MessageHandler, filters

    app = Application.builder().token(os.environ["TELEGRAM_BOT_TOKEN"]).post_init(post_init).build()
    app.add_handler(CommandHandler(["start", "help"], start))
    app.add_handler(CommandHandler("id", my_id))
    app.add_handler(CommandHandler("matches", matches_cmd))
    app.add_handler(CommandHandler("best", best_cmd))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    log.info("Bot is running")
    app.run_polling(drop_pending_updates=True, allowed_updates=["message"])


if __name__ == "__main__":
    main()
