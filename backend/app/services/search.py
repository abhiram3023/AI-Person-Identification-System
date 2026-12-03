"""Search over indexed footage: structured filters + full-text + natural-language questions.

Natural-language flow ("When were Alice and Bob together?"):
    question -> Claude turns it into a QueryPlan (structured output, validated by pydantic)
             -> names resolved against the people table
             -> plain SQL / FTS5 query executes the plan
The model never touches the database directly; it only fills a typed plan, which keeps the
search explainable (the plan is returned to the UI) and safe from prompt injection.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from ..core import AppContext
from . import llm

log = logging.getLogger("app.search")


class QueryPlan(BaseModel):
    people: list[str] = Field(description="Names of registered people the question is about (may be empty)")
    unknown_only: bool = Field(description="True if the question asks about unknown / unregistered people")
    together: bool = Field(description="True if the named people must appear in the same scene at the same time")
    text: str = Field(description="Visual keywords about clothing, objects, actions or setting, e.g. 'red bag'. Empty if none")
    start_s: float | None = Field(description="Only footage after this many seconds into the video, if asked")
    end_s: float | None = Field(description="Only footage before this many seconds into the video, if asked")
    explanation: str = Field(description="One short sentence describing how you interpreted the question")


PLAN_PROMPT = """Convert the user's question about indexed video footage into a search plan.
Registered people: {people}
Rules: only put names from the registered list into "people" (match nicknames/first names to the closest registered name).
Put visual descriptions (clothing, colours, objects, actions, places) into "text" as a few keywords.
Question: {question}"""

_STOP = set(
    """a an the of in on at to for and or with who whom when where what which is are was were did do does show me find
    any all video videos footage clip appear appears appeared appearing seen see person people someone time times
    there their they he she it this that from by about near around""".split()
)


def _fts_query(text: str) -> str | None:
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", text.lower()) if t not in _STOP]
    if not tokens:
        return None
    return " OR ".join(f'"{t}"*' for t in tokens)


def search_appearances(
    ctx: AppContext,
    person_ids: list[int] | None = None,
    cluster_ids: list[int] | None = None,
    video_id: int | None = None,
    text: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    unknown_only: bool = False,
    together: bool = False,
    limit: int = 200,
) -> list[dict]:
    where, params = [], []
    if person_ids:
        where.append(f"a.person_id IN ({','.join('?' * len(person_ids))})")
        params += person_ids
    if cluster_ids:
        where.append(f"a.cluster_id IN ({','.join('?' * len(cluster_ids))})")
        params += cluster_ids
    if unknown_only:
        where.append("a.person_id IS NULL")
    if video_id is not None:
        where.append("a.video_id = ?")
        params.append(video_id)
    if start_s is not None:
        where.append("a.end_s >= ?")
        params.append(start_s)
    if end_s is not None:
        where.append("a.start_s <= ?")
        params.append(end_s)
    fts = _fts_query(text) if text else None
    join = ""
    order = "a.video_id DESC, a.start_s"
    if fts:
        join = "JOIN appearance_fts f ON f.rowid = a.id"
        where.append("appearance_fts MATCH ?")
        params.append(fts)
        order = "bm25(appearance_fts), a.start_s"
    sql = f"""SELECT a.id, a.video_id, a.person_id, a.cluster_id, a.start_s, a.end_s, a.similarity, a.thumb_path,
                     a.frame_path, a.description, v.filename AS video_name, p.name AS person_name
              FROM appearances a {join}
              JOIN videos v ON v.id = a.video_id
              LEFT JOIN people p ON p.id = a.person_id
              {"WHERE " + " AND ".join(where) if where else ""}
              ORDER BY {order} LIMIT ?"""
    rows = ctx.db.query(sql, params + [limit if not together else 5000])
    if together and person_ids and len(set(person_ids)) > 1:
        rows = _co_occurrences(rows, set(person_ids))[:limit]
    return rows


def _co_occurrences(rows: list[dict], people: set[int], slack_s: float = 0.0) -> list[dict]:
    """Keep appearances that overlap in time with an appearance of every other requested person.

    No slack by default: two people in back-to-back shots were not "together".
    """
    by_video: dict[int, list[dict]] = {}
    for r in rows:
        by_video.setdefault(r["video_id"], []).append(r)
    out = []
    for vid_rows in by_video.values():
        for r in vid_rows:
            others = people - {r["person_id"]}
            ok = all(
                any(
                    o["person_id"] == pid and o["start_s"] < r["end_s"] + slack_s and r["start_s"] < o["end_s"] + slack_s
                    for o in vid_rows
                )
                for pid in others
            )
            if ok:
                out.append(r)
    return out


def _heuristic_plan(question: str, people: list[dict]) -> QueryPlan:
    ql = question.lower()
    names = []
    for p in people:
        full = p["name"].lower()
        first = full.split()[0]
        if re.search(rf"\b{re.escape(full)}\b", ql) or re.search(rf"\b{re.escape(first)}\b", ql):
            names.append(p["name"])
    unknown = bool(re.search(r"\b(unknown|stranger|unregistered|unidentified)\b", ql))
    leftover = ql
    for n in names:
        for part in n.lower().split():
            leftover = re.sub(rf"\b{re.escape(part)}\b", " ", leftover)
    skip = _STOP | {"together", "unknown", "stranger", "strangers", "unregistered", "unidentified", "wearing", "carrying", "holding"}
    text = " ".join(t for t in re.findall(r"[a-z0-9]+", leftover) if t not in skip)
    # With names present, leftover words are usually filler ("appear", "today"); keep them only
    # when the question clearly describes something visual.
    visual = bool(re.search(r"\b(wearing|carrying|holding|colou?r|shirt|jacket|hoodie|bag|glasses|hat)\b", ql))
    return QueryPlan(
        people=names,
        unknown_only=unknown and not names,
        together=len(names) > 1 and ("together" in ql or " with " in ql or " and " in ql),
        text=text if (not names or visual) else "",
        start_s=None,
        end_s=None,
        explanation="Interpreted with keyword matching (no Claude API key configured).",
    )


def plan_question(ctx: AppContext, question: str) -> tuple[QueryPlan, str]:
    people = ctx.db.query("SELECT id, name FROM people ORDER BY name")
    if not llm.claude_configured():
        return _heuristic_plan(question, people), "keywords"
    import anthropic

    try:
        resp = llm.client().beta.messages.parse(
            max_tokens=4096,
            output_format=QueryPlan,
            messages=[{"role": "user", "content": PLAN_PROMPT.format(people=", ".join(p["name"] for p in people) or "(none)", question=question)}],
            **llm.request_kwargs(effort="low"),
        )
        if resp.stop_reason != "refusal" and resp.parsed_output is not None:
            return resp.parsed_output, "claude"
    except anthropic.APIError as e:
        log.warning("Claude query planning failed, using keyword fallback: %s", e)
    return _heuristic_plan(question, people), "keywords"


def _fmt(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def ask(ctx: AppContext, question: str) -> dict[str, Any]:
    plan, planner = plan_question(ctx, question)
    person_ids: list[int] = []
    unresolved: list[str] = []
    for name in plan.people:
        hits = ctx.db.find_people_by_name(name)
        if hits:
            person_ids.append(hits[0]["id"])
        else:
            unresolved.append(name)
    results = search_appearances(
        ctx,
        person_ids=person_ids or None,
        text=plan.text or None,
        start_s=plan.start_s,
        end_s=plan.end_s,
        unknown_only=plan.unknown_only,
        together=plan.together,
    )
    return {
        "question": question,
        "planner": planner,
        "plan": plan.model_dump(),
        "unresolved_names": unresolved,
        "answer": summarize(results, plan),
        "results": results,
    }


def summarize(results: list[dict], plan: QueryPlan) -> str:
    if not results:
        return "No matching appearances were found in the indexed footage."
    videos: dict[str, list[dict]] = {}
    for r in results:
        videos.setdefault(r["video_name"], []).append(r)
    who = " and ".join(plan.people) if plan.people else ("Unknown people" if plan.unknown_only else "Matching people")
    together = plan.together and len(plan.people) > 1
    verb = "were seen together" if together else ("appears" if len(plan.people) == 1 else "appear")
    parts = []
    count = 0
    for name, rows in list(videos.items())[:5]:
        spans = [(r["start_s"], r["end_s"]) for r in sorted(rows, key=lambda r: r["start_s"])]
        if together:
            # each shared moment has one row per person: report the overlapping windows once
            merged: list[list[float]] = []
            for s, e in spans:
                if merged and s < merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            spans = [(s, e) for s, e in merged]
        count += len(spans)
        text = ", ".join(f"{_fmt(s)}-{_fmt(e)}" for s, e in spans[:6])
        more = f" (+{len(spans) - 6} more)" if len(spans) > 6 else ""
        parts.append(f"{name}: {text}{more}")
    return f"{who} {verb} {count} time(s) across {len(videos)} video(s). " + "; ".join(parts)
