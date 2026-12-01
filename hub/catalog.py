"""Load only reviewed, explicitly listed records for the public library."""

import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

AREAS = {
    "Learning and reasoning", "Agents and evaluation", "Embodied systems",
    "Computing and infrastructure", "Formal methods", "Applied studies",
}
KINDS = {"experiment", "benchmark", "simulation", "tool", "formalization", "survey", "course study"}
STAGES = {"working prototype", "completed study", "in development", "archived", "proposed"}
RELATIONSHIPS = {"independent prior work", "external contribution", "affiliated work", "lab-originated work"}
PUBLIC = {"slug", "visibility", "reviewState"}
PROJECT = PUBLIC | set("title summary question areas tags kind stage relationship organization contributors approach findings limitations opportunity artifacts related lastReviewedAt lastActivityAt sourceReferences".split())
NOTE = PUBLIC | {"title", "date", "authors", "projects", "type", "summary", "body", "references"}
PERSON = PUBLIC | {"name", "role", "portrait", "links"}
ARTIFACT = set("title kind url version date method result limitations sourceRevision".split())
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fields(record, allowed, required):
    extra = record.keys() - allowed
    missing = required - record.keys()
    if extra or missing:
        raise ValueError(f"Unexpected fields {sorted(extra)} or missing fields {sorted(missing)}")


def check_url(url):
    parsed = urlsplit(url)
    if (not url or url != url.strip() or "\\" in url or
            any(ord(ch) < 32 for ch in url) or
            (parsed.scheme and (parsed.scheme != "https" or not parsed.hostname)) or
            (parsed.netloc and not parsed.scheme) or parsed.username or parsed.password or
            (not parsed.scheme and (url.startswith("/") or ".." in parsed.path.split("/")))):
        raise ValueError(f"Invalid public link: {url}")


def check_date(value):
    if value is not None and date.fromisoformat(value).isoformat() != value:
        raise ValueError(f"Invalid ISO date {value}")


def check_artifacts(rows, allowed, required):
    for row in rows:
        fields(row, allowed, required)
        check_url(row["url"])
        check_date(row.get("date"))


def load_catalog(directory):
    manifest = read(directory / "public.json")
    collections = {}
    for group, schema in [("projects", PROJECT), ("notes", NOTE), ("people", PERSON)]:
        records = {}
        for slug in manifest[group]:
            if not SLUG.fullmatch(slug) or slug in records:
                raise ValueError(f"Invalid or duplicate slug in {group}: {slug}")
            record = read(directory / group / (slug + ".json"))
            fields(record, schema, schema - {"sourceReferences", "portrait"})
            if record["slug"] != slug or (record["visibility"], record["reviewState"]) != ("public", "published"):
                raise ValueError(f"Unapproved record: {slug}")
            records[slug] = record
        collections[group] = records
    projects = collections["projects"]
    for p in projects.values():
        if (p["kind"] not in KINDS or p["stage"] not in STAGES or p["relationship"] not in RELATIONSHIPS
                or not p["areas"] or set(p["areas"]) - AREAS or set(p["related"]) - projects.keys()):
            raise ValueError(f"Invalid project classification or reference: {p['slug']}")
        for key in ("lastReviewedAt", "lastActivityAt"):
            check_date(p[key])
        for credit in p["contributors"]:
            fields(credit, {"name", "role"}, {"name", "role"})
        fields(p["opportunity"], {"task", "artifact", "question"}, {"task", "artifact", "question"})
        check_artifacts(p["artifacts"], ARTIFACT, {"title", "kind", "url"})
        check_artifacts(p.get("sourceReferences", []), {"title", "url"}, {"title", "url"})
    for note in collections["notes"].values():
        check_date(note["date"])
        if not note["projects"] or set(note["projects"]) - projects.keys():
            raise ValueError(f"Missing note project: {note['slug']}")
        check_artifacts(note["references"], {"title", "url"}, {"title", "url"})
    for person in collections["people"].values():
        if "portrait" in person and not re.fullmatch(
                re.escape(person["slug"]) + r"\.(?:jpg|png|webp)", person["portrait"]):
            raise ValueError(f"Invalid portrait filename for {person['slug']}")
        check_artifacts(person["links"], {"title", "url"}, {"title", "url"})
    return collections
