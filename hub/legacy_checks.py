"""Verify a built hub against the published workbench, without running inference."""

import argparse
import hashlib
import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from legacy import PROJECT_RETURN, WORKBENCH_REVISION


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.references = []
        self.ids = set()
        self.inline = {}
        self.script_id = None
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.references.append(attrs[key])
        if tag == "script" and attrs.get("type") == "application/json":
            self.script_id = attrs.get("id")

    def handle_data(self, data):
        if self.script_id:
            self.inline[self.script_id] = json.loads(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.script_id = None


def verify_workbench(repo_root, output):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo_root), *args])

    tree = git("ls-tree", "-r", WORKBENCH_REVISION).decode().splitlines()
    pages = {}
    for row in tree:
        metadata, original = row.split("\t", 1)
        target = output / ("experiment.html" if original == "index.html" else original)
        data = target.read_bytes()
        if original in {"README.md", "changed-answer-audit.md"}:
            data = data.replace(b"](experiment.html#", b"](index.html#")
        if target.suffix == ".html":
            if data.count(PROJECT_RETURN) != 1:
                raise ValueError(f"Missing project return link in {target.name}")
            data = data.replace(PROJECT_RETURN, b"")
        if original in {"math.html", "mechanistic-v1.html"}:
            data = data.replace(b'href="experiment.html#', b'href="index.html#')
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != metadata.split()[2]:
            raise ValueError(f"Published workbench file differs: {original}")
        if target.suffix == ".html":
            pages[target] = Page(target)
        if target.suffix == ".json":
            json.loads(data)
    for path, page in pages.items():
        for reference in page.references:
            url = urlsplit(reference)
            if url.scheme or url.netloc:
                continue
            target = path.parent / unquote(url.path) if url.path else path
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                raise ValueError(f"Missing workbench target: {path.name} -> {reference}")
            if target in pages and url.fragment:
                fragment = unquote(url.fragment).split("?")[0]
                if fragment not in pages[target].ids:
                    raise ValueError(f"Missing workbench fragment: {path.name} -> {reference}")
    report = json.loads((output / "math-results.json").read_bytes())
    items = {
        arm: {row["item_id"]: row["correct"] for row in run["items"]}
        for arm, run in report["arms"].items()
    }
    base, edit = items["baseline"], items["candidate"]
    assert len(base) == len(edit) == 500 and base.keys() == edit.keys()
    assert sum(base.values()) == 97 and sum(edit.values()) == 98
    assert sum(edit[key] and not passed for key, passed in base.items()) == 16
    assert sum(not edit[key] and passed for key, passed in base.items()) == 15
    return len(tree), len(pages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    files, pages = verify_workbench(args.repo, args.output.resolve())
    print(f"Verified {files} published files, {pages} workbench pages and 500 MATH pairs.")
