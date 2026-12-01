"""Export the original public workbench alongside the research hub."""

import io
import re
import subprocess
import tarfile
from html.parser import HTMLParser
from pathlib import Path


# The last public release before the hub. This tree contains only published site files.
WORKBENCH_REVISION = "ec5a67a0e95536c08ce6caa96a1c1f56dbf6c837"


# Destinations for bookmarks in the earlier public releases. Current-release IDs
# are extracted from the workbench itself, preserving its shareable filter state.
LEGACY_ALIASES = {}
for target, ids in [
    ("experiment.html#overview", "top page-title"),
    ("experiment.html#methodology", "method method-title"),
    ("experiment.html#evidence", "evidence-title"),
    ("experiment.html#evidence?record=v1", "resources resources-title record-v1"),
    ("experiment.html#evidence?record=v2", "next next-title v2-status v2-description v2-resource-status v2-limitation record-v2"),
    ("experiment.html#evidence?record=fresh", "record-fresh"),
    ("experiment.html#evidence?record=resources", "record-resources"),
    ("experiment.html#results?cohort=historical&view=quality&scope=heldout&model=v1",
     "results-title comparison-controls comparison-context baseline-score baseline-denominator baseline-rate "
     "candidate-score candidate-denominator candidate-rate quality-bars baseline-bar baseline-bar-label "
     "candidate-bar candidate-bar-label comparison-note"),
    ("mechanistic-v1.html#joint-interruption-heading", "joint-interruption-heading"),
]:
    LEGACY_ALIASES.update(dict.fromkeys(ids.split(), target))


# A single return link gives direct arrivals a route back to the collective.
PROJECT_RETURN = (
    '<nav aria-label="Parent project" style="max-width:1408px;margin:auto;'
    'padding:6px clamp(20px,3vw,40px);font-size:14px">'
    '<a href="research/weight-space-editing/"><span aria-hidden="true">← </span>'
    'Weight-Space Editing project</a></nav>'
).encode("utf-8")


class FragmentIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        element_id = dict(attrs).get("id")
        if element_id:
            self.ids.add(element_id)


def export_workbench(repo_root: Path, output: Path) -> set[str]:
    """Copy the released bundle, returning bookmarked fragments at its former home."""
    command = ["git", "-C", str(repo_root), "archive", "--format=tar", WORKBENCH_REVISION]
    try:
        archive = subprocess.check_output(command)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "The workbench release is missing. Fetch the gh-pages branch with its "
            "history, then run the build again."
        ) from exc
    fragments = FragmentIndex()
    with tarfile.open(fileobj=io.BytesIO(archive)) as release:
        for member in release.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unexpected file type in workbench: {member.name}")
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unexpected workbench path: {name}")
            data = release.extractfile(member).read()
            if name == Path("index.html"):
                fragments.feed(data.decode("utf-8"))
                name = Path("experiment.html")
            elif name == Path("app.js"):
                # Request and evidence controls are instantiated after load.
                fragments.ids.update(re.findall(r'id="([a-z][a-z0-9-]*)"', data.decode()))
            if name.suffix == ".html":
                data = data.replace(b'href="index.html#', b'href="experiment.html#')
                if data.count(b'<header class="site-header') != 1:
                    raise ValueError(f"Expected one workbench header in {name}")
                data = data.replace(b'<header class="site-header', PROJECT_RETURN + b'<header class="site-header')
            elif name.suffix == ".md":
                data = data.replace(b"](index.html#", b"](experiment.html#")
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return fragments.ids
