"""Build the public research hub and validate its local destinations."""

import argparse
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

from catalog import load_catalog, read
from legacy import export_workbench
from pages import Pages, STUDY_IMAGES
from sharing import ShareCards

HUB = Path(__file__).resolve().parent
ROOT = HUB.parent


class Links(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.ids = set()
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])
        if attrs.get("property") == "og:image":
            self.links.append(attrs["content"])


def check_links(output, origin, base):
    pages = {p.resolve(): Links(p) for p in output.rglob("*.html")}
    public_root = origin + base
    count = 0
    for path, page in pages.items():
        public_path = public_root + path.relative_to(output).as_posix()
        for target in page.links:
            joined = urlsplit(urljoin(public_path, target))
            if joined.netloc != urlsplit(origin).netloc:
                continue
            # Other projects on this shared Pages hostname have their own release.
            if not joined.path.startswith(base):
                if target.startswith("/") and not target.startswith("//"):
                    raise ValueError(f"Link escapes project prefix: {target}")
                continue
            rel = unquote(joined.path[len(base):])
            dest = (output / rel).resolve()
            if dest.is_dir():
                dest = dest / "index.html"
            if not dest.is_relative_to(output) or not dest.is_file():
                raise ValueError(f"Broken link from {path.relative_to(output)} to {target}")
            fragment = unquote(joined.fragment.split("?")[0])
            if fragment and dest in pages and fragment not in pages[dest].ids:
                raise ValueError(f"Missing fragment from {path.relative_to(output)} to {target}")
            count += 1
    return count


@contextmanager
def build_target(destination):
    # A failed render never replaces the previous preview. Only overwrite a
    # previously generated directory whose sibling ownership marker is present.
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    marker = parent / ("." + destination.name + "-wsl-build")
    if destination.is_symlink() or (destination.exists() and not marker.is_file()):
        raise ValueError("Choose a new output directory for the generated site.")
    with tempfile.TemporaryDirectory(prefix=".hub-build-", dir=parent) as temp:
        staged = Path(temp) / "site"
        staged.mkdir()
        yield staged
        old = Path(temp) / "previous"
        if destination.exists():
            destination.rename(old)
        try:
            staged.rename(destination)
        except OSError:
            if old.exists():
                old.rename(destination)
            raise
        marker.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "hub")
    parser.add_argument("--origin", default=os.environ.get("SITE_ORIGIN"))
    parser.add_argument("--base-path", default=os.environ.get("SITE_BASE_PATH"))
    args = parser.parse_args()
    config = read(HUB / "site.json")
    if args.origin is not None:
        config["origin"] = args.origin.rstrip("/")
    if args.base_path is not None:
        config["basePath"] = "/" + args.base_path.strip("/") + "/" if args.base_path.strip("/") else "/"
    parsed = urlsplit(config["origin"])
    if parsed.scheme not in {"http","https"} or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("Expected an origin with a scheme and host only")
    if not re.fullmatch(r"/(?:[A-Za-z0-9_-]+/)*", config["basePath"]):
        raise ValueError("Invalid deployment base path")
    content = load_catalog(HUB / "content")
    with build_target(args.output.absolute()) as out:
        legacy_ids = export_workbench(ROOT, out)
        dest = out / "hub-assets"
        dest.mkdir()
        for name in ("hub.css", "hub.js", "plate.js", "home.css", "layer-stack.webp",
                     "InstrumentSerif-Regular.ttf", "InstrumentSerif-Italic.ttf",
                     "InstrumentSerif-OFL.txt", *STUDY_IMAGES.values()):
            shutil.copyfile(HUB / "assets" / name, dest / name)
        for person in content["people"].values():
            if "portrait" in person:
                name = person["portrait"]
                shutil.copyfile(HUB / "assets" / "people" / name, dest / name)
        logo = re.search(r'<svg class="brand-mark".*?</svg>', (out / "experiment.html").read_text(), re.S).group()
        sharing = ShareCards(out / "assets", out, logo)
        site = Pages(config, content, logo, sharing, out, legacy_ids)
        site.home()
        site.catalog()
        for p in site.projects.values():
            site.project(p)
        site.journal()
        site.profiles()
        site.collaborate()
        archive_routes = [site.origin + site.url(p) for p in ("experiment.html","math.html","mechanistic-v1.html")]
        xml = "".join("<url><loc>"+escape(u)+"</loc></url>\n" for u in site.routes + archive_routes)
        (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'+xml+'</urlset>\n')
        count = check_links(out, site.origin, site.base)
    print(f"Built {len(site.projects)} projects, {len(site.notes)} notes, {len(site.people)} profiles and {len(legacy_ids)} legacy fragments. Checked {count} internal references.")


if __name__ == "__main__":
    main()
