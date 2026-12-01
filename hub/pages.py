"""Semantic HTML for the public research library."""

import json
from datetime import date
from html import escape
from urllib.parse import urlsplit

from legacy import LEGACY_ALIASES
from site_actions import ACTIONS, issue_url


def e(value):
    return escape(str(value), quote=True)


def json_script(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def paragraphs(value):
    lines = value if isinstance(value, list) else [value]
    return "".join(f"<p>{e(line)}</p>" for line in lines if line)


def nice_date(value):
    parsed = date.fromisoformat(value)
    return f"{parsed.day} {parsed:%b %Y}"


def time_tag(value):
    return f'<time datetime="{e(value)}">{nice_date(value)}</time>'


class Pages:
    def __init__(self, config, catalog, logo, share, output, legacy_ids):
        self.config = config
        self.base = config["basePath"]
        self.origin = config["origin"]
        self.projects = catalog["projects"]
        self.notes = sorted(catalog["notes"].values(), key=lambda n: n["date"], reverse=True)
        self.people = catalog["people"]
        self.logo = logo
        self.share = share
        self.output = output
        self.legacy_ids = legacy_ids
        self.routes = []

    def url(self, path):
        return path if urlsplit(path).scheme else self.base + path

    def a(self, label, path, css=""):
        return f'<a class="{e(css)}" href="{e(self.url(path))}">{e(label)}</a>'

    def write(self, route, title, description, body, section="", subject="Independent research collective", caption=""):
        url = self.origin + self.url(route)
        title_tag = title + " · Weight Space Lab" if route else "Weight Space Lab · Research, built together"
        share_path = self.share.make(route.strip("/").replace("/", "-") or "home", title, subject, caption)
        image = self.origin + self.url(share_path)
        app = self.url("hub-assets/")
        nav = ""
        for path, label in [("research/", "Research"), ("notes/", "Lab notes"), ("people/", "People"), ("collaborate/", "Collaborate")]:
            here = ' aria-current="page"' if route == path else ' aria-current="location"' if section == path else ""
            nav += f'<a href="{self.url(path)}"{here}>{label}</a>'
        redirect = ""
        if not route:
            redirect = f"""<script>
const oldSections = new Set({json_script(sorted(self.legacy_ids))});
const fragment = location.hash.slice(1).split('?')[0];
const aliases = {json_script(LEGACY_ALIASES)};
if (Object.hasOwn(aliases, fragment)) {{
  const old = new URL({json_script(self.base)} + aliases[fragment], location.origin);
  old.search = location.search;
  location.replace(old);
}} else if (oldSections.has(fragment)) location.replace({json_script(self.url('experiment.html'))} + location.search + location.hash);
</script>"""
        html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title_tag)}</title><meta name="description" content="{e(description)}">
<link rel="canonical" href="{e(url)}"><link rel="icon" href="{app}mark.svg" type="image/svg+xml">
<meta property="og:type" content="website"><meta property="og:site_name" content="Weight Space Lab">
<meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(description)}">
<meta property="og:url" content="{e(url)}"><meta property="og:image" content="{e(image)}">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{e(title)} · Weight Space Lab"><meta name="twitter:card" content="summary_large_image">
{redirect}<link rel="stylesheet" href="{app}hub.css"><script src="{app}hub.js" defer></script>
{('<script src="' + app + 'plate.js" defer></script>') if not route else ''}</head>
<body><a class="skip-link" href="#hub-main">Skip to content</a>
<header class="masthead"><div class="wrap mast-inner"><a class="brand" href="{self.base}" aria-label="Weight Space Lab home">{self.logo}<span>Weight Space Lab</span></a>
<nav class="site-nav" aria-label="Primary">{nav}</nav></div></header>
<main id="hub-main" class="wrap">{body}</main>
<footer class="footer"><div class="wrap footer-inner"><a class="brand" href="{self.base}">{self.logo}<span>Weight Space Lab</span></a>
<div>{self.a('Research archive', 'research/')} {self.a('Contribute', 'collaborate/')} {self.a('GitHub ↗', self.config['repository'])}</div></div></footer></body></html>"""
        target = self.output / route / "index.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html)
        self.routes.append(url)

    def explorer(self, mode):
        projects = []
        rows = []
        for p in self.projects.values():
            href = "research/" + p["slug"] + "/"
            public = {key: p[key] for key in ("slug", "title", "question", "summary", "areas", "tags", "kind", "stage", "relationship", "contributors")}
            public["artifacts"] = [{"title": a["title"], "url": self.url(a["url"])} for a in p["artifacts"]]
            public["href"] = self.url(href)
            projects.append(public)
            rows.append(f"""<article class="catalog-row" data-slug="{p['slug']}">
<div><span class="meta">{e(p['kind'].capitalize())} · {e(p['stage'])}</span><h2>{self.a(p['title'], href)}</h2>
<p>{e(p['summary'])}</p></div><a class="row-arrow" href="{public['href']}" aria-label="{e('Read ' + p['title'])}">↗</a></article>""")
        fallback = self.a("Browse the full research archive", "research/")
        listing = '<div class="catalog-list" data-list>' + "".join(rows) + '</div>' if mode == "catalog" else f"<noscript>{fallback}</noscript>"
        hidden = " hidden" if mode == "catalog" else ""
        return f"""<div {'data-ui' if mode == 'home' else ''} data-explorer="{mode}">
<script type="application/json" data-projects>{json_script(projects)}</script><div data-controls></div>
<div data-map{hidden}></div>{listing}<p data-empty hidden>No matching projects. Clear a filter or try a different search.</p></div>"""

    def case_matrix(self):
        report = json.loads((self.output / "math-results.json").read_bytes())
        baseline = report["arms"]["baseline"]["items"]
        candidate = {r["item_id"]: r["correct"] for r in report["arms"]["candidate"]["items"]}
        if len(candidate) != len(baseline) or {r["item_id"] for r in baseline} != candidate.keys():
            raise ValueError("Unmatched MATH comparison")
        cells = []
        for i, row in enumerate(baseline):
            b, c = int(row["correct"]), int(candidate[row["item_id"]])
            color = "#b8f6c4" if b else "#51685c"
            cells.append(f'<rect x="{(i % 25) * 12}" y="{(i // 25) * 8}" width="9.5" height="5.8" rx=".75" fill="{color}" data-pair="{b}{c}"/>')
        score = sum(r["correct"] for r in baseline)
        return f"""<figure class="hero-plate" data-ui><div class="plate-top"><span>MATH-500</span><span>Recorded comparison</span></div>
<div class="plate-art"><svg class="case-matrix" viewBox="0 0 298 158" role="img" aria-labelledby="matrix-label"><title id="matrix-label">Pristine solved {score} of 500 recorded problems.</title>{''.join(cells)}</svg></div>
<div class="plate-readout"><div><strong aria-live="polite" class="matrix-score">{score} / {len(baseline)}</strong><span class="plate-legend"> problems solved</span></div>
<div class="plate-switch" aria-label="Model version" hidden><button type="button" data-arm="0" aria-pressed="true">Pristine</button><button type="button" data-arm="1" aria-pressed="false">Astra edit</button></div></div>
<figcaption>One tile per problem. Light tiles mark correct answers. {self.a('Inspect the paired results ↗','math.html#comparison-heading')}</figcaption></figure>"""

    def note_rows(self, notes):
        return '<div class="note-list">' + "".join(f"""<article class="article-row">
<div class="meta">{time_tag(n['date'])} · {e(n['type'].capitalize())}</div>
<div><h3>{self.a(n['title'], 'notes/'+n['slug']+'/')}</h3><p>{e(n['summary'])}</p></div></article>""" for n in notes) + '</div>'

    def home(self):
        featured = []
        for slug in self.config["featured"]:
            p = self.projects[slug]
            path = "research/" + slug + "/"
            featured.append(f"""<a class="feature-row" href="{self.url(path)}"><span class="feature-kind">{e(p['kind'].capitalize())}</span>
<div><h3 class="feature-title">{e(p['title'])}</h3><p>{e(p['question'])}</p></div><span class="feature-arrow" aria-hidden="true">↗</span></a>""")
        body = f"""<section class="hero"><div class="hero-copy"><h1>Research,<br>built together.</h1><p>An independent research collective exploring intelligence, learning, and real-world systems.</p>
<div class="actions">{self.a('Explore research →','research/','button')} {self.a('Collaborate','collaborate/','text-link')}</div></div>{self.case_matrix()}</section>
<section class="section-block"><div class="section-head"><h2>Featured research</h2>{self.a('Full archive →','research/','text-link')}</div><div class="feature-list">{''.join(featured)}</div></section>
<section class="section-block" id="research-map"><div class="section-head"><h2>Research map</h2><p>Explore projects by shared themes. Select a project to inspect its question and artifacts.</p></div>{self.explorer('home')}</section>
<section class="section-block"><div class="section-head"><h2>From the lab notes</h2>{self.a('All notes →','notes/','text-link')}</div>{self.note_rows(self.notes[:3])}</section>
<section class="join"><div><h2>Work with us.</h2><p>Replicate a result, bring a project, or help answer an open question.</p></div>{self.a('Find a contribution →','collaborate/','button')}</section>"""
        self.write("", "Research, built together.", "An independent research collective exploring intelligence, learning, and real-world systems. Explore experiments, simulations, tools and the people behind them.", body, caption="Experiments, benchmarks and simulations")

    def catalog(self):
        intro = '<div class="page-intro"><h1>Research archive</h1><p>Explore the questions, methods and artifacts behind our work and earlier contributions.</p></div>'
        self.write("research/", "Research archive", "Search and explore research projects by theme, kind, stage, contributor and original setting.", intro + self.explorer("catalog"), subject="Research archive")

    def section(self, heading, body, css="text-section"):
        return f'<section class="{css}"><h2>{e(heading)}</h2>{body}</section>' if body else ""

    def project_links(self, slugs):
        return '<ul class="link-list">' + "".join(f"<li>{self.a(self.projects[s]['title'], 'research/'+s+'/')}</li>" for s in slugs) + "</ul>" if slugs else ""

    def artifacts(self, artifacts):
        rows = []
        for artifact in artifacts:
            meta = " · ".join(str(artifact[k]) for k in ("kind", "version", "date") if artifact.get(k))
            header = self.a(artifact["title"] + " ↗", artifact["url"])
            detail = "".join(paragraphs(artifact[k]) for k in ("method", "result", "limitations") if artifact.get(k))
            rows.append(f'<li><span class="meta">{e(meta)}</span><h3>{header}</h3>{detail}</li>')
        return '<ul class="artifact-list">' + "".join(rows) + '</ul>' if rows else ""

    def project(self, p):
        slug = p["slug"]
        title = p["title"]
        button = self.a("Open the experiment workbench ↗", "experiment.html", "button") if slug == "weight-space-editing" else ""
        intro = f"""<div class="page-intro"><p class="breadcrumb">{self.a('← Research archive','research/')}</p><h1>{e(title)}</h1><p>{e(p['summary'])}</p>{button}</div>"""
        text = self.section("Research question", paragraphs(p["question"])) + self.section("Approach", paragraphs(p["approach"]))
        text += self.section("Findings and limitations", paragraphs(p["findings"]) + paragraphs(p["limitations"]))
        text += self.section("Artifacts", self.artifacts(p["artifacts"]))
        if p.get("sourceReferences"):
            text += self.section("Sources", self.link_list(p["sourceReferences"]))
        opp = p["opportunity"]
        text += self.section("Open question", paragraphs(opp["question"]) + paragraphs(opp["task"]) + "<p><strong>Expected contribution.</strong> " + e(opp["artifact"]) + "</p>" + self.a("Discuss this project →", issue_url(self.config,"question",title,opp["question"],opp["artifact"]), "text-link"))
        notes = [n for n in self.notes if slug in n["projects"]]
        if notes:
            text += self.section("Related lab notes", self.note_rows(notes))
        text += self.section("Related research", self.project_links(p["related"]))
        names = {person["name"]: s for s, person in self.people.items()}
        credits = []
        for credit in p["contributors"]:
            name = credit["name"]
            label = self.a(name, "people/"+names[name]+"/") if name in names else e(name)
            credits.append(f'<li><strong>{label}</strong><br>{e(credit["role"])}</li>')
        facts = [("Research area", " · ".join(p["areas"])), ("Artifact kind", p["kind"].capitalize()), ("Stage", p["stage"].capitalize()), ("Relationship to the lab",p["relationship"].capitalize()), ("Original setting",p["organization"])]
        facts_html = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k,v in facts if v)
        sidebar = '<aside class="side-note"><h2>Project record</h2><dl>' + facts_html + '</dl>'
        if credits:
            sidebar += '<h3>Project credits</h3><ul>' + "".join(credits) + '</ul>'
        sidebar += '</aside>'
        self.write("research/"+slug+"/", title, p["summary"], intro + '<div class="content-layout"><div class="content-main">'+text+"</div>"+sidebar+"</div>", "research/", p["kind"].capitalize(), p["question"])

    def link_list(self, links):
        return '<ul class="link-list">' + "".join(f"<li>{self.a(ref['title']+' ↗',ref['url'])}</li>" for ref in links) + "</ul>"

    def journal(self):
        self.write("notes/","Lab notes","Read dated experiment reports, method notes and analyses with their underlying research artifacts.", '<div class="page-intro"><h1>Lab notes</h1><p>Reports and working methods, with the evidence behind each result.</p></div>' + self.note_rows(self.notes))
        for n in self.notes:
            byline = e(", ".join(n["authors"])) + " · " + time_tag(n["date"])
            body = f"""<div class="page-intro"><p class="breadcrumb">{self.a('← Lab notes','notes/')}</p><h1>{e(n['title'])}</h1><p>{e(n['summary'])}</p></div>
<div class="content-layout"><article class="content-main text-section">{paragraphs(n['body'])}{self.section('Evidence',self.link_list(n['references']))}</article>
<aside class="side-note"><h2>Note details</h2><p>{e(n['type'].capitalize())}</p><p>{byline}</p><h3>Research</h3>{self.project_links(n['projects'])}</aside></div>"""
            self.write("notes/"+n["slug"]+"/", n["title"], n["summary"], body, "notes/", n["type"].capitalize(), nice_date(n["date"]))

    def person_heading(self, person, *, directory=False):
        name = e(person["name"])
        if directory:
            heading = "<h2>" + self.a(person["name"], "people/" + person["slug"] + "/") + "</h2>"
        else:
            heading = f"<h1>{name}</h1>"
        portrait = ""
        if "portrait" in person:
            src = self.url("hub-assets/" + person["portrait"])
            portrait = f'<img class="person-portrait" src="{e(src)}" alt="" width="160" height="160">'
        links = "".join(self.a(link["title"], link["url"]) for link in person["links"])
        return f"""<div class="person-heading">{portrait}<div>{heading}
<div class="person-links">{links}</div><p class="person-role">{e(person['role'])}</p></div></div>"""

    def profiles(self):
        entries = []
        for slug, person in self.people.items():
            entries.append('<article class="person-entry">' + self.person_heading(person, directory=True) + '</article>')
            credits = []
            for project in self.projects.values():
                roles = [c["role"] for c in project["contributors"] if c["name"] == person["name"]]
                if roles:
                    link = self.a(project["title"], "research/" + project["slug"] + "/")
                    credits.append(f'<li><h3>{link}</h3><p>{e(" · ".join(roles))}</p></li>')
            body = f"""<div class="page-intro person-intro"><p class="breadcrumb">{self.a('← People','people/')}</p>
{self.person_heading(person)}</div><section class="person-credits"><h2>Project contributions</h2>
<ul class="artifact-list">{''.join(credits)}</ul></section>"""
            description = f"{person['name']}’s project contributions at Weight Space Lab."
            self.write("people/" + slug + "/", person["name"], description, body, "people/", "People", person["role"])
        body = '<div class="page-intro"><h1>People</h1></div>' + "".join(entries)
        self.write("people/", "People", "People and their project contributions at Weight Space Lab.", body)

    def collaborate(self):
        routes = [
            ("project","Describe a question, the original setting and the evidence you can share."),
            ("collaborator","Name a project, the work involved and the artifact a collaborator could contribute."),
            ("replication","Link a versioned result, document the protocol and include discrepancies."),
            ("note","Share a draft with sources, author credits and a related project."),
            ("question","Start a public thread about a method, result or open question.")
        ]
        entries = "".join(f'<article class="article-row"><h3>{self.a(ACTIONS[k][0]+" ↗",issue_url(self.config,k))}</h3><p>{e(detail)}</p></article>' for k,detail in routes)
        opportunities = []
        for slug in self.config["featured"]:
            p = self.projects[slug]
            o = p["opportunity"]
            opportunities.append(f"""<article class="article-row"><div class="meta">{self.a(p['title'],'research/'+slug+'/')}</div><div><h3>{e(o['question'])}</h3>
<p>{e(o['task'])}</p><p><strong>Expected artifact.</strong> {e(o['artifact'])}</p>{self.a('Take up this question ↗',issue_url(self.config,'collaborator',p['title'],o['question'],o['artifact']),'text-link')}</div></article>""")
        guide = self.config["repository"]+"/blob/"+self.config["sourceBranch"]+"/CONTRIBUTING.md"
        body = f"""<div class="page-intro"><h1>Collaborate</h1><p>Bring a question, reproduce a result or contribute a research note. Work starts in a public GitHub issue and published additions go through review.</p></div>
<section class="section-block"><div class="section-head"><h2>Open questions</h2></div>{''.join(opportunities)}</section>
<section class="section-block"><div class="section-head"><h2>Start a contribution</h2><p>GitHub saves your submission in a shared thread. Sign in to submit.</p></div>{entries}</section>
<section class="join"><div><h2>Publish a record</h2><p>Suggest a project edit or an opt-in profile through a pull request. Include sources and your preferred credit.</p></div>{self.a('Contribution guide ↗',guide,'button')}</section>"""
        self.write("collaborate/","Collaborate","Open research questions and persistent contribution routes for proposals, replications, notes and project discussions.",body)
