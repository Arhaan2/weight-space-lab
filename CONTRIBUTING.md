# Contribute to Weight Space Lab

Choose a [GitHub issue form](https://github.com/Arhaan2/weight-space-lab/issues/new/choose) to propose a project, request collaborators, submit a replication, draft a lab note or discuss a question. The [collaboration page](https://arhaan2.github.io/weight-space-lab/collaborate/) lists concrete questions and expected artifacts. Issues and comments are public.

For a replication, identify the original artifact version, environment, protocol, denominator and uncertainty. Link your code and results, including failures. For prior or affiliated work, describe the original setting and each person's role. Only submit materials you can publish and credit their original authors and licenses.

## Review and publication

1. Fork the repository, branch from `main` and copy a similar record under `hub/content/projects/`, `notes/` or `people/`. Include a stable slug, question, method, results, limitations and original artifact URLs as appropriate. Omit an unavailable artifact link. Use null for unknown dates. Project activity dates describe the work itself.
2. Keep draft discussions in issues. Request review through a pull request, including sources and permission for any new profile or third-party material. Reviewers check links, result scopes, publication permission and credits. A project credit and a collective profile are separate choices. Only add a person's profile with their approval.
3. For a public record, use `visibility: public` and `reviewState: published`, then list its slug in `hub/content/public.json`. The site reads this manifest and validates the allowed keys. Anything committed here is public, including history. Keep unpublished material outside the repository.
4. Run the build and preservation checks below. Open the preview with a static HTTP server at the configured base path. After review, merge the content change and publish the generated directory through the existing Pages branch.

## Build the hub

Python 3.11+, Pillow and the `rsvg-convert` executable from librsvg are required. Git must have the Pages branch history for the pinned workbench release.

```sh
git fetch origin gh-pages
python3 -m pip install Pillow
python3 hub/build.py
python3 hub/legacy_checks.py dist/hub
```

The default output is `dist/hub/`. The generator exports the last pre-hub Pages release and preserves its data, scripts, citations and licenses. Its former homepage is served at `experiment.html`. The original study fragments are routed there from the hub homepage. Research source and protocols are retained on [the research branch](https://github.com/Arhaan2/weight-space-lab/tree/codex/research-browser-v2).

`hub/site.json` controls the origin, base path and source repository. For a local root preview, build with `python3 hub/build.py --origin http://localhost:8000 --base-path / --output dist/preview` and run `python3 -m http.server 8000 --directory dist/preview`. For a future custom domain set the origin and base path there and configure the host separately. Check generated canonical URLs, sitemap, art and report links before publication.

The public release consists exclusively of the build output. Publish it as an ordinary fast-forward commit on `gh-pages`. A source pull request runs the same build and integrity checks without any model inference.
