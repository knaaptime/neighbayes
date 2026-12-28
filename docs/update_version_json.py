"""List the published versions for the docs' version dropdown.

The ``gh-pages`` branch has a folder for each release, ``dev`` and ``stable``. This
writes ``versions.json``, which the dropdown reads, from the folders that are there,
and an ``index.html`` that sends the root of the site to ``stable``.

Usage:

python docs/update_version_json.py path/to/gh-pages
"""

import json
import sys
from pathlib import Path

from packaging.version import Version

INDEX = """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>neighbayes</title>
    <meta http-equiv="refresh" content="0; url=stable/">
    <link rel="canonical" href="stable/">
  </head>
  <body><a href="stable/">neighbayes documentation</a></body>
</html>
"""


def main(site):
    releases = sorted(
        (folder.name for folder in site.glob("v[0-9]*") if folder.is_dir()),
        key=Version,
        reverse=True,
    )
    versions = [{"version": "dev", "title": "dev", "aliases": []}]
    versions += [{"version": r, "title": r, "aliases": []} for r in releases]
    if releases:
        versions[1]["aliases"] = ["stable"]
    (site / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    (site / "index.html").write_text(INDEX)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
