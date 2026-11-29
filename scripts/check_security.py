#!/usr/bin/env python3
"""
Report dependencies whose declared minimum version in a `pyproject.toml` has known security advisories.

The script reads the dependencies of `dd_core`, `dd_datasets` and `deepdoctection` (including all extras),
queries the public OSV database (https://osv.dev) and proposes the lowest version without a known advisory.
Only direct dependencies are checked. Nothing is modified.

Usage (from the repository root):
    make check-security

Requires Python >= 3.11, `packaging` and network access.
"""

from __future__ import annotations

import json
import sys
import tomllib
import urllib.request
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PACKAGE_DIRS = ("dd_core", "dd_datasets", "deepdoctection")
INTERNAL = {"dd-core", "dd-datasets", "deepdoctection"}


def fetch_json(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def advisories(name: str, version: str | None = None) -> list[dict]:
    """GitHub security advisories for a package, optionally restricted to one version."""
    body: dict = {"package": {"name": name, "ecosystem": "PyPI"}}
    if version:
        body["version"] = version
    found: list[dict] = []
    while True:
        result = fetch_json("https://api.osv.dev/v1/query", body)
        found.extend(result.get("vulns", []))
        if not result.get("next_page_token"):
            break
        body["page_token"] = result["next_page_token"]
    return [v for v in found if v["id"].startswith("GHSA") and not v.get("withdrawn")]


def releases(name: str) -> list[Version]:
    """Final, not yanked releases on PyPI in ascending order."""
    versions = []
    for raw, files in fetch_json(f"https://pypi.org/pypi/{name}/json")["releases"].items():
        try:
            version = Version(raw)
        except InvalidVersion:
            continue
        if not version.is_prerelease and any(not f["yanked"] for f in files):
            versions.append(version)
    return sorted(versions)


def first_fixed_version(name: str, vulns: list[dict], current: Version | None) -> Version | None:
    """The lowest release that lies beyond every fix and every last affected version of the given advisories."""
    fixed, last_affected = [], []
    for vuln in vulns:
        for affected in vuln.get("affected", []):
            if canonicalize_name(affected["package"]["name"]) != name:
                continue
            for version_range in affected.get("ranges", []):
                if version_range["type"] != "ECOSYSTEM":
                    continue
                for event in version_range["events"]:
                    if "fixed" in event:
                        fixed.append(Version(event["fixed"]))
                    if "last_affected" in event:
                        last_affected.append(Version(event["last_affected"]))
    for release in releases(name):
        if current is not None and release <= current:
            continue
        if all(release >= f for f in fixed) and all(release > last for last in last_affected):
            return release
    return None


def safe_minimum(name: str, minimum: str | None) -> tuple[int, Version | None]:
    """Number of advisories affecting the declared minimum and the lowest version without advisories."""
    vulns = advisories(name, minimum)
    count = len(vulns)
    candidate = Version(minimum) if minimum else None
    while vulns:
        candidate = first_fixed_version(name, vulns, candidate)
        if candidate is None:
            break
        vulns = advisories(name, str(candidate))
    return count, candidate


def declared_dependencies(root: Path) -> dict[tuple[str, str | None], set[str]]:
    """Map `(package name, declared minimum or None)` to the places where it is declared."""
    found: dict[tuple[str, str | None], set[str]] = {}
    for package in PACKAGE_DIRS:
        with open(root / "packages" / package / "pyproject.toml", "rb") as file:
            project = tomllib.load(file)["project"]
        groups = {"base": project.get("dependencies", []), **project.get("optional-dependencies", {})}
        for group, dependencies in groups.items():
            for dependency in dependencies:
                requirement = Requirement(dependency)
                name = canonicalize_name(requirement.name)
                if name in INTERNAL:
                    continue
                minimums = [s.version for s in requirement.specifier if s.operator in (">=", "==", ">", "~=")]
                minimum = max(minimums, key=Version) if minimums else None
                found.setdefault((name, minimum), set()).add(f"{package}:{group}")
    return found


def main() -> int:
    dependencies = declared_dependencies(Path(__file__).resolve().parent.parent)
    rows = []
    for (name, minimum), places in sorted(dependencies.items(), key=lambda item: item[0][0]):
        count, safe = safe_minimum(name, minimum)
        if count:
            requires_python = "-"
            if safe is not None:
                requires_python = fetch_json(f"https://pypi.org/pypi/{name}/{safe}/json")["info"]["requires_python"]
            rows.append(
                (name, minimum or "none", str(count), str(safe or "no fix"), requires_python or "-", ", ".join(sorted(places)))
            )

    if rows:
        header = ("package", "minimum", "advisories", "raise to", "requires python", "declared in")
        widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
        for row in [header, *rows]:
            print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    print(f"\nChecked {len(dependencies)} dependencies, {len(rows)} with known advisories.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
