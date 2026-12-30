"""Verify that Checks already tested the exact merge pushed to main."""
import json
import os
import re
import subprocess


def parents(commit):
    return [parent["sha"] for parent in commit["parents"]]


def succeeded(check, head):
    return check["head_sha"] == head and check["status"] == "completed" and check["conclusion"] == "success"


def checked_merge(api, repo, merge, before):
    try:
        commit = api(f"git/commits/{merge}")
        base, head = parents(commit)
        tree = commit["tree"]["sha"]
        if base != before or not re.fullmatch(r"[0-9a-f]{40}", tree):
            return False

        # The runs API indexes PRs by head SHA, but checkout tests github.sha,
        # GitHub's temporary merge commit. Checks records it in the run name.
        runs = api(f"actions/workflows/check.yml/runs?event=pull_request&head_sha={head}&per_page=1")
        run = runs["workflow_runs"][0]
        if (run["event"] != "pull_request" or run["path"] != ".github/workflows/check.yml"
                or run["head_repository"]["full_name"] != repo or not succeeded(run, head)):
            return False
        match = re.fullmatch(r"PR #([0-9]+) @ ([0-9a-f]{40})", run["display_title"])
        if not match:
            return False
        number, tested = match.groups()
        pr = api(f"pulls/{number}")
        if (pr["merged"] is not True or pr["merge_commit_sha"] != merge or pr["base"]["ref"] != "main"
                or pr["head"]["repo"]["full_name"] != repo or pr["head"]["sha"] != head):
            return False

        preview = api(f"git/commits/{tested}")
        if parents(preview) != [base, head] or preview["tree"]["sha"] != tree:
            return False

        jobs = api(f"actions/runs/{run['id']}/jobs")
        expected = {"Workspace checks", "Parquet compatibility (DuckDB and PyArrow)"}
        return (jobs["total_count"] == len(jobs["jobs"]) == len(expected)
                and {job["name"] for job in jobs["jobs"]} == expected
                and all(succeeded(job, head) for job in jobs["jobs"]))
    except (OSError, subprocess.SubprocessError, KeyError, IndexError, TypeError, ValueError):
        # Includes direct pushes, deleted refs, an empty run list and API failures.
        return False


if __name__ == "__main__":
    repository = os.environ["GITHUB_REPOSITORY"]

    def github(path):
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{repository}/{path}"], timeout=15))

    if checked_merge(github, repository, os.environ["GITHUB_SHA"], os.environ["BEFORE"]):
        print("Reusing successful PR checks for the same tree and parents.")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("verified=true", file=output)
    else:
        print("No matching successful PR checks. Running the full suite.")
