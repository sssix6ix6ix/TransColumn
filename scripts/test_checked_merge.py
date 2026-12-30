"""A push must fall back to the full CI run unless the PR proves the same merge."""
import unittest
from unittest.mock import Mock

from checked_merge import checked_merge


class CheckedMerge(unittest.TestCase):
    def setUp(self):
        self.repo = "owner/repo"
        self.base, self.head, self.tested, self.merge, self.tree = (c * 40 for c in "abcde")
        self.commit = {"parents": [{"sha": self.base}, {"sha": self.head}], "tree": {"sha": self.tree}}
        self.run = {
            "id": 42, "event": "pull_request", "path": ".github/workflows/check.yml",
            "head_sha": self.head, "status": "completed", "conclusion": "success",
            "display_title": f"PR #7 @ {self.tested}", "head_repository": {"full_name": self.repo},
        }
        self.pr = {
            "merged": True, "merge_commit_sha": self.merge,
            "base": {"ref": "main"}, "head": {"repo": {"full_name": self.repo}, "sha": self.head},
        }
        self.jobs = [
            {"name": name, "status": "completed", "conclusion": "success", "head_sha": self.head}
            for name in ("Workspace checks", "Parquet compatibility (DuckDB and PyArrow)")
        ]
        self.responses = {
            f"git/commits/{self.merge}": self.commit,
            f"actions/workflows/check.yml/runs?event=pull_request&head_sha={self.head}&per_page=1":
                {"workflow_runs": [self.run]},
            "pulls/7": self.pr,
            f"git/commits/{self.tested}": self.commit.copy(),
            "actions/runs/42/jobs": {"total_count": 2, "jobs": self.jobs},
        }

    def verified(self):
        return checked_merge(self.responses.__getitem__, self.repo, self.merge, self.base)

    def test_same_content_different_merge_shas(self):
        self.assertTrue(self.verified())

    def test_changed_evidence(self):
        for obj, key, wrong in [
            (self.commit, "parents", [{"sha": self.base}]),
            (self.run, "event", "workflow_dispatch"),
            (self.run, "path", "other.yml"),
            (self.run, "status", "in_progress"),
            (self.run, "conclusion", "failure"),
            (self.run, "display_title", "unverified"),
            (self.run, "head_sha", self.base),
            (self.run["head_repository"], "full_name", "fork/repo"),
            (self.pr, "merge_commit_sha", self.tested),
            (self.pr, "merged", False),
            (self.pr["base"], "ref", "other"),
            (self.pr["head"]["repo"], "full_name", "fork/repo"),
            (self.responses[f"git/commits/{self.tested}"], "tree", {"sha": self.head}),
            (self.responses[f"git/commits/{self.tested}"], "parents", [{"sha": self.head}]),
            (self.jobs[0], "conclusion", "cancelled"),
            (self.jobs[1], "status", "queued"),
            (self.jobs[1], "conclusion", "skipped"),
            (self.jobs[0], "head_sha", self.base),
            (self.jobs[0], "name", self.jobs[1]["name"]),
            (self.responses["actions/runs/42/jobs"], "jobs", self.jobs[:1]),
        ]:
            with self.subTest(key=key, wrong=wrong):
                original = obj[key]
                try:
                    obj[key] = wrong
                    self.assertFalse(self.verified())
                finally:
                    obj[key] = original

    def test_base_changed_before_push(self):
        self.assertFalse(checked_merge(self.responses.__getitem__, self.repo, self.merge, self.tested))

    def test_missing_or_unavailable_data(self):
        self.assertFalse(checked_merge(Mock(side_effect=OSError), self.repo, self.merge, self.base))
        del self.responses["actions/runs/42/jobs"]
        self.assertFalse(self.verified())

    def test_missing_tree_ids_are_not_a_match(self):
        self.commit["tree"]["sha"] = None
        self.assertFalse(self.verified())


if __name__ == "__main__":
    unittest.main()
