import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fvoice.projects import Projects, build_variant_keys, refresh_nvda
from fvoice.transcribe import read_json, write_json


class ProjectMethodTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.projects = Projects(Path(temporary) / "voices")
        self.project = self.projects.create("Recorded voice")

    def test_existing_voice_keeps_its_hybrid_variant_and_preset(self):
        hybrid = {"method": "hybrid", "profile": "maximum", "state": "ready", "installed": True,
                  "engine_id": "recorded", "language": "sv", "created": "2026-01-01"}
        neural = {**hybrid, "method": "neural"}
        project = {**self.project,
                   "variants": {"hybrid/maximum": hybrid, "neural/maximum": neural},
                   "presets": {"Both": ["hybrid/maximum", "neural/maximum"], "Neural": ["neural/maximum"]},
                   "default": "neural/maximum"}
        write_json(self.projects.directory(project["id"]) / "project.json", project)

        updated = self.projects.get(project["id"])
        self.assertEqual(updated["variants"], {"hybrid/maximum": hybrid})
        self.assertEqual(updated["presets"], {"Both": ["hybrid/maximum"]})
        self.assertIsNone(updated["default"])
        refresh_nvda(self.projects)
        published = read_json(self.projects.store.parent / "nvda-voices.json")
        self.assertEqual(list(published), [project["id"] + "/hybrid/maximum"])

    def test_mixed_legacy_job_can_resume_with_its_remaining_method(self):
        settings = {"variants": ["hybrid/maximum", "neural/maximum"], "retrain": ["neural/maximum"]}
        job = {"id": "job", "project": self.project["id"], "action": "build", "settings": settings}
        check, report = Mock(), Mock()
        with patch.object(self.projects, "build") as build:
            self.projects.work(job, check, report)
            build.assert_called_once_with(self.project, ["hybrid/maximum"], check, report, [], "job")
        with self.assertRaisesRegex(ValueError, "known training method"):
            build_variant_keys(["neural"])

    def test_original_method_names_are_used_for_training_and_playback(self):
        baseline = {"method": "hts", "profile": "maximum", "state": "ready", "installed": True,
                    "engine_id": "recorded", "language": "sv", "created": "2026-01-01"}
        project = {**self.project, "variants": {"hts/maximum": baseline}, "default": "hts/maximum"}
        self.projects.save(project)
        self.assertEqual(self.projects.get(project["id"])["default"], "hts/maximum")
        refresh_nvda(self.projects)
        voices = read_json(self.projects.store.parent / "nvda-voices.json")
        self.assertIn(project["id"] + "/hts/maximum", voices)
        self.assertEqual(build_variant_keys(["cluster", "cluster-rf", "hts"]),
                         ["cluster/maximum", "cluster-rf/maximum", "hts/maximum"])
        for retired_method in ("world", "world-rf"):
            with self.assertRaisesRegex(ValueError, "known training method"):
                build_variant_keys([retired_method])
