import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fvoice import launcher
from fvoice.pianissimo import ASR_RUNTIME_VERSION, MODEL_ID
from fvoice.transcribe import write_json


class LauncherTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = root / "data"
        self.jobs = self.data / "jobs"
        self.jobs.mkdir(parents=True)
        self.url = "http://127.0.0.1:8000"
        self.endpoint = Mock(return_value=(self.url, (MODEL_ID, None)))
        self.stop = Mock()
        self.start = Mock()
        self.ready = Mock(return_value="http://127.0.0.1:8001")
        self.enterContext(patch.multiple(launcher, RUNTIME=root, endpoint_ready=self.endpoint,
                                         check_installation=Mock(), stop_worker=self.stop,
                                         wait_for_service=self.ready))
        self.enterContext(patch.object(launcher.subprocess, "Popen", self.start))

    def test_idle_service_is_restarted_for_the_new_model(self):
        self.assertEqual(launcher.start_worker(self.data), self.ready.return_value)
        self.stop.assert_called_once_with(self.data)
        self.start.assert_called_once()

    def test_active_service_is_preserved(self):
        write_json(self.jobs / "job.json", {"state": "running"})
        with self.assertRaisesRegex(RuntimeError, "active jobs"):
            launcher.start_worker(self.data)
        self.stop.assert_not_called()
        self.start.assert_not_called()

    def test_service_using_the_current_model_is_reused(self):
        self.endpoint.return_value = (self.url, (MODEL_ID, ASR_RUNTIME_VERSION))
        self.assertEqual(launcher.start_worker(self.data), self.url)
        self.stop.assert_not_called()
        self.start.assert_not_called()
