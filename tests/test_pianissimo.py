import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fvoice.pianissimo import Pianissimo


class PianissimoDeviceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path("model")
        self.adapter = Mock()
        self.adapter.asr._vocab = {}
        self.installed = self.enterContext(patch("fvoice.pianissimo.cuda_installed", return_value=True))
        self.cuda = self.enterContext(patch.object(Pianissimo, "_load_cuda", return_value=self.adapter))
        self.cpu = self.enterContext(patch.object(Pianissimo, "_load", return_value=self.adapter))
        self.enterContext(patch("fvoice.pianissimo.model_available", return_value=True))

    def test_auto_uses_cuda_fp16_when_it_initializes(self):
        model = Pianissimo(self.directory, "auto")
        self.assertEqual((model.settings["device"], model.settings["precision"]), ("cuda", "fp16"))
        self.cpu.assert_not_called()

    def test_auto_falls_back_to_cpu_on_cuda_initialization_error(self):
        self.cuda.side_effect = RuntimeError("CUDA initialization failed")
        model = Pianissimo(self.directory, "auto")
        self.assertEqual((model.settings["device"], model.settings["precision"]), ("cpu", "int8"))
        self.assertEqual(model.cuda_error, "CUDA initialization failed")

    def test_explicit_cuda_reports_initialization_failure(self):
        self.cuda.side_effect = RuntimeError("CUDA initialization failed")
        with self.assertRaisesRegex(RuntimeError, "could not start CUDA"):
            Pianissimo(self.directory, "cuda")
        self.cpu.assert_not_called()

    def test_cpu_skips_cuda(self):
        model = Pianissimo(self.directory, "cpu")
        self.assertEqual(model.settings["device"], "cpu")
        self.installed.assert_not_called()
        self.cuda.assert_not_called()
