import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from luna.clipper import transcriber

NO_KEYS = {"GROQ_API_KEY": "", "ELEVENLABS_API_KEY": "", "GEMINI_API_KEY": ""}


class FakeModel:
    """Stands in for faster_whisper.WhisperModel: one segment per call, at 1-2 s of the input."""

    instances = []

    def __init__(self, name, device, compute_type):
        self.device = device
        self.calls = []
        FakeModel.instances.append(self)

    def transcribe(self, audio, **kwargs):
        self.calls.append(audio)
        if self.device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        word = SimpleNamespace(word="halo", start=1.0, end=2.0)
        seg = SimpleNamespace(start=1.0, end=2.0, text=" halo ", words=[word])
        return iter([seg]), SimpleNamespace(duration=600.0)


def _fake_ffmpeg(cmd, timeout=None, cancel_event=None):
    with open(cmd[-1], "wb") as f:
        f.write(b"wav")


class SpeechToTextAvailabilityTests(unittest.TestCase):
    def test_auto_without_keys_or_whisper_explains_both_ways_out(self):
        env = {"LOCAL_TRANSCRIBE_PROVIDER": "auto", **NO_KEYS}
        with patch.dict(os.environ, env), patch.object(transcriber, "_whisper_installed", return_value=False):
            reason = transcriber.speech_to_text_unavailable_reason()
        self.assertIn("Settings", reason)
        self.assertIn("requirements-whisper.txt", reason)

    def test_guidance_fits_the_240_character_job_error_on_every_os(self):
        cases = (
            ({"LOCAL_TRANSCRIBE_PROVIDER": "auto", **NO_KEYS}, "auto"),
            ({"LOCAL_TRANSCRIBE_PROVIDER": "whisper"}, "whisper"),
        )
        for venv_python in (".venv/bin/python", ".venv\\Scripts\\python.exe"):
            hint = transcriber.WHISPER_INSTALL_HINT.replace(transcriber._VENV_PYTHON, venv_python)
            for env, label in cases:
                with self.subTest(os=venv_python, provider=label), patch.dict(os.environ, env), \
                        patch.object(transcriber, "WHISPER_INSTALL_HINT", hint), \
                        patch.object(transcriber, "_whisper_installed", return_value=False):
                    reason = transcriber.speech_to_text_unavailable_reason()
                self.assertLessEqual(len(reason), 240)
                self.assertTrue(reason.endswith("then restart Luna."))

    def test_auto_with_a_cloud_key_needs_no_whisper(self):
        env = {"LOCAL_TRANSCRIBE_PROVIDER": "auto", **NO_KEYS, "GROQ_API_KEY": "k"}
        with patch.dict(os.environ, env), patch.object(transcriber, "_whisper_installed", return_value=False):
            self.assertIsNone(transcriber.speech_to_text_unavailable_reason())

    def test_installed_whisper_is_available(self):
        env = {"LOCAL_TRANSCRIBE_PROVIDER": "auto", **NO_KEYS}
        with patch.dict(os.environ, env), patch.object(transcriber, "_whisper_installed", return_value=True):
            self.assertIsNone(transcriber.speech_to_text_unavailable_reason())

    def test_auto_transcription_fails_with_the_guidance_instead_of_an_import_error(self):
        env = {"LOCAL_TRANSCRIBE_PROVIDER": "auto", **NO_KEYS}
        with patch.dict(os.environ, env), \
                patch.object(transcriber, "_whisper_installed", return_value=False), \
                patch.object(transcriber, "_try_fetch_native_youtube_subtitles", return_value=None), \
                patch.object(transcriber, "_transcribe_local_whisper") as run, \
                tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "requirements-whisper.txt"):
                transcriber.transcribe_local(os.path.join(tmp, "a.m4a"), video_url="https://example.test/v")
        run.assert_not_called()


class DeviceResolutionTests(unittest.TestCase):
    def test_configured_device_wins(self):
        with patch.dict(os.environ, {"LOCAL_WHISPER_DEVICE": "cpu"}):
            self.assertEqual(transcriber._resolve_device(), "cpu")

    def test_auto_uses_ctranslate2_not_torch(self):
        ct2 = types.ModuleType("ctranslate2")
        ct2.get_cuda_device_count = lambda: 1
        with patch.dict(os.environ, {"LOCAL_WHISPER_DEVICE": "auto"}), \
                patch.dict(sys.modules, {"ctranslate2": ct2, "torch": None}), \
                patch.object(transcriber, "_preload_pip_cuda_libs"), \
                patch("ctypes.CDLL"):
            self.assertEqual(transcriber._resolve_device(), "cuda")

    def test_gpu_without_cuda_libraries_falls_back_to_cpu(self):
        ct2 = types.ModuleType("ctranslate2")
        ct2.get_cuda_device_count = lambda: 1
        with patch.dict(os.environ, {"LOCAL_WHISPER_DEVICE": "auto"}), \
                patch.dict(sys.modules, {"ctranslate2": ct2}), \
                patch.object(transcriber, "_preload_pip_cuda_libs"), \
                patch("ctypes.CDLL", side_effect=OSError("missing")):
            self.assertEqual(transcriber._resolve_device(), "cpu")

    def test_windows_adds_each_wheel_bin_folder_to_the_dll_search_path(self):
        import ctypes  # noqa: F401  (ctypes picks its platform code from os.name on first import)

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "bin"))
            fake_pkg = types.ModuleType("nvidia.cublas")
            fake_pkg.__path__ = [tmp]
            handles = []
            with patch.dict(sys.modules, {"nvidia": types.ModuleType("nvidia"), "nvidia.cublas": fake_pkg}), \
                    patch.object(transcriber.os, "name", "nt"), \
                    patch.object(transcriber.os, "add_dll_directory", side_effect=lambda d: handles.append(d) or d, create=True), \
                    patch.object(transcriber, "_DLL_DIR_HANDLES", []) as kept:
                transcriber._preload_pip_cuda_libs()
            self.assertEqual(handles, [os.path.join(tmp, "bin")])
            self.assertEqual(kept, handles)

    def test_no_gpu_means_cpu(self):
        ct2 = types.ModuleType("ctranslate2")
        ct2.get_cuda_device_count = lambda: 0
        with patch.dict(os.environ, {"LOCAL_WHISPER_DEVICE": "auto"}), patch.dict(sys.modules, {"ctranslate2": ct2}):
            self.assertEqual(transcriber._resolve_device(), "cpu")


class ChunkedWhisperTests(unittest.TestCase):
    def setUp(self):
        FakeModel.instances = []
        fw = types.ModuleType("faster_whisper")
        fw.WhisperModel = FakeModel
        patcher = patch.dict(sys.modules, {"faster_whisper": fw})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, duration, device="cpu"):
        with patch.object(transcriber, "_probe_media_duration", return_value=duration), \
                patch.object(transcriber, "_run_ffmpeg", side_effect=_fake_ffmpeg), \
                patch.object(transcriber, "_resolve_device", return_value=device), \
                patch.dict(os.environ, {"LOCAL_WHISPER_DEVICE": "auto"}):
            return transcriber._transcribe_local_whisper("/media/long.m4a")

    def test_long_audio_is_transcribed_in_windows_with_offsets(self):
        result = self._run(1500.0)
        model = FakeModel.instances[-1]
        self.assertEqual(len(model.calls), 3)
        self.assertNotIn("/media/long.m4a", model.calls)
        self.assertEqual([s["start"] for s in result["segments"]], [1.0, 601.0, 1201.0])
        self.assertEqual([w["end"] for w in result["words"]], [2.0, 602.0, 1202.0])
        self.assertEqual(result["duration"], 1800.0)

    def test_short_audio_is_one_pass_over_the_original_file(self):
        result = self._run(300.0)
        self.assertEqual(FakeModel.instances[-1].calls, ["/media/long.m4a"])
        self.assertEqual(len(result["segments"]), 1)

    def test_failing_gpu_retries_on_cpu(self):
        result = self._run(300.0, device="cuda")
        self.assertEqual([m.device for m in FakeModel.instances], ["cuda", "cpu"])
        self.assertEqual(len(result["segments"]), 1)

    def test_gpu_without_float16_support_retries_on_cpu(self):
        # Older cards such as the GTX 10 series reject compute_type="float16" with ValueError.
        def model(name, device, compute_type):
            if compute_type == "float16":
                raise ValueError("Requested float16 compute type, but the target device does not support it")
            return FakeModel(name, device, compute_type)

        sys.modules["faster_whisper"].WhisperModel = model
        result = self._run(300.0, device="cuda")
        self.assertEqual([m.device for m in FakeModel.instances], ["cpu"])
        self.assertEqual(len(result["segments"]), 1)


if __name__ == "__main__":
    unittest.main()
