import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from studio import pipeline
from studio.crisper import recover_untimed_text, timed_cues
from studio.models import Models
from studio.pipeline import Pipeline
from studio.storage import read_json, write_json


class CrisperIntegration(unittest.TestCase):
    def test_untimed_longform_tail_redecoded_only_with_full_alignment(self):
        model = Mock()
        original = [
            {"start": 1000, "end": 1600, "text": "Yes.", "review": False},
            {"start": 2200, "end": 4000, "text": "See you soon. " * 15, "review": True},
        ]
        word = SimpleNamespace(word="Soon.", start=0.3, end=2.1)
        model.transcribe.return_value = SimpleNamespace(
            text="Soon.", words=[word], chunks=None
        )
        audio = np.zeros(5 * 16000)
        repaired = recover_untimed_text(model, audio, {}, original, 5000)
        self.assertEqual(
            repaired,
            [
                original[0],
                {"start": 2200, "end": 4000, "text": "Soon.", "review": True},
            ],
        )
        self.assertEqual(len(model.transcribe.call_args.args[0]), 3100 * 16)
        model.transcribe.return_value.words = []
        self.assertEqual(
            recover_untimed_text(model, audio, {}, original, 5000), original
        )

    def test_partial_word_alignment_preserves_exact_text(self):
        result = SimpleNamespace(
            text="Hola, [um] María. ¿Qué tal?",
            chunks=None,
            words=[
                SimpleNamespace(word=w, start=s, end=e)
                for w, s, e in [
                    ("Hola,", 0, 0.4),
                    ("María.", 0.4, 1),
                    ("¿Qué", 2, 2.2),
                    ("tal?", 2.2, 3),
                ]
            ],
        )
        self.assertEqual(
            timed_cues(result, 3000),
            [
                {"text": "Hola, [um] María.", "start": 0, "end": 1000, "review": True},
                {"text": "¿Qué tal?", "start": 2000, "end": 3000, "review": False},
            ],
        )

    def test_translation_uses_resolved_source_and_style(self):
        model = Models()
        cue = {
            "text": "今日",
            "start": 0,
            "end": 1000,
            "speechLanguage": "ja",
            "transcriptMode": "verbatim",
        }
        with patch.object(model, "translate_batch", return_value=["Today"]) as decode:
            self.assertEqual(model.translate_captions([cue], "en", "auto"), ["Today"])
            prompt = decode.call_args.args[0][0][0]["content"]
            self.assertIn("Japanese", prompt)
            self.assertIn("hesitations", prompt)
            self.assertEqual(model.translate_captions([cue], "ja", "auto"), ["今日"])
            self.assertEqual(decode.call_count, 1)
            model.translate_captions([cue], "en", "zh-tw")
            self.assertIn(
                "Chinese (Traditional)", decode.call_args.args[0][0][0]["content"]
            )

    def test_checkpointed_isolated_audio_language_and_translation_retry(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "WORK", Path(tmp)),
        ):
            decode = Mock()

            def recognize(pcm, lang, mode, probe):
                self.assertEqual(mode, "intended")
                self.assertTrue(np.frombuffer(pcm, dtype="<i2").any())
                detection = None
                if lang == "auto":
                    self.assertIsNotNone(probe)
                    detection = {"label": "es", "confidence": 0.96}
                else:
                    self.assertEqual(lang, "es")
                    self.assertIsNone(probe)
                return [
                    {
                        "start": 0,
                        "end": 1000,
                        "text": "hola",
                        "speechLanguage": "es",
                        "transcriptMode": mode,
                    }
                ], detection

            decode.recognize.remote.side_effect = recognize
            gpu = Mock()
            gpu.translate_pages.remote_gen.return_value = [(0, ["hello", "hello"])]
            job = {
                "id": "example",
                "isolate": True,
                "asrModel": "crisper",
                "crisperMode": "intended",
                "speech": "auto",
            }
            run = Pipeline(
                job,
                "en",
                "auto",
                "attempt",
                gpu,
                lambda: None,
                None,
                crisper_gpu=decode,
            )
            rate = 16000
            clean = run.root / "clean"
            clean.mkdir(parents=True)
            (clean / "0.pcm").write_bytes(np.ones(120 * rate, dtype="<i2").tobytes())
            (clean / "1.pcm").write_bytes(np.ones(rate, dtype="<i2").tobytes())
            media = {"rate": 48000, "samples": 121 * 48000, "blocks": 2}
            write_json(run.root / "audio.json", media)
            # The 40-second stretch stays together for Nyra's native longform.
            with patch.object(
                run, "speech_timestamps", side_effect=[[(1, 20), (21, 41)], [(0, 1)]]
            ):
                run.run()
            self.assertEqual(
                len(decode.recognize.remote.call_args_list[0].args[0]), 40 * rate * 2
            )
            self.assertEqual(
                [c["start"] for c in read_json(run.root / "original/0.json")],
                [1000, 120000],
            )
            self.assertEqual(
                read_json(run.root / "language.json")["observations"][0]["label"], "es"
            )
            self.assertIn("hello", (run.root / "tr-auto-en/track.srt").read_text())
            self.assertTrue(run.transcribe(media))
            run.run()
            self.assertEqual(decode.recognize.remote.call_count, 2)
            self.assertEqual(gpu.translate_pages.remote_gen.call_count, 1)
            gpu.recognize.spawn.assert_not_called()
