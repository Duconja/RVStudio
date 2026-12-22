"""Check progress without a ComfyUI server or model weights."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import batch_console as console


class ConsoleTests(unittest.TestCase):
    def test_independent_jobs_and_save_failure(self):
        def cfg(index):
            return {
                "batch_run": dict(run="demo", index=index, total=3, name=f"{index}.mp4")
            }

        first = cfg(0)
        first["batch_run"]["names"] = ["0.mp4", "1.mp4", "2.mp4"]
        with patch.object(console.tqdm, "write") as write:
            with console.report(first):
                self.assertIn("1/3 0.mp4", console.frame_title(first))
            text = write.call_args.args[0]
            self.assertIn("Waiting    2.mp4", text)
            self.assertIn("Saved 0", text)
            with console.report(first, saving=True):
                pass
            self.assertIn("Saved 1", write.call_args.args[0])
            with self.assertRaises(OSError), console.report(cfg(1), saving=True):
                raise OSError("failed save")
            with console.report(cfg(2), saving=True):
                pass
            text = write.call_args.args[0]
            self.assertIn("100% | Saved 2 | Failed 1", text)
            self.assertIn("Failed     1.mp4", text)
            self.assertNotIn("demo", console._runs)

    def test_single(self):
        with patch.object(console.tqdm, "write") as write, console.report({}):
            self.assertEqual(console.frame_title({}), "RV FaceSwap")
            write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
