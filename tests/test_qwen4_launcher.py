"""Exercise the six launch modes without a DSP, a server, or real model weights."""

import contextlib
import io
import os
from pathlib import Path
import sys
import termios
import tty
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen4_launcher as launcher


class LauncherTest(unittest.TestCase):
    def setUp(self):
        self.absent = set()
        for patch in (
            mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=True),
            mock.patch.object(launcher, "weight_ready", lambda path: path.name not in self.absent),
            mock.patch.object(launcher, "runtime_errors", return_value=[]),
            mock.patch.object(launcher, "detect_bin_dir", return_value="/bin"),
            mock.patch.object(launcher, "detect_model_dir", return_value="/models/qwen4-stock-packed"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def launch(self, *args, keys=()):
        with contextlib.redirect_stdout(io.StringIO()) as output, \
                mock.patch.object(sys.stdin, "isatty", return_value=True), \
                mock.patch.object(output, "isatty", return_value=True), \
                mock.patch.object(launcher, "read_key", side_effect=keys), \
                mock.patch.object(launcher, "launch_server", return_value=0) as start:
            self.assertEqual(launcher.main(list(args)), 0)
            self.screen = output.getvalue()
            if start.called:
                start.assert_called_once()
                return start.call_args.args[0]

    def test_menu_and_cli_commands_match(self):
        cases = [
            ("v75-demand", 4, "none", 0, "off"),
            ("v75-vision", 4, launcher.VISION_Q4, 90, "off"),
            ("v75-stock", 8, "none", 0, "off"),
            ("v75-loop-auto", 4, "none", 0, "auto"),
            ("v75-loop-3x", 4, "none", 0, "t3"),
            ("v75-precision", 8, launcher.VISION_Q8, 72, "off"),
        ]
        self.assertEqual(list(launcher.MENU_KEYS), list("123456"))
        for number, (name, top_k, vision, split, loop) in enumerate(cases, 1):
            with self.subTest(name=name):
                cfg = self.launch("--menu", keys=[str(number), "ENTER"])
                self.assertEqual(cfg.preset.key, name)
                cmd, env = launcher.build_command(cfg)
                self.assertEqual((cmd, env), launcher.build_command(self.launch("--preset", name)))
                self.assertEqual(cfg.preset.top_k, top_k)
                self.assertEqual("--eq4" in cmd, top_k == 4)
                self.assertEqual(cmd[cmd.index("--vision") + 1], vision)
                self.assertEqual(cfg.vit_split, split)
                self.assertEqual("--cpu-vision" in cmd, not split)
                self.assertEqual(cmd[cmd.index("--loop-mode") + 1] if "--loop-mode" in cmd else "off", loop)
                self.assertEqual(cfg.preset.dense, "qwen4_dense.bin" if number == 6 else "qwen4_dense_q4.bin")
                self.assertEqual(cfg.preset.t2_mb, 4096 if number == 6 else 6144)
                self.assertEqual(cmd[cmd.index("--mtp") + 1], "2")
                self.assertEqual(cmd[cmd.index("--spec-p") + 1], "4")
                for flag in ("Q4_ADAPTIVE_PREFETCH", "Q4_DEMAND_FIRST", "Q4_IO_COORD", "Q4_L1_LOOKAHEAD"):
                    self.assertEqual(env[flag], "1")
                self.assertEqual(env["Q4_PREFILL_HMX"], "fp16")

    def test_default_and_cli_only_presets(self):
        default = self.launch()
        launcher.detect_model_dir.assert_called_once_with(None, "stock", prefer_obliterated=False)
        self.assertEqual(default.preset.key, "v75-demand")
        self.assertEqual(default, self.launch("--menu", keys=["ENTER"]))
        self.assertIsNone(self.launch("--menu", keys=[*"fuz789xyrvtn", "q"]))
        for preset in launcher.MENU_PRESETS:
            self.assertIn(preset.menu_name, self.screen)
        for label in ("Step 2B", "Turbo", "Low-RAM", "Router bias", "MTP draft"):
            self.assertNotIn(label, self.screen)
        for name in ("v75", "step2b", "fast", "stock", "turbo", "loop-auto", "loop-3x",
                     "precision", "compact", "text", "text-mtp", "precision-text", "compact-text"):
            self.assertEqual(self.launch("--preset", name).preset.key, name)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.launch("--menu", "--preset", "step2b")

    def test_text_modes_without_vision_and_arrow_wrap(self):
        self.absent.update((launcher.VISION_Q4, launcher.VISION_Q8))
        cfg = self.launch("--menu", keys=["DOWN", "ENTER"])
        self.assertEqual(cfg.preset.key, "v75-stock")
        self.assertEqual(self.launch("--menu", keys=["UP", "ENTER"]).preset.key, "v75-loop-3x")
        self.absent.add(launcher.LOOP)
        missing = launcher.preset_availability(cfg)
        self.assertEqual([k for k, files in missing.items() if not files], ["1", "3"])
        self.assertIsNone(self.launch("--menu", keys=["4", "q"]))
        self.assertIn(launcher.LOOP, self.screen)

    def test_vision_fallback_and_precision_requirement(self):
        self.absent.add(launcher.VISION_Q4)
        cfg = self.launch("--menu", keys=["2", "ENTER"])
        self.assertEqual((cfg.vision_file, cfg.vit_split), (launcher.VISION_Q8, 72))
        self.absent.clear()
        self.absent.add(launcher.VISION_Q8)
        self.assertEqual(launcher.preset_availability(cfg)["6"], [launcher.VISION_Q8])
        self.assertEqual(self.launch("--preset", "precision").vision_file, launcher.VISION_Q4)
        self.assertIsNone(self.launch("--menu", keys=["6", "q"]))

    def test_queued_terminal_input(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        # Disable echo so the test terminal has no pending output to drain.
        tty.setraw(slave, termios.TCSANOW)
        os.set_blocking(slave, False)
        with mock.patch.object(sys, "stdin") as terminal:
            terminal.fileno.return_value = slave
            os.write(master, b"2\x1b[B\r")
            self.assertEqual([launcher.read_key() for _ in range(3)], ["2", "DOWN", "ENTER"])

    def test_line_input_and_list(self):
        with mock.patch.object(sys.stdin, "isatty", return_value=False), \
                mock.patch("builtins.input", side_effect=["5"]), \
                mock.patch.object(launcher, "launch_server", return_value=0) as start, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(["--menu"]), 0)
            self.assertEqual(start.call_args.args[0].preset.key, "v75-loop-3x")
        self.assertIsNone(self.launch("--list"))
        menu, additional = self.screen.split("Additional command-line presets")
        self.assertEqual(menu.count("--preset "), 6)
        self.assertNotIn("step2b", menu)
        self.assertIn("--preset step2b", additional)

    def test_explicit_overrides_survive_selection(self):
        self.absent.add(launcher.MTP_EXPERTS)
        cfg = self.launch("--menu", "--mtp", "0", "--max-seq", "65536", "--embed", launcher.EMBED,
                          keys=["2", "5", "3", "ENTER"])
        self.assertEqual((cfg.mtp_k, cfg.max_seq, cfg.embed_file), (0, 65536, launcher.EMBED))
        self.assertEqual((cfg.preset.key, cfg.vision_file, cfg.preset.loop_mode), ("v75-stock", "none", "off"))


if __name__ == "__main__":
    unittest.main()
