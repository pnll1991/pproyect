"""Exercise the Bash launcher against an isolated, CPU-only stand-in for serve/server.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEXT = "docs/inkling2-mini/pproyect-text.json"
VISION = "docs/inkling2-mini/pproyect.json"
LONG = "docs/inkling2-mini/pproyect-long.json"


@unittest.skipUnless(shutil.which("bash") and os.name == "posix", "requires Bash on POSIX")
class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test checkout"
        self.root.mkdir()
        shutil.copy(ROOT / "pproyect.sh", self.root)
        self.file(".venv/bin/python").symlink_to(sys.executable)
        self.file("serve/server.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")

    def file(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def launch(self, *args, **overrides):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PPROYECT_")}
        output = subprocess.check_output(
            ["bash", str(self.root / "pproyect.sh"), *args], cwd=self.root.parent, env={**env, **overrides},
            text=True, timeout=10,
        )
        return json.loads(output)

    def test_quick_start_needs_only_documented_artifacts(self):
        argv = self.launch()
        self.assertEqual(argv, ["--engine", "maya", "--config", TEXT, "--host", "127.0.0.1", "--port", "18000"])
        cfg = json.loads((ROOT / argv[3]).read_text())
        self.assertEqual(cfg["exe"], "build/maya-ik2")
        self.assertEqual(cfg["tokenizer"], "ik2/tokenizer")
        self.assertFalse(cfg.get("vision"))
        args = cfg["args"]
        self.assertEqual(args[args.index("--model") + 1], "models/Inkling-2-Mini-UD-Q4_K_XL.gguf")
        self.assertEqual(args[args.index("--draft") + 1], "models/mtp.safetensors")
        self.assertEqual(args[args.index("--max-context") + 1], "131072")

    def test_long_context_uses_the_local_nvfp4_model_without_a_drafter(self):
        self.assertEqual(self.launch(PPROYECT_CONFIG=LONG)[3], LONG)
        cfg = json.loads((ROOT / LONG).read_text())
        args = cfg["args"]
        self.assertEqual(args[args.index("--model") + 1], json.loads((ROOT / VISION).read_text())["vision"]["model"])
        self.assertEqual(args[args.index("--max-context") + 1], "196608")
        self.assertEqual(cfg["env"]["IK2_KV"], "fp8")
        self.assertNotIn("--draft", args)
        self.assertNotIn("vision", cfg)

    def test_existing_installation_and_explicit_overrides(self):
        vision = json.loads((ROOT / VISION).read_text())["vision"]
        self.file(vision["model"]).touch()
        self.file(vision["mmproj"]).touch()
        self.assertEqual(self.launch()[3], TEXT)
        encoder = self.file(vision["exe"])
        encoder.touch()
        encoder.chmod(0o755)
        self.assertEqual(self.launch()[3], VISION)
        argv = self.launch("--config", TEXT, PPROYECT_CONFIG="my config.json", PPROYECT_PORT="8000",
                           PPROYECT_HOST="localhost")
        self.assertEqual(argv, ["--engine", "maya", "--config", "my config.json", "--host", "localhost",
                                "--port", "8000", "--config", TEXT])


if __name__ == "__main__":
    unittest.main()
