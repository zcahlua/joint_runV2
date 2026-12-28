"""Exercise queue.sh with a temporary recording stub. No runner or data imports."""
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import tempfile
import unittest


STUB = r"""
set -eu
printf '%s\0' "$@" >> "$TRACE"
printf '\0' >> "$TRACE"
case "$1" in
    smoke|preflight) step="$1:$3" ;;
    real) step="real:$3"
          if [[ "${!#}" == --exclude-train ]]; then step=exclude; fi ;;
    *) step="$1" ;;
esac
if [[ "$FAIL_STEP" == "$step" ]]; then exit "$FAIL_CODE"; fi
"""

GPU = [
    ["verify"], ["gpu-check"], ["preflight", "--part", "profile"], ["profile"],
    ["smoke", "--part", "router"],
    "router --stage train --steps 1000 --seeds 0 1 2 3 4".split(),
    ["smoke", "--part", "executor"],
    "executor --steps 1000 --depths 4 --seeds 0".split(), ["collect"],
]
EXPAND = [
    ["verify"], ["gpu-check"], ["smoke", "--part", "executor"],
    "executor --steps 1000 --depths 4 5 6 7 --seeds 0 1 2 3 4".split(), ["collect"],
]
CPU = [["verify"], ["preflight", "--part", "cpu"]]
ZINC = "real --dataset ZINC --split val".split()


class Queue(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        package = self.root / "fake package"
        package.mkdir()
        self.queue = package / "queue.sh"
        copyfile(Path(__file__).with_name("queue.sh"), self.queue)
        (package / "run.sh").write_text(STUB)

    def invoke(self, *args, fail="", code=7, expected=0, **settings):
        trace = self.root / "args"
        trace.write_bytes(b"")
        # No user environment, real panel path, accelerator selection or startup script.
        env = dict(PATH=os.defpath, TRACE=str(trace), FAIL_STEP=fail,
                   FAIL_CODE=str(code), **settings)
        result = subprocess.run(["bash", self.queue, *args], cwd=self.root, env=env,
                                capture_output=True, text=True, timeout=10)
        self.log = result.stdout + result.stderr
        self.assertEqual(result.returncode, expected, self.log)
        calls = [row.split("\0") for row in trace.read_text().split("\0\0") if row]
        for call in calls:
            self.assertFalse({"--open-test", "--include-test", "test", "joint"} & set(call))
        return calls

    def test_gpu_and_expand(self):
        self.assertEqual(self.invoke("gpu"), GPU)
        self.assertEqual(self.invoke("expand"), EXPAND)
        self.assertEqual(self.invoke("expand", fail="smoke:executor", expected=1),
                         EXPAND[:3] + [["collect"]])

    def test_gpu_independent_failures(self):
        for fail, blocked in [("preflight:profile", "profile"), ("profile", None),
                              ("smoke:router", "router"), ("router", None),
                              ("smoke:executor", "executor"), ("executor", None)]:
            with self.subTest(fail=fail):
                calls = self.invoke("gpu", fail=fail, expected=1)
                self.assertEqual(calls, [cmd for cmd in GPU if cmd[0] != blocked])
        self.assertEqual(self.invoke("gpu", fail="collect", expected=7), GPU)

    def test_shared_checks_and_interrupts_stop_queue(self):
        for mode in ("gpu", "expand"):
            self.assertEqual(self.invoke(mode, fail="verify", expected=7), GPU[:1])
            self.assertEqual(self.invoke(mode, fail="gpu-check", expected=7), GPU[:2])
        self.assertEqual(self.invoke("cpu", fail="preflight:cpu", expected=7, ZINC_JSON="fake"), CPU)
        self.assertEqual(self.invoke("gpu", fail="profile", code=130, expected=130), GPU[:4])

    def test_ordered_and_separate_files(self):
        val = "val $(touch injected) ; * --open-test.jsonl"
        train = "--train file.jsonl"
        (self.root / val).touch()
        (self.root / train).touch()
        primary = ZINC + ["--data=" + val]
        basic = CPU + [primary]
        self.assertEqual(self.invoke("cpu", ZINC_JSON=val, ZINC_TRAIN_JSON=train),
                         basic + [primary + ["--train-data=" + train, "--exclude-train"], ["collect"]])
        self.assertFalse((self.root / "injected").exists())
        (self.root / (val + ".source.json")).touch()
        self.assertEqual(self.invoke("cpu", ZINC_JSON=val),
                         basic + [primary + ["--exclude-train"], ["collect"]])

    def test_missing_train(self):
        for train in ("", "absent.jsonl"):
            self.assertEqual(self.invoke("cpu", ZINC_JSON="val", ZINC_TRAIN_JSON=train),
                             CPU + [ZINC + ["--data=val"], ["collect"]])
            self.assertIn("--exclude-train skipped", self.log)

    def test_pyg_optional_train(self):
        data = self.root / "PyG cache" / "subset" / "processed"
        data.mkdir(parents=True)
        (data / "val.pt").touch()
        primary = ZINC + ["--trusted-pyg=PyG cache"]
        basic = CPU + [["preflight", "--part", "pyg"], primary]
        self.assertEqual(self.invoke("cpu", ZINC_PYG="PyG cache"), basic + [["collect"]])
        self.assertIn("--exclude-train skipped", self.log)
        (data / "train.pt").touch()
        self.assertEqual(self.invoke("cpu", ZINC_PYG="PyG cache"),
                         basic + [primary + ["--exclude-train"], ["collect"]])

    def test_cpu_independent_failures(self):
        raw = self.root / "TU data" / "MUTAG" / "raw"
        raw.mkdir(parents=True)
        (raw / "MUTAG_graph_indicator.txt").touch()
        tail = [["real", "--dataset", "MUTAG", "--data=TU data"], ["collect"]]
        options = dict(TU_ROOT="TU data", expected=1)
        self.assertEqual(self.invoke("cpu", fail="preflight:pyg", ZINC_PYG="fake", **options),
                         CPU + [["preflight", "--part", "pyg"]] + tail)
        (self.root / "data.source.json").touch()
        primary = ZINC + ["--data=data"]
        self.assertEqual(self.invoke("cpu", fail="real:ZINC", ZINC_JSON="data", **options),
                         CPU + [primary] + tail)
        self.assertEqual(self.invoke("cpu", fail="exclude", ZINC_JSON="data", **options),
                         CPU + [primary, primary + ["--exclude-train"]] + tail)
        self.assertIn("Failed: real ZINC --exclude-train", self.log)

    def test_tu_only_continues_after_panel_failure(self):
        panels = []
        for name in ("MUTAG", "PROTEINS", "COLLAB"):
            (self.root / (name + "_graph_indicator.txt")).touch()
            panels.append(["real", "--dataset", name, "--data=."])
        self.assertEqual(self.invoke("cpu", TU_ROOT=".", fail="real:MUTAG", expected=1),
                         CPU + panels + [["collect"]])
        self.assertIn("Failed: real MUTAG", self.log)

    def test_reject_ambiguous_inputs_and_extra_arguments(self):
        for args in ((), ("joint",), ("gpu", "--open-test"), ("cpu", "--include-test")):
            self.assertEqual(self.invoke(*args, expected=2), [])
        for options in (dict(ZINC_JSON="val", ZINC_PYG="pyg"), dict(ZINC_TRAIN_JSON="train"),
                        dict(ZINC_PYG="pyg", ZINC_TRAIN_JSON="train")):
            self.assertEqual(self.invoke("cpu", expected=2, **options), [])
        self.assertEqual(self.invoke("cpu", expected=2), CPU)
