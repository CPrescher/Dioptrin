import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import setup


class SelectRustTest(unittest.TestCase):
    def select(self, toolchain, release):
        env = {}
        output = f"rustc {release} (abc 2026-12-22)\nrelease: {release}\n"
        with mock.patch.object(
            setup.subprocess, "check_output", return_value=output
        ) as call:
            result = setup.select_rust(env, toolchain)
        self.assertEqual(call.call_args.kwargs["env"]["RUSTUP_TOOLCHAIN"], toolchain)
        self.assertEqual(env["RUSTUP_TOOLCHAIN"], toolchain)
        return result

    def test_pin_is_an_exact_release(self):
        self.assertRegex(setup.RUST_TOOLCHAIN, r"^\d+\.\d+\.\d+$")

    def test_matching_release_and_channel_are_accepted(self):
        self.assertIn("1.101.0", self.select("1.101.0", "1.101.0"))
        self.assertIn("1.102.0", self.select("stable", "1.102.0"))

    def test_other_compiler_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "rustc is 1.99.1"):
            self.select("1.101.0", "1.99.1")

    def test_missing_toolchain_names_the_install_command(self):
        with mock.patch.object(
            setup.subprocess,
            "check_output",
            side_effect=subprocess.CalledProcessError(1, "rustc"),
        ):
            with self.assertRaisesRegex(RuntimeError, "toolchain install 1.101.0"):
                setup.select_rust({}, "1.101.0")


if __name__ == "__main__":
    unittest.main()
