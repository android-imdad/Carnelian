import unittest

from serve import server


class LoraArgsTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(server.lora_args({}, []), [])

    def test_single_string_and_relative_cwd(self):
        self.assertEqual(server.lora_args({"lora": "/abs/a.gguf"}, []), ["--lora", "/abs/a.gguf"])
        self.assertEqual(
            server.lora_args({"lora": "rel/a.gguf:0.75", "cwd": "/opt/models"}, []),
            ["--lora", "/opt/models/rel/a.gguf:0.75"],
        )

    def test_stacked_list_and_dicts_with_global_scale(self):
        cfg = {
            "lora": "/adapters/pi",
            "loras": [{"path": "heretic.gguf", "scale": 0.6}, "/adapters/unc:0.4"],
            "lora_scale": 1.1,
            "cwd": "/mnt/loras",
        }
        self.assertEqual(
            server.lora_args(cfg, []),
            [
                "--lora", "/adapters/pi",
                "--lora", "/mnt/loras/heretic.gguf:0.6",
                "--lora", "/adapters/unc:0.4",
                "--lora-scale", "1.1",
            ],
        )

    def test_does_not_duplicate_existing_lora_scale(self):
        self.assertEqual(
            server.lora_args({"lora": "/a", "lora_scale": 0.5}, ["--lora-scale", "0.8"]),
            ["--lora", "/a"],
        )
        self.assertEqual(
            server.lora_args({"lora": "/a", "lora_scale": 0.5}, ["--lora-scale=0.8"]),
            ["--lora", "/a"],
        )

    def test_strip_lora_scale_args_handles_both_forms_and_user_args_override(self):
        self.assertEqual(
            server._strip_lora_scale_args(["--ctx", "4096", "--lora-scale", "0.5", "--kv", "int8"]),
            ["--ctx", "4096", "--kv", "int8"],
        )
        self.assertEqual(
            server._strip_lora_scale_args(["--ctx", "4096", "--lora-scale=0.5", "--kv", "int8"]),
            ["--ctx", "4096", "--kv", "int8"],
        )
        self.assertEqual(
            server._strip_lora_scale_args(["--lora-scale", "--kv", "int8"]),
            ["--kv", "int8"],
        )
        cfg = {
            "args": ["--ctx", "4096", "--lora-scale", "0.3"],
            "user_args": ["--lora-scale=0.5", "--spec", "4"],
            "lora": "/abs/a.gguf",
        }
        for key in ("args", "user_args"):
            cfg[key] = server._strip_lora_scale_args(cfg[key])
        cfg["lora_scale"] = 1.25
        merged = server.user_args.merge(cfg["args"], server.user_args.capture(cfg))
        merged += server.lora_args(cfg, merged)
        self.assertEqual(merged.count("--lora-scale"), 1)
        self.assertEqual(merged[merged.index("--lora-scale") + 1], "1.25")
        self.assertIn("--spec", merged)

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            server.lora_args({"lora": 123}, [])
        with self.assertRaises(ValueError):
            server.lora_args({"lora": [{"scale": 1.0}]}, [])
        with self.assertRaises(ValueError):
            server.lora_args({"lora_scale": True}, [])
        with self.assertRaises(ValueError):
            server.lora_args({"lora_scale": float("nan")}, [])


if __name__ == "__main__":
    unittest.main()
