import os
import sys
import time
import unittest

# Add src to path to ensure local package is found
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mtdata.utils.utils import parse_kv_or_json


class TestParseKvOrJson(unittest.TestCase):
    def test_dict_input(self):
        obj = {"a": 1, "b": "x"}
        out = parse_kv_or_json(obj)
        self.assertEqual(out, obj)
        self.assertIsNot(out, obj)

    def test_json_dict_string(self):
        out = parse_kv_or_json('{"a": 1, "b": "x"}')
        self.assertEqual(out, {"a": 1, "b": "x"})

    def test_json_list_of_pairs_string(self):
        out = parse_kv_or_json('[["a", 1], ["b", "x"]]')
        self.assertEqual(out, {"a": 1, "b": "x"})

    def test_duplicate_mapping_keys_cannot_override_other_values(self):
        for text in (
            'a=1 a=2', '{"a":1,"a":2}', '{"params":{"a":1,"a":2}}',
            '[["a",1],["a",2]]', '[[1,4],["1",2]]',
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "Duplicate mapping key"):
                parse_kv_or_json(text)
        self.assertEqual(parse_kv_or_json('{"a":1,"params":{"a":2}}'), {"a": 1, "params": {"a": 2}})

    def test_kv_string_equals(self):
        out = parse_kv_or_json("a=1 b=x")
        self.assertEqual(out, {"a": 1, "b": "x"})

    def test_kv_string_comma_separated_assignments(self):
        out = parse_kv_or_json("a=1,b=2 c=3")
        self.assertEqual(out, {"a": 1, "b": 2, "c": 3})

    def test_kv_string_preserves_commas_inside_value(self):
        out = parse_kv_or_json("methods=theta,naive,drift aggregation=mean")
        self.assertEqual(out, {"methods": "theta,naive,drift", "aggregation": "mean"})

    def test_kv_string_colon_token(self):
        out = parse_kv_or_json("a:1 b:x")
        self.assertEqual(out, {"a": 1, "b": "x"})

    def test_kv_string_colon_split_token(self):
        out = parse_kv_or_json("a: 1 b: x")
        self.assertEqual(out, {"a": 1, "b": "x"})

    def test_a_long_run_of_blanks_takes_no_time(self):
        """With 1,000 blanks one request held up the whole Web API for two seconds, and with 4,000 for minutes."""
        started = time.perf_counter()
        self.assertEqual(parse_kv_or_json("a=1" + " " * 1_500 + "b=2"), {"a": 1, "b": 2})
        self.assertEqual(parse_kv_or_json("a=x" + " " * 1_500 + "y"), {"a": "x y"})
        self.assertLess(time.perf_counter() - started, 1.0)

    def test_kv_string_accepts_wildcard_key(self):
        out = parse_kv_or_json("*=-3")
        self.assertEqual(out, {"*": -3})

    def test_kv_values_use_native_json_like_types(self):
        out = parse_kv_or_json(
            'enabled=false optional=null count=3 ratio=0.25 weights=[1,2] code="001"'
        )

        self.assertEqual(
            out,
            {
                "enabled": False,
                "optional": None,
                "count": 3,
                "ratio": 0.25,
                "weights": [1, 2],
                "code": "001",
            },
        )

    def test_nonfinite_and_unquoted_text_values_remain_strings(self):
        out = parse_kv_or_json("bad=NaN methods=theta,naive")

        self.assertEqual(out, {"bad": "NaN", "methods": "theta,naive"})

    def test_the_path_of_a_file_is_no_mapping(self):
        for path in (r"C:\Users\Admin", "C:/settings.json", "/tmp/settings.json", "settings.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Malformed mapping"):
                parse_kv_or_json(path)

    def test_rejects_partially_consumed_mapping(self):
        for value in (
            "n_sims 20 seed=42",
            "broken n_sims=20 seed=42",
            "n_sims=20,",
            "n_sims=20,,seed=42",
            "n_sims==20 seed=42",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_kv_or_json(value)


if __name__ == "__main__":
    unittest.main()
