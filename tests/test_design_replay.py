"""Actual design handoffs, channel-wise discrepancies and archived report limits."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from photonsmith import cli
from photonsmith.configuration import configuration_body, validation_harmonics
from photonsmith.convergence import power_check, spectral_study
from photonsmith.physics import DEFAULT_PARAMS
from photonsmith.reporting import validate_design


class DesignReplayTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def submit(self, action, src, name, *args):
        out = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            cli.main([action, "--config", str(src), "--output", str(out), *args])
        result = json.loads(out.read_bytes())
        self.assertEqual(result["source_configuration_sha256"], hashlib.sha256(src.read_bytes()).hexdigest())
        return result

    def test_nondefault_optimization_and_validation_are_replayable_as_configurations(self):
        settings = dict(params=DEFAULT_PARAMS.tolist(), material_index=2.25, min_feature=.3,
                        wavelength=1.425, target_order=-1, harmonics=9,
                        independent={"nx": 96, "steps_per_layer": 45})
        src = self.root / "config.json"
        src.write_text(json.dumps(settings))
        design = self.submit("optimize", src, "chosen.json", "--method", "random", "--iterations", "2")
        validation = self.submit("validate", self.root / "chosen.json", "report.json")
        reopened = self.submit("simulate", self.root / "report.json", "reopened.json")
        for key in settings:
            expected = design["params"] if key == "params" else settings[key]
            self.assertEqual(design[key], expected)
            self.assertEqual(validation["configuration"][key], expected)
            self.assertEqual(reopened[key], expected)
        self.assertAlmostEqual(design["efficiency"], validation["primary_efficiency"], places=12)
        self.assertAlmostEqual(design["efficiency"], reopened["efficiency"], places=12)
        self.assertEqual(reopened["constraint_audit"]["requested_lateral_min_um"], .3)

    def test_refinement_after_low_order_search_is_explicit(self):
        path = self.root / "coarse.json"
        path.write_text(json.dumps({"harmonics": 5, "material_index": 1.0}))
        with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            self.submit("validate", path, "checked.json")
        self.assertIn("--final-harmonics", error.getvalue())
        self.assertFalse((self.root / "checked.json").exists())
        result = self.submit("validate", path, "checked.json", "--final-harmonics", "7")
        self.assertEqual(result["configuration"]["harmonics"], 7)
        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_incomplete_historical_results_never_fall_back_to_a_different_design(self):
        for old in ({"primary_efficiency": .4, "spectral_convergence": []},
                    {"params": DEFAULT_PARAMS.tolist(), "forward_evaluations": 3, "history": []}):
            with self.assertRaisesRegex(ValueError, "original"):
                configuration_body(old)

    def test_spectral_failure_outside_the_target_also_blocks_validation(self):
        # Regression witness from a seeded exploratory sweep, not a statistical holdout.
        config = dict(
            params=[.7441516905310592, .36143157836917644, .3498751435927992,
                    .635493454955976, .9920549361084013, .8652034006969491],
            wavelength=1.4096688908223178, material_index=2.1485992540113905, target_order=0)
        result = validate_design(**config, harmonics=9)
        self.assertTrue(result["target_power_passed"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_checks"], ["spectral"])
        check = result["power_checks"]["spectral"]
        self.assertEqual(check["observable"], "T[-1]")
        self.assertEqual(check["resolutions"], ["M5", "M7", "M9"])
        self.assertAlmostEqual(check["max_change"], .00523062935, places=7)
        self.assertLess(result["spectral_last_delta"], .003)
        study = spectral_study(**config, orders=[3, 5, 7, 9], backend="legacy", independent=True)
        self.assertEqual(check, study["spectral_check"])
        self.assertAlmostEqual(result["power_checks"]["cross_solver"]["max_change"],
                               study["independent_comparison"]["finest_cross_solver_max_power_difference"])

    def test_power_limits_are_strict_and_include_total_change(self):
        def row(m, t):
            return dict(harmonics=m, T=[t, t], R=[.5-t, .5-t],
                        transmission=2*t, reflection=1-2*t)
        check = power_check([row(5,.125), row(7,.25)], [-1, 1], .25)
        self.assertEqual(check["observable"], "total T")
        self.assertFalse(check["passed"])

    def test_fine_field_uses_the_same_terminal_solve(self):
        from photonsmith.convergence import solve
        with patch("photonsmith.convergence.solve", wraps=solve) as solver:
            result = validate_design(DEFAULT_PARAMS, material_index=1.0, harmonics=7, fine=True)
        self.assertEqual(solver.call_count, 3)
        self.assertEqual([call.kwargs["fields"] for call in solver.call_args_list], [False, False, True])
        self.assertTrue(result["passed"])
        self.assertTrue(np.isfinite(result["complex_field_relative_l2"]))


class HandlerReplayTests(unittest.TestCase):
    """Exercise the real request handler and solver without needing a socket."""

    def submit(self, action, config):
        from photonsmith.server import Handler

        request = Handler.__new__(Handler)
        request.path = "/api/" + action
        body = json.dumps(config).encode()
        request.headers = {"Content-Length": str(len(body))}
        request.rfile = io.BytesIO(body)
        response = []
        request.send_json = lambda data, status=200: response.append((status, data))
        request.do_POST()
        self.assertEqual(len(response), 1)
        json.dumps(response[0][1], allow_nan=False)
        return response[0]

    def test_optimization_distinguishes_search_field_and_validation_resolutions(self):
        status, chosen = self.submit("optimize", dict(
            method="random", iterations=1, min_feature=.30, material_index=2.1,
        ))
        self.assertEqual(status, 200)
        self.assertEqual(chosen["provenance"]["history_harmonics"], 5)
        self.assertEqual(chosen["harmonics"], chosen["provenance"]["harmonics"])
        self.assertEqual(chosen["harmonics"], 9)
        config = chosen["validation"]["configuration"]
        self.assertEqual(config["harmonics"], 13)
        self.assertEqual(validation_harmonics(chosen), 13)
        self.assertEqual(config["params"], chosen["params"])
        self.assertEqual(config["min_feature"], .3)
        self.assertEqual(config["material_index"], 2.1)

    def test_failed_comparison_keeps_no_success_and_releases_the_solver(self):
        from photonsmith.quality import NumericalRefusal
        with patch("photonsmith.convergence.solve", side_effect=NumericalRefusal("test refusal")):
            status, result = self.submit("validate", {})
        self.assertEqual(status, 422)
        self.assertEqual(result["code"], "numerical-refusal")
        self.assertNotIn("passed", result)
        self.assertEqual(self.submit("validate", {"period": 2.7})[0], 400)
        status, result = self.submit("validate", {"material_index": 1., "harmonics": 7})
        self.assertEqual(status, 200)
        self.assertTrue(result["passed"])

    def test_http_field_and_optimization_preserve_fine_grid_in_actual_terminal_replay(self):
        settings = dict(params=DEFAULT_PARAMS.tolist(), material_index=2.25, min_feature=.30,
                        wavelength=1.425, target_order=-1, harmonics=13,
                        independent={"nx":128, "steps_per_layer":60}, method="random", iterations=2)
        status, chosen = self.submit("optimize", settings)
        self.assertEqual(status, 200)
        attached = chosen["validation"]
        self.assertTrue(attached["passed"])
        self.assertEqual(chosen["independent"], settings["independent"])
        status, field = self.submit("simulate", attached["configuration"])
        self.assertEqual(status, 200)
        self.assertEqual(field["independent"], settings["independent"])
        with TemporaryDirectory() as directory:
            for name, data in (("chosen", chosen), ("field", field)):
                source = Path(directory) / (name + ".json")
                output = Path(directory) / (name + "-validation.json")
                source.write_text(json.dumps(data))
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main(["validate", "--config", str(source), "--output", str(output)])
                checked = json.loads(output.read_bytes())
                for key in ("configuration", "power_checks", "complex_field_relative_l2",
                            "independent_efficiency", "failed_checks", "passed"):
                    self.assertEqual(checked[key], attached[key], key)
        archived = dict(chosen)
        del archived["independent"]
        self.assertEqual(configuration_body(archived)["independent"], settings["independent"])
        archived["independent"] = {"nx":96, "steps_per_layer":45}
        with self.assertRaisesRegex(ValueError, "disagree"):
            configuration_body(archived)

    def test_incomplete_validation_records_are_never_supplied_default_physics(self):
        import photonsmith.configuration as config

        complete = dict(params=DEFAULT_PARAMS.tolist(), material_index=2.25, min_feature=.3,
                        wavelength=1.425, target_order=-1, harmonics=13, period=2.4, layer_height=.3,
                        independent={"nx":128, "steps_per_layer":60})
        self.assertEqual(config.parse_config({"wavelength":1.425})["material_index"], 2.)
        with TemporaryDirectory() as directory, patch("photonsmith.cli.public_simulation") as solver:
            src, out = Path(directory)/"record.json", Path(directory)/"result.json"
            for missing in complete:
                with self.subTest(missing=missing):
                    record = {"schema":"photonsmith-validation-v2", "configuration":dict(complete)}
                    del record["configuration"][missing]
                    src.write_text(json.dumps(record))
                    error = io.StringIO()
                    with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as exc:
                        cli.main(["simulate","--config",str(src),"--output",str(out)])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(missing, error.getvalue())
                    self.assertFalse(out.exists())
                    self.assertEqual(self.submit("simulate", record)[0], 400)
            solver.assert_not_called()
        self.assertEqual(self.submit("simulate", {"independent":None})[0], 400)
