"""Keep the report's main grid separate from its fresh B=100 investigation."""
import subprocess
import unittest
from unittest.mock import patch

from project import run_report_grid


class ReportGridTests(unittest.TestCase):
    @patch("project.run_report_grid.subprocess.run")
    def test_main_and_followup_select_the_recorded_conditions(self, run):
        for study, tasks, budgets in (
            ("main", ["sms", "agnews", "imdb"], ["20", "50", "100", "150"]),
            ("followup", ["agnews", "imdb"], ["100"]),
        ):
            with self.subTest(study=study):
                run.reset_mock()
                run_report_grid.main([study, "--output", "outputs/test_report_grid_plan", "--resume"])
                conditions = []
                for call in run.call_args_list:
                    cmd = call.args[0]
                    conditions.append((cmd[cmd.index("--dataset")+1], cmd[cmd.index("--split-seed")+1]))
                    self.assertEqual(cmd[cmd.index("--seeds")+1:cmd.index("--budgets")], list("12345"))
                    self.assertEqual(cmd[cmd.index("--budgets")+1:cmd.index("--output")], budgets)
                    self.assertEqual("--force-fresh" in cmd, study == "followup")
                    self.assertIn("--resume", cmd)
                    self.assertTrue(call.kwargs["check"])
                self.assertEqual(conditions, [(d, s) for d in tasks for s in ("20261012", "20261104")])

    @patch("project.run_report_grid.subprocess.run", side_effect=subprocess.CalledProcessError(1, "runner"))
    def test_failure_stops_before_the_next_partition(self, run):
        with self.assertRaises(subprocess.CalledProcessError):
            run_report_grid.main(["main", "--output", "outputs/test_report_grid_plan", "--resume"])
        run.assert_called_once()
