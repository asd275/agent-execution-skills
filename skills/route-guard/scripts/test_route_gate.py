"""Decision and persistent-CLI regression tests; no external services or model calls."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("route_gate.py")
SPEC = importlib.util.spec_from_file_location("route_gate", SCRIPT)
g = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g)


class RouteGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.serial = 0
        self.p = g.policy(g.POLICY)
        self.contract = {
            "goal": "Deliver the existing export with correct filtering",
            "context": "windows-fixture-v1",
            "constraints": ["Keep export format and existing permissions"],
            "route_locked": False,
            "checks": [
                {"id": "goal", "signal": "goal", "op": "eq", "value": True, "procedure": "run filter test"},
                {"id": "stable", "signal": "stable", "op": "eq", "value": True, "procedure": "run format regression"},
            ],
            "route": {"mechanism": "native-api@1", "implementation": "src/export.py::primary", "premises": ["supported"]},
            "premises": [{"id": "supported", "signal": "supported", "op": "eq", "value": True,
                          "procedure": "Check required export capability on target",
                          "control": {"signal": "control", "op": "eq", "value": True},
                          "methods": {"runtime": "minimal runtime reproduction", "contract": "installed API capability check"}}],
            "retry_ready": {"signal": "ready", "op": "eq", "value": True},
            "prior_evidence": [str(self.obs())],
        }
        self.s = self.init()

    def obs(self, raw=None, **signals):
        self.serial += 1
        base = {"goal": False, "stable": True, "ready": False, "supported": True,
                "control": True, "cause": False}
        base.update(signals)
        output = self.root / f"raw-{self.serial}.log"
        output.write_text(raw if raw is not None else f"execution {self.serial}: {json.dumps(base)}", encoding="utf-8")
        target = self.root / f"observation-{self.serial}.json"
        target.write_text(json.dumps({"context": "windows-fixture-v1", "signals": base,
                                      "sources": [output.name]}), encoding="utf-8")
        return target

    def init(self):
        return g.initialize(copy.deepcopy(self.contract), copy.deepcopy(self.p), self.root)

    def proposal(self, kind="repair", **extra):
        self.serial += 1
        data = {"id": f"trial-{self.serial}", "kind": kind,
                "hypothesis": f"local cause at operation {self.serial}", "variable": "one local input",
                "prediction": {"signal": "cause", "op": "eq", "value": True},
                "operation": "run one bounded check", "scope": "isolated task files", "max_seconds": 60}
        if kind == "diagnose":
            data.update({"target_check": "goal", "if_true_action": "repair this verified local cause",
                         "if_false_action": "exclude this local remedy"})
        data.update(extra)
        return data

    def run_trial(self, q, obs=None, end=101):
        allowed = g.begin(self.s, q, self.root, now=100)
        self.assertEqual(allowed["decision"], "ALLOW")
        return g.finish(self.s, obs if obs is not None else self.obs(), now=end)

    def exhausted(self):
        self.run_trial(self.proposal())
        self.run_trial(self.proposal("diagnose"))
        self.run_trial(self.proposal("diagnose"))
        self.assertTrue(g.status(self.s)["bounded_search_exhausted"])

    def refuted(self):
        for method in ("runtime", "contract"):
            q = self.proposal("diagnose", premise_id="supported", method=method)
            self.run_trial(q, self.obs(supported=False))
        self.assertEqual(g.status(self.s)["refuted_premises"], ["supported"])

    def candidate(self, major=False, **extra):
        checkpoint = self.root / "checkpoint.patch"
        if not checkpoint.exists():
            checkpoint.write_text("saved task diff and new-file manifest", encoding="utf-8")
        r = {"mechanism": "service-api@2" if major else "native-api@1",
             "implementation": "src/export.py::candidate", "premises": []}
        source = self.root / "candidate.py"
        if not source.exists():
            source.write_text("def export_report(rows): return rows", encoding="utf-8")
        return self.proposal("candidate", route=r, target_check="goal", isolation="temporary adapter fixture",
                             candidate_files=[str(source)],
                             preservation={"checkpoint": str(checkpoint), "reuse": ["format regression"],
                                           "abandon": ["old adapter only"], "recovery": "restore verified task snapshot"}, **extra)

    def test_first_failure_is_imported_and_not_free(self):
        self.assertEqual(g.status(self.s)["trials_used"], 1)
        self.assertEqual(g.status(self.s)["no_progress"], 1)

    def test_same_error_enters_review_and_cannot_keep_patching(self):
        self.run_trial(self.proposal())
        self.assertEqual(g.status(self.s)["state"], "REVIEW")
        with self.assertRaisesRegex(g.GateError, "unused confirmed"):
            g.begin(self.s, self.proposal(), self.root)
        with self.assertRaisesRegex(g.GateError, "no route refutation"):
            g.begin(self.s, self.candidate(), self.root)

    def test_more_logs_are_bounded_and_duplicate_output_does_not_count_twice(self):
        self.run_trial(self.proposal())
        for _ in range(2):
            self.run_trial(self.proposal("diagnose"), self.obs(raw="same raw execution copied"))
        self.assertFalse(g.status(self.s)["switch_evidence"])
        with self.assertRaisesRegex(g.GateError, "diagnostic allocation"):
            g.begin(self.s, self.proposal("diagnose"), self.root)

    def test_unknown_and_aborted_diagnosis_are_not_falsification(self):
        self.run_trial(self.proposal())
        for _ in range(2):
            g.begin(self.s, self.proposal("diagnose"), self.root, now=100)
            g.finish(self.s, abort_reason="tool unavailable", now=101)
        self.assertFalse(g.status(self.s)["switch_evidence"])
        self.assertEqual(g.status(self.s)["diagnostics_used"], 2)

    def test_recovered_transient_allows_exactly_one_bounded_retry(self):
        self.p["review_after_no_progress"] = 10
        self.s = self.init()
        q = self.proposal("retry", restored_evidence=str(self.obs(ready=True)))
        self.run_trial(q, self.obs(ready=True))
        self.s["stats"]["last_signals"]["ready"] = False
        with self.assertRaisesRegex(g.GateError, "retry allocation"):
            g.begin(self.s, self.proposal("retry", restored_evidence=str(self.obs(ready=True))), self.root)

    def test_retry_without_observed_recovery_is_denied(self):
        with self.assertRaisesRegex(g.GateError, "no observed recovery"):
            g.begin(self.s, self.proposal("retry", restored_evidence=str(self.obs())), self.root)

    def test_one_controlled_refutation_triggers_review_but_not_switch(self):
        q = self.proposal("diagnose", premise_id="supported", method="runtime")
        self.run_trial(q, self.obs(supported=False))
        self.assertEqual(g.status(self.s)["state"], "REVIEW")
        self.assertFalse(g.status(self.s)["switch_evidence"])

    def test_two_methods_with_same_conclusion_can_refute(self):
        self.refuted()
        with self.assertRaisesRegex(g.GateError, "refuted premise"):
            g.begin(self.s, self.proposal(), self.root)

    def test_failed_environment_control_cannot_refute_or_bypass_via_soft_path(self):
        for method in ("runtime", "contract"):
            q = self.proposal("diagnose", premise_id="supported", method=method)
            self.run_trial(q, self.obs(supported=False, control=False))
        self.assertFalse(g.status(self.s)["switch_evidence"])

    def test_same_refutation_method_does_not_count_as_two(self):
        for _ in range(2):
            self.run_trial(self.proposal("diagnose", premise_id="supported", method="runtime"), self.obs(supported=False))
        self.assertFalse(g.status(self.s)["switch_evidence"])

    def test_candidate_retaining_refuted_premise_is_denied(self):
        self.refuted()
        q = self.candidate(major=True)
        q["route"]["premises"] = ["supported"]
        with self.assertRaisesRegex(g.GateError, "retains a refuted"):
            g.begin(self.s, q, self.root)

    def test_exhausted_local_plan_allows_probe_not_unproven_commit(self):
        self.exhausted()
        with self.assertRaisesRegex(g.GateError, "No uncommitted proven"):
            g.commit(self.s, {"candidate": "unrun"})
        q = self.candidate()
        self.run_trial(q, self.obs(goal=True, cause=True))
        self.assertEqual(g.commit(self.s, {"candidate": q["id"]})["decision"], "COMMITTED")

    def test_candidate_regression_blocks_commit(self):
        self.exhausted()
        q = self.candidate()
        out = self.run_trial(q, self.obs(goal=True, stable=False, cause=True))
        self.assertEqual(out["candidate_outcome"], "failed")
        with self.assertRaisesRegex(g.GateError, "No uncommitted proven"):
            g.commit(self.s, {"candidate": q["id"]})

    def test_unfinished_candidate_prevents_parallel_trial(self):
        self.exhausted()
        g.begin(self.s, self.candidate(), self.root, now=100)
        with self.assertRaisesRegex(g.GateError, "active trial"):
            g.begin(self.s, self.candidate(major=True), self.root)

    def test_expired_candidate_consumes_budget_and_cannot_become_success(self):
        self.exhausted()
        out = self.run_trial(self.candidate(), self.obs(goal=True, cause=True), end=200)
        self.assertEqual(out["candidate_outcome"], "unknown")
        self.assertEqual(self.s["candidate_probes"], 1)
        with self.assertRaisesRegex(g.GateError, "unknown candidate"):
            g.begin(self.s, self.candidate(major=True), self.root)

    def test_proven_candidate_blocks_more_exploration(self):
        self.exhausted()
        self.run_trial(self.candidate(), self.obs(goal=True, cause=True))
        with self.assertRaisesRegex(g.GateError, "proven candidate"):
            g.begin(self.s, self.candidate(major=True), self.root)

    def test_major_change_needs_real_user_decision_reference(self):
        self.refuted()
        q = self.candidate(major=True)
        self.run_trial(q, self.obs(goal=True, cause=True))
        decision = {"candidate": q["id"]}
        self.assertEqual(g.commit(self.s, decision)["decision"], "NEED_USER")
        decision["authorization"] = {"target": self.s["candidates"][-1]["route_key"],
                                     "source": "trusted user message reference", "quote": "Use the verified service route"}
        self.assertEqual(g.commit(self.s, decision)["decision"], "COMMITTED")

    def test_explicit_route_lock_also_blocks_autonomous_local_replacement(self):
        self.contract["route_locked"] = True
        self.s = self.init()
        self.exhausted()
        q = self.candidate()
        self.run_trial(q, self.obs(goal=True, cause=True))
        self.assertEqual(g.commit(self.s, {"candidate": q["id"]})["decision"], "NEED_USER")

    def test_changed_checkpoint_and_evidence_cannot_be_used_for_commit(self):
        self.exhausted()
        q = self.candidate()
        self.run_trial(q, self.obs(goal=True, cause=True))
        Path(q["preservation"]["checkpoint"]).write_text("overwritten", encoding="utf-8")
        with self.assertRaisesRegex(g.GateError, "checkpoint changed"):
            g.commit(self.s, {"candidate": q["id"]})

    def test_candidate_source_is_bound_to_probe_evidence(self):
        self.exhausted()
        q = self.candidate()
        self.run_trial(q, self.obs(goal=True, cause=True))
        Path(q["candidate_files"][0]).write_text("unverified replacement", encoding="utf-8")
        with self.assertRaisesRegex(g.GateError, "evidence or checkpoint changed"):
            g.commit(self.s, {"candidate": q["id"]})

    def test_missing_candidate_source_cannot_produce_passed_probe(self):
        self.exhausted()
        q = self.candidate()
        q["candidate_files"] = [str(self.root / "never-created.py")]
        out = self.run_trial(q, self.obs(goal=True, cause=True))
        self.assertEqual(out["candidate_outcome"], "unknown")
        self.assertIsNone(out["prediction_matched"])

    def test_changing_premise_labels_cannot_reenter_departed_route(self):
        first = self.contract["route"]
        relabeled = dict(first, premises=[])
        names = [p["id"] for p in self.contract["premises"]]
        self.assertEqual(g.route(first, names), g.route(relabeled, names))

    def test_changed_acceptance_contract_is_rejected(self):
        self.s["contract"]["checks"][0]["value"] = False
        with self.assertRaisesRegex(g.GateError, "frozen contract"):
            g.begin(self.s, self.proposal(), self.root)

    def test_verified_progress_resets_stagnation_but_not_spending(self):
        self.contract["checks"].append({"id": "later", "signal": "later", "op": "eq", "value": True,
                                         "procedure": "run final integration"})
        self.contract["prior_evidence"] = [str(self.obs(later=False))]
        self.s = self.init()
        self.run_trial(self.proposal(), self.obs(goal=True, later=False))
        self.assertEqual(g.status(self.s)["no_progress"], 0)
        self.assertEqual(g.status(self.s)["work_trials"], 2)
        self.run_trial(self.proposal(), self.obs(goal=False, stable=True, later=True))
        self.assertEqual(g.status(self.s)["no_progress"], 1)
        self.assertNotIn("later", self.s["frontier"])

    def test_budget_exhaustion_alone_does_not_prove_route_failure(self):
        self.p["max_work_trials_per_route"] = 1
        self.s = self.init()
        with self.assertRaisesRegex(g.GateError, "route work budget"):
            g.begin(self.s, self.proposal(), self.root)
        self.assertFalse(g.status(self.s)["switch_evidence"])

    def test_old_diagnostics_cannot_justify_switch_after_further_repairs(self):
        self.p["review_after_no_progress"] = 4
        self.s = self.init()
        self.run_trial(self.proposal())
        self.run_trial(self.proposal("diagnose"))
        self.run_trial(self.proposal("diagnose"))
        self.run_trial(self.proposal())
        self.run_trial(self.proposal())
        self.assertEqual(g.status(self.s)["state"], "REVIEW")
        self.assertFalse(g.status(self.s)["switch_evidence"])

    def test_total_budget_counts_aborts_and_cannot_be_bypassed_by_new_id(self):
        self.p["max_trials_total"] = 2
        self.s = self.init()
        g.begin(self.s, self.proposal(), self.root, now=100)
        g.finish(self.s, abort_reason="interrupted", now=101)
        with self.assertRaisesRegex(g.GateError, "total trial budget"):
            g.begin(self.s, self.proposal("diagnose"), self.root)

    def test_departed_route_cannot_be_revisited_after_adjusting_switch_budget(self):
        self.p["max_switches"] = 2
        self.s = self.init()
        original = copy.deepcopy(self.s["route"])
        self.exhausted()
        q = self.candidate()
        self.run_trial(q, self.obs(goal=True, cause=True))
        g.commit(self.s, {"candidate": q["id"]})
        self.run_trial(self.proposal())
        self.run_trial(self.proposal())
        self.run_trial(self.proposal("diagnose"))
        self.run_trial(self.proposal("diagnose"))
        back = self.candidate()
        back["route"] = original
        with self.assertRaisesRegex(g.GateError, "already tried or departed"):
            g.begin(self.s, back, self.root)

    def test_complete_acceptance_stops_further_work(self):
        self.run_trial(self.proposal(), self.obs(goal=True))
        self.assertEqual(g.status(self.s)["state"], "COMPLETE")
        with self.assertRaisesRegex(g.GateError, "already pass"):
            g.begin(self.s, self.proposal(), self.root)

    def test_configuring_preserves_counts_and_needs_exact_authorization(self):
        revised = copy.deepcopy(self.p)
        revised["max_trials_total"] += 1
        with self.assertRaises(g.GateError):
            g.configure(self.s, revised, {})
        count = len(self.s["trials"])
        auth = {"target": g.digest(revised), "source": "user message", "quote": "Add one trial"}
        g.configure(self.s, revised, auth)
        self.assertEqual(len(self.s["trials"]), count)
        self.assertEqual(self.s["stats"]["work"], 1)

    def test_zero_switch_allocation_disables_new_routes(self):
        values = copy.deepcopy(self.p)
        values["max_switches"] = 0
        path = self.root / "zero-switch-policy.json"
        path.write_text(json.dumps(values), encoding="utf-8")
        self.p = g.policy(path)
        self.s = self.init()
        self.exhausted()
        with self.assertRaisesRegex(g.GateError, "switch allocation exhausted"):
            g.begin(self.s, self.candidate(), self.root)

    def test_cli_persists_reservation_and_resume_denies_second_begin(self):
        contract = self.root / "contract.json"
        contract.write_text(json.dumps(self.contract), encoding="utf-8")
        state = self.root / "state.json"
        proposal = self.root / "proposal.json"
        proposal.write_text(json.dumps(self.proposal()), encoding="utf-8")
        def cli(*args):
            p = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8")
            return p.returncode, json.loads(p.stdout)
        self.assertEqual(cli("init", "--state", str(state), "--input", str(contract))[0], 0)
        self.assertEqual(cli("begin", "--state", str(state), "--input", str(proposal))[1]["decision"], "ALLOW")
        self.assertEqual(cli("begin", "--state", str(state), "--input", str(proposal))[0], 2)
        self.assertEqual(cli("abort", "--state", str(state), "--reason", "test cancellation")[0], 0)
        self.assertEqual(cli("status", "--state", str(state))[1]["trials_used"], 2)

    def test_cli_unicode_paths_survive_ascii_pipe_encoding(self):
        env = dict(os.environ, PYTHONIOENCODING="ascii")
        missing = self.root / "不存在的状态.json"
        proc = subprocess.run([sys.executable, str(SCRIPT), "status", "--state", str(missing)],
                              capture_output=True, text=True, encoding="ascii", env=env)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("不存在的状态", json.loads(proc.stdout)["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
