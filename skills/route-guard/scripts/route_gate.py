"""Persistent pre-execution gate. Uses only the Python standard library."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

POLICY = Path(__file__).resolve().parents[1] / "policy.json"
FIELDS = {
    "review_after_no_progress", "max_work_trials_per_route",
    "max_diagnostic_trials_per_route", "min_falsified_diagnostics_for_switch",
    "min_refutation_methods", "max_transient_retries", "max_candidate_probes",
    "max_switches", "min_work_trials_before_reswitch", "max_trials_total",
    "max_trial_seconds", "autonomous_max_level",
}


class GateError(ValueError):
    pass


def require(test, message):
    if not test:
        raise GateError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_ref(path):
    path = Path(path).resolve()
    require(path.is_file(), f"Missing evidence file: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def intact(refs):
    return all(file_ref(r["path"])["sha256"] == r["sha256"] for r in refs)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def predicate(spec):
    require(isinstance(spec, dict) and text(spec.get("signal")), "Predicate needs signal")
    require(spec.get("op") in {"eq", "ne", "lt", "le", "gt", "ge"}, "Invalid predicate op")
    require("value" in spec and isinstance(spec["value"], (str, bool, int, float)),
            "Predicate needs scalar value")
    if isinstance(spec["value"], float):
        require(math.isfinite(spec["value"]), "Non-finite predicate value")


def compare(spec, signals):
    key = spec["signal"]
    if key not in signals:
        return None
    actual, expected, op = signals[key], spec["value"], spec["op"]
    if type(actual) is not type(expected):
        if not (type(actual) in (int, float) and type(expected) in (int, float)):
            return None
    if isinstance(actual, float) and not math.isfinite(actual):
        return None
    if op in {"lt", "le", "gt", "ge"} and (
        type(actual) not in (int, float) or type(expected) not in (int, float)
    ):
        return None
    return {"eq": lambda: actual == expected, "ne": lambda: actual != expected,
            "lt": lambda: actual < expected, "le": lambda: actual <= expected,
            "gt": lambda: actual > expected, "ge": lambda: actual >= expected}[op]()


def policy(path):
    data = read(path)
    require(set(data) == FIELDS, "Policy keys do not match supported parameters")
    zero_allowed = {"max_transient_retries", "max_candidate_probes", "max_switches",
                    "min_work_trials_before_reswitch", "autonomous_max_level"}
    require(all(type(v) is int and v >= (0 if k in zero_allowed else 1) for k, v in data.items()),
            "Invalid policy value: thresholds positive; disabling allocations may be zero")
    require(data["autonomous_max_level"] <= 3, "Autonomous level exceeds L3")
    require(data["min_falsified_diagnostics_for_switch"] <= data["max_diagnostic_trials_per_route"],
            "Falsification threshold exceeds diagnostic allocation")
    require(data["min_refutation_methods"] <= data["max_diagnostic_trials_per_route"],
            "Refutation threshold exceeds diagnostic allocation")
    return data


def route(data, premises):
    require(isinstance(data, dict) and set(data) == {"mechanism", "implementation", "premises"},
            "Route needs mechanism, implementation and premises; no cosmetic ID")
    require(text(data["mechanism"]) and text(data["implementation"]), "Empty route identity")
    require(isinstance(data["premises"], list) and set(data["premises"]) <= set(premises),
            "Unknown route premise")
    return digest({"mechanism": data["mechanism"].strip(),
                   "implementation": data["implementation"].strip().replace("\\", "/")})


def observation(path, context):
    data = read(path)
    require(data.get("context") == context, "Evidence context differs from frozen target context")
    require(isinstance(data.get("signals"), dict), "Evidence needs signals object")
    require(isinstance(data.get("sources"), list) and data["sources"], "Evidence needs raw source files")
    root = Path(path).resolve().parent
    refs = [file_ref(path)] + [file_ref(root / p) for p in data["sources"]]
    return {"signals": data["signals"], "refs": refs,
            "signal_hash": digest(data["signals"])}


def checks(state, signals):
    return {c["id"]: compare(c, signals) for c in state["contract"]["checks"]}


def new_stats():
    return {"work": 0, "stale": 0, "diagnostics": [], "used_diagnostics": [],
            "refutations": {}, "last_signals": {}}


def initialize(contract, params, contract_root):
    require(text(contract.get("goal")) and text(contract.get("context")), "Missing goal or target context")
    require(isinstance(contract.get("constraints"), list), "Missing explicit constraints list")
    require(type(contract.get("route_locked")) is bool, "route_locked must be explicit boolean")
    require(isinstance(contract.get("checks"), list) and contract["checks"], "No frozen acceptance checks")
    ids = []
    for c in contract["checks"]:
        predicate(c)
        require(text(c.get("id")) and text(c.get("procedure")), "Check needs ID and reproducible procedure")
        ids.append(c["id"])
    require(len(ids) == len(set(ids)), "Duplicate check IDs")
    premises = contract.get("premises", [])
    require(isinstance(premises, list), "Invalid premises")
    names = []
    for p in premises:
        predicate(p)
        predicate(p.get("control"))
        require(text(p.get("id")) and text(p.get("procedure")), "Premise needs ID and procedure")
        require(isinstance(p.get("methods"), dict) and p["methods"]
                and all(text(k) and text(v) for k, v in p["methods"].items()), "Premise needs method definitions")
        names.append(p["id"])
    require(len(names) == len(set(names)), "Duplicate premise IDs")
    current = contract["route"]
    key = route(current, names)
    if "retry_ready" in contract:
        predicate(contract["retry_ready"])
    require(isinstance(contract.get("prior_evidence"), list) and contract["prior_evidence"],
            "Import the initial failure and existing attempts; no blank history")
    state = {"version": 1, "contract": contract, "contract_hash": digest(contract),
             "policy": params, "route": current, "route_key": key, "stats": new_stats(),
             "frontier": [], "trials": [], "active": None, "switches": 0,
             "transient_retries": 0, "candidate_probes": 0, "visited": [key],
             "candidates": [], "events": []}
    imported_paths = set()
    for name in contract["prior_evidence"]:
        source = Path(contract_root) / name
        require(str(source.resolve()) not in imported_paths, "Import each execution artifact once")
        imported_paths.add(str(source.resolve()))
        obs = observation(source, contract["context"])
        values = checks(state, obs["signals"])
        if not state["trials"]:
            require(any(v is False for v in values.values()), "Initial evidence must contain a frozen failing check")
        passing = {k for k, v in values.items() if v is True}
        frontier = set(state["frontier"])
        progressed = bool(passing - frontier) and frontier <= passing and bool(state["trials"])
        if frontier <= passing:
            state["frontier"] = sorted(frontier | passing)
        state["stats"]["stale"] = 0 if progressed else state["stats"]["stale"] + 1
        state["stats"]["work"] += 1
        state["stats"]["last_signals"] = obs["signals"]
        state["trials"].append({"kind": "import", "evidence": obs, "progress": progressed})
    return state


def status(state):
    p, s = state["policy"], state["stats"]
    refuted = sorted(k for k, methods in s["refutations"].items()
                     if len(methods) >= p["min_refutation_methods"])
    review = bool(s["refutations"]) or s["stale"] >= p["review_after_no_progress"] or s["work"] >= p["max_work_trials_per_route"]
    values = checks(state, s["last_signals"])
    falsified = len({d["source_hash"] for d in s["diagnostics"]
                     if d["matched"] is False and not d.get("premise_id")
                     and d.get("source_hash") is not None
                     and d.get("work_revision") == s["work"]
                     and values.get(d.get("target_check")) is False})
    exhausted = (review and len(s["diagnostics"]) >= p["max_diagnostic_trials_per_route"]
                 and falsified >= p["min_falsified_diagnostics_for_switch"])
    complete = bool(values) and all(v is True for v in values.values())
    return {"state": "COMPLETE" if complete else "REVIEW" if review else "CONTINUE", "refuted_premises": refuted,
            "bounded_search_exhausted": exhausted, "switch_evidence": bool(refuted) or exhausted,
            "trials_used": len(state["trials"]), "work_trials": s["work"],
            "no_progress": s["stale"], "diagnostics_used": len(s["diagnostics"]),
            "switches_used": state["switches"], "active": state["active"] is not None}


def authority(auth, target):
    return (isinstance(auth, dict) and auth.get("target") == target
            and text(auth.get("source")) and text(auth.get("quote")))


def preservation(data):
    require(isinstance(data, dict) and text(data.get("recovery")), "Missing recovery procedure")
    require(isinstance(data.get("reuse"), list) and isinstance(data.get("abandon"), list),
            "List retained work and discarded work, including empty lists")
    return file_ref(data["checkpoint"])


def begin(state, proposal, root, now=None):
    """Reserve one experiment before any edit, instrumentation or execution."""
    require(state["active"] is None, "STOP: finish or abort the active trial first")
    require(digest(state["contract"]) == state["contract_hash"], "STOP: frozen contract was edited")
    p, s, st = state["policy"], state["stats"], status(state)
    require(st["state"] != "COMPLETE", "STOP: frozen acceptance checks already pass")
    for previous in state["trials"]:
        if previous.get("evidence"):
            require(intact(previous["evidence"]["refs"]), "STOP: previously recorded evidence changed")
    require(len(state["trials"]) < p["max_trials_total"], "STOP: total trial budget exhausted")
    q = copy.deepcopy(proposal)
    require(q.get("kind") in {"retry", "repair", "diagnose", "candidate"}, "Unknown trial kind")
    require(text(q.get("id")) and not any(t.get("id") == q["id"] for t in state["trials"]), "Trial ID missing or reused")
    for field in ("hypothesis", "variable", "operation", "scope"):
        require(text(q.get(field)), f"Missing {field}")
    predicate(q.get("prediction"))
    require(type(q.get("max_seconds")) is int and 0 < q["max_seconds"] <= p["max_trial_seconds"],
            "Trial exceeds time allocation")
    ready = [c for c in state["candidates"] if c["outcome"] == "passed" and not c.get("committed")]
    require(not ready, "STOP: commit the proven candidate or seek its decision; do not open another trial")
    kind = q["kind"]
    if kind in {"retry", "repair"}:
        require(not st["refuted_premises"], "STOP: current route requires a refuted premise")
        require(s["work"] < p["max_work_trials_per_route"], "STOP: route work budget exhausted")
        if kind == "retry":
            require(not st["state"] == "REVIEW", "REVIEW: no blind retry")
            require(state["transient_retries"] < p["max_transient_retries"], "STOP: retry allocation exhausted")
            spec = state["contract"].get("retry_ready")
            require(spec is not None and compare(spec, s["last_signals"]) is False,
                    "Retry requires a previously observed unavailable transient condition")
            obs = observation(Path(root) / q["restored_evidence"], state["contract"]["context"])
            require(compare(spec, obs["signals"]) is True, "Transient condition has no observed recovery")
            q["restored_observation"] = obs
            state["transient_retries"] += 1
        elif st["state"] == "REVIEW":
            eligible = [d for d in s["diagnostics"] if d["id"] == q.get("diagnostic_id")
                        and d["matched"] is True and d["id"] not in s["used_diagnostics"]]
            require(bool(eligible), "REVIEW: repair needs an unused confirmed diagnostic")
            s["used_diagnostics"].append(q["diagnostic_id"])
        s["work"] += 1
    elif kind == "diagnose":
        require(len(s["diagnostics"]) < p["max_diagnostic_trials_per_route"], "STOP: diagnostic allocation exhausted")
        require(not st["refuted_premises"], "STOP: use the refutation; no more diagnosis on this route")
        old = [d["hypothesis"] for d in s["diagnostics"]]
        require(q["hypothesis"] not in old, "STOP: diagnostic hypothesis already tested")
        current = checks(state, s["last_signals"])
        require(current.get(q.get("target_check")) is False, "Diagnostic needs a frozen failing target check")
        require(text(q.get("if_true_action")) and text(q.get("if_false_action")),
                "Register different next actions for both diagnostic outcomes")
        require(q["if_true_action"] != q["if_false_action"], "Diagnostic must distinguish next actions")
        if "premise_id" in q:
            defs = {v["id"]: v for v in state["contract"].get("premises", [])}
            require(q["premise_id"] in state["route"]["premises"], "Not a necessary premise of this route")
            require(q.get("method") in defs[q["premise_id"]]["methods"], "Unregistered refutation method")
    else:
        require(st["switch_evidence"], "REVIEW: no route refutation or exhausted falsification plan")
        require(state["switches"] < p["max_switches"], "STOP: switch allocation exhausted")
        require(not state["switches"] or s["work"] >= p["min_work_trials_before_reswitch"]
                or bool(st["refuted_premises"]), "STOP: committed route trial window not completed")
        require(state["candidate_probes"] < p["max_candidate_probes"], "STOP: candidate allocation exhausted")
        require(not any(c["outcome"] == "unknown" for c in state["candidates"]),
                "STOP: unknown candidate result is not a license to try another")
        defs = [x["id"] for x in state["contract"].get("premises", [])]
        key = route(q["route"], defs)
        require(key not in state["visited"], "STOP: route already tried or departed")
        require(not set(st["refuted_premises"]) & set(q["route"]["premises"]),
                "STOP: candidate retains a refuted prerequisite")
        require(q["route"]["mechanism"] != state["route"]["mechanism"]
                or q["route"]["implementation"] != state["route"]["implementation"],
                "STOP: changing prerequisite labels alone is not a new route")
        target = q.get("target_check")
        current = checks(state, s["last_signals"])
        require(target in current and current[target] is False, "Candidate must target a frozen failing check")
        q["checkpoint_ref"] = preservation(q.get("preservation"))
        require(text(q.get("isolation")), "Missing candidate isolation boundary")
        require(isinstance(q.get("candidate_files"), list) and q["candidate_files"]
                and all(text(v) for v in q["candidate_files"]), "Register candidate source/artifact paths")
        q["candidate_files"] = [str((Path(root) / v).resolve()) for v in q["candidate_files"]]
        q["route_key"] = key
        q["level"] = 2 if q["route"]["mechanism"] == state["route"]["mechanism"] else 3
        state["visited"].append(key)
        state["candidate_probes"] += 1
    q["started_at"] = time.time() if now is None else now
    q["policy_hash"] = digest(p)
    state["trials"].append(q)
    state["active"] = q["id"]
    return {"decision": "ALLOW", "trial": q["id"], "kind": kind, "limit_seconds": q["max_seconds"]}


def finish(state, result_path=None, now=None, abort_reason=None):
    require(state["active"] is not None, "No active trial")
    trial = next(t for t in state["trials"] if t.get("id") == state["active"])
    s = state["stats"]
    elapsed = (time.time() if now is None else now) - trial["started_at"]
    obs = observation(result_path, state["contract"]["context"]) if result_path else None
    valid = obs is not None and 0 <= elapsed <= trial["max_seconds"] and not abort_reason
    matched = compare(trial["prediction"], obs["signals"]) if valid else None
    trial.update({"elapsed_seconds": max(elapsed, 0), "evidence": obs, "matched": matched,
                  "expired": elapsed > trial["max_seconds"], "abort_reason": abort_reason})
    if trial["kind"] in {"repair", "retry"}:
        values = checks(state, obs["signals"]) if valid else {}
        passing = {k for k, v in values.items() if v is True}
        frontier = set(state["frontier"])
        complete = len(values) == len(state["contract"]["checks"]) and all(v is not None for v in values.values())
        progress = complete and frontier <= passing and bool(passing - frontier)
        if progress:
            state["frontier"] = sorted(frontier | passing)
        s["stale"] = 0 if progress else s["stale"] + 1
        if valid:
            s["last_signals"] = obs["signals"]
        trial["progress"] = progress
    elif trial["kind"] == "diagnose":
        source_hash = digest(sorted(r["sha256"] for r in obs["refs"][1:])) if valid else None
        s["diagnostics"].append({"id": trial["id"], "hypothesis": trial["hypothesis"],
                                 "matched": matched, "premise_id": trial.get("premise_id"),
                                 "source_hash": source_hash, "work_revision": s["work"],
                                 "target_check": trial["target_check"]})
        if valid and "premise_id" in trial:
            premise = next(v for v in state["contract"]["premises"] if v["id"] == trial["premise_id"])
            if compare(premise, obs["signals"]) is False and compare(premise["control"], obs["signals"]) is True:
                methods = s["refutations"].setdefault(premise["id"], {})
                sources = digest(sorted(r["sha256"] for r in obs["refs"][1:]))
                old_sources = {digest(sorted(r["sha256"] for r in v["refs"][1:])) for v in methods.values()}
                if trial["method"] not in methods and sources not in old_sources:
                    methods[trial["method"]] = obs
    else:
        artifact_refs = []
        for path in trial["candidate_files"]:
            if Path(path).is_file():
                artifact_refs.append(file_ref(path))
        if len(artifact_refs) != len(trial["candidate_files"]):
            valid, matched = False, None
        trial["matched"] = matched
        values = checks(state, obs["signals"]) if valid else {}
        relevant = [trial["target_check"], *state["frontier"]]
        verdicts = [matched, *(values.get(k) for k in relevant)]
        outcome = ("failed" if False in verdicts else "passed" if all(v is True for v in verdicts) else "unknown")
        state["candidates"].append({"trial_id": trial["id"], "route": trial["route"],
                                    "route_key": trial["route_key"], "level": trial["level"],
                                    "outcome": outcome, "refs": (obs["refs"] if obs else []) + artifact_refs,
                                    "checkpoint_ref": trial["checkpoint_ref"],
                                    "preservation": trial["preservation"], "committed": False})
        trial["candidate_outcome"] = outcome
    state["active"] = None
    return {"decision": "RECORDED", "trial": trial["id"], "prediction_matched": matched,
            "candidate_outcome": trial.get("candidate_outcome"), **status(state)}


def commit(state, proposal):
    require(state["active"] is None, "STOP: close active trial first")
    require(digest(state["contract"]) == state["contract_hash"], "STOP: frozen contract was edited")
    for previous in state["trials"]:
        if previous.get("evidence"):
            require(intact(previous["evidence"]["refs"]), "STOP: previously recorded evidence changed")
    require(status(state)["switch_evidence"], "STOP: switch evidence no longer holds")
    c = next((x for x in state["candidates"] if x["trial_id"] == proposal.get("candidate")), None)
    require(c is not None and c["outcome"] == "passed" and not c["committed"], "No uncommitted proven candidate")
    require(state["switches"] < state["policy"]["max_switches"], "STOP: switch allocation exhausted")
    require(intact(c["refs"] + [c["checkpoint_ref"]]), "STOP: candidate evidence or checkpoint changed")
    needs_user = (state["contract"]["route_locked"]
                  or c["level"] > state["policy"]["autonomous_max_level"])
    # Authorization must quote a real human message. Files cannot authenticate its origin.
    if needs_user and not authority(proposal.get("authorization"), c["route_key"]):
        return {"decision": "NEED_USER", "candidate": c["trial_id"], "route_key": c["route_key"],
                "level": c["level"], "preservation": c["preservation"]}
    state["events"].append({"event": "commit", "from": state["route_key"], "to": c["route_key"],
                             "authorization": proposal.get("authorization"), "at": time.time()})
    state["route"], state["route_key"] = c["route"], c["route_key"]
    state["switches"] += 1
    previous_signals = state["stats"]["last_signals"]
    state["stats"] = new_stats()
    state["stats"]["last_signals"] = previous_signals
    c["committed"] = True
    return {"decision": "COMMITTED", "level": c["level"], "next": "Integrate this candidate and run frozen checks"}


def configure(state, params, authorization):
    require(state["active"] is None, "Close trial before configuring")
    require(authority(authorization, digest(params)), "Parameter revision requires user quote and exact policy hash")
    state["events"].append({"event": "configure", "old": state["policy"], "new": params,
                             "authorization": authorization, "at": time.time()})
    state["policy"] = params
    return {"decision": "CONFIGURED", "history_preserved": True}


def write_state(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "status", "begin", "finish", "abort", "commit", "configure", "hash-policy"])
    parser.add_argument("--state")
    parser.add_argument("--input")
    parser.add_argument("--policy", default=str(POLICY))
    parser.add_argument("--authorization")
    parser.add_argument("--reason")
    args = parser.parse_args()
    try:
        if args.action == "hash-policy":
            print(json.dumps({"policy_hash": digest(policy(args.policy))}))
            return 0
        require(args.state is not None, "--state required")
        if args.action == "init":
            require(not Path(args.state).exists(), "State exists; resume it")
            require(args.input is not None, "--input contract required")
            state = initialize(read(args.input), policy(args.policy), Path(args.input).resolve().parent)
            output = {"decision": "INITIALIZED", **status(state)}
        else:
            state = read(args.state)
            if args.action == "status":
                print(json.dumps(status(state), ensure_ascii=True))
                return 0
            if args.action in {"begin", "commit", "finish"}:
                require(args.input is not None, "--input required")
            if args.action == "begin":
                output = begin(state, read(args.input), Path(args.input).resolve().parent)
            elif args.action == "finish":
                output = finish(state, args.input)
            elif args.action == "abort":
                require(text(args.reason), "--reason required")
                output = finish(state, abort_reason=args.reason)
            elif args.action == "commit":
                output = commit(state, read(args.input))
            else:
                require(args.authorization is not None, "--authorization required")
                output = configure(state, policy(args.policy), read(args.authorization))
        write_state(args.state, state)
        print(json.dumps(output, ensure_ascii=True))
        return 3 if output.get("decision") == "NEED_USER" else 0
    except (GateError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"decision": "DENY", "reason": str(exc)}, ensure_ascii=True))
        return 2


if __name__ == "__main__":
    sys.exit(main())
