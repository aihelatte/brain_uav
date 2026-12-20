from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from scripts.audit_result_archive import archive_path, audit, main


class HistoricalManifestTest(unittest.TestCase):
    def test_frozen_records(self):
        # SHA-256 of Git blobs from 2287443, excluding checkout line-ending conversion.
        expected = {
            "v2_formal_course_hard_ann_acc_source.json":
                "6bc2c2a6952d0fdfbdf2395e20e7b6cd06322ac78c1aca17a20e274c087a294a",
            "v2_formal_course_resume_source.json":
                "f2fc52fdf27d2b398764b7d720f374bfec00a9db19d443f0384ac9f00651363a",
            "v2_formal_course_snapshot_resume_source.json":
                "1c574b6925400bab9b6b00b4cc66bdf433989446347e3b26064374534d9f65c2",
            "v2_formal_course_source.json":
                "0065294ddba0e8593a025eaf6819fbf5e691f774e184529d560a8c597ffebce1",
            "v2_training_pipeline_source.json":
                "77a77b76f3241d340b21026d15fe731d3e09d3fb9863c6395862b029736b5b51",
        }
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        for name, checksum in expected.items():
            with self.subTest(name=name):
                data = (scripts / name).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(sha256(data).hexdigest(), checksum)


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "20261201_112409--实验结果--test"
        self.other = Path(tmp.name) / "companion"
        self.root.mkdir()
        self.other.mkdir()

    def put(self, name, data, *, other=False):
        path = (self.other if other else self.root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        return path

    def manifest(self, names, *, status="completed", copy=False):
        self.put("manifest.json", {
            "plan": {"format": "v2_training_pipeline", "export_winner_pt": copy},
            "status": status,
            "artifact_sha256": {name: sha256(b"data").hexdigest() for name in names}
        })

    def test_missing_companion_is_explicit(self):
        self.manifest(["runs/a.json", "runs/b.pt", "pools/c.json"])
        self.put("runs/a.json", b"data")
        out = audit(self.root)
        self.assertEqual(out["verified"], 1)
        self.assertEqual(out["companion_unchecked"], ["runs/b.pt", "pools/c.json"])
        self.assertTrue(out["ok"])
        self.assertFalse(out["all_listed_files_verified"])
        self.assertFalse(audit(self.root, layout="v2-run")["ok"])

    def test_nothing_verified_is_not_success(self):
        self.manifest(["runs/only.pt"])
        out = audit(self.root)
        self.assertEqual(out["verified"], 0)
        self.assertFalse(out["ok"])
        self.assertFalse(out["all_listed_files_verified"])

    def test_regular_manifest_required(self):
        (self.root / "manifest.json").mkdir()
        with self.assertRaisesRegex(ValueError, "regular"):
            audit(self.root)

    def test_duplicate_local_paths(self):
        self.manifest(["runs/A.json", "runs/a.json"])
        if Path("a") == Path("A"):
            with self.assertRaisesRegex(ValueError, "Duplicate artifact"):
                audit(self.root)
        else:
            self.assertEqual(len(audit(self.root)["issues"]), 2)

    def test_both_volumes_and_corruption(self):
        self.manifest(["pools.json", "runs/b.pt", "pools/c.json"])
        self.put("pools.json", b"data")
        self.put("runs/b.pt", b"data", other=True)
        self.put("pools/c.json", b"data", other=True)
        self.assertEqual(audit(self.root, self.other)["verified"], 3)
        self.assertTrue(audit(self.root, self.other)["all_listed_files_verified"])
        self.put("runs/b.pt", b"changed", other=True)
        out = audit(self.root, self.other)
        self.assertFalse(out["ok"])
        self.assertEqual(out["issues"], [["companion", "runs/b.pt", "hash_mismatch"]])

    def test_both_copies_checked(self):
        self.manifest(["winners/a.pt"], copy=True)
        self.put("winners/a.pt", b"data", other=True)
        self.assertFalse(audit(self.root, self.other)["ok"])
        self.put("winners/a.pt", b"data")
        self.assertEqual(audit(self.root, self.other)["verified"], 1)
        self.put("winners/a.pt", b"bad", other=True)
        self.assertFalse(audit(self.root, self.other)["ok"])

    def test_interrupted_manifest(self):
        self.manifest(["pools.json"], status="incomplete")
        self.put("pools.json", b"data")
        out = audit(self.root)
        self.assertFalse(out["ok"])
        self.assertEqual(out["verified"], 1)

    def test_missing_or_bad_checksums(self):
        for entries in ({}, {"runs/a": "xyz"}, {"invalid/a": "0" * 64}):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                self.put("manifest.json", {"plan": {"format": "v2_training_pipeline"},
                                           "artifact_sha256": entries})
                audit(self.root)

    def test_duplicate_json_keys_rejected(self):
        self.put("manifest.json", b'{"plan": {}, "plan": {}}')
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            audit(self.root)

    def test_path_boundaries(self):
        for path in ("../a", "runs/../../other", "runs/a:stream", "C:/a",
                     "runs//a", "runs/.. /a", "/absolute", r"runs\..\other", "runs/NUL"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                archive_path(self.root, path)

    def test_cannot_use_same_directory_twice(self):
        self.manifest(["runs/a.pt"])
        with self.assertRaises(ValueError):
            audit(self.root, self.root)

    def seed_files(self, model="ann", seed=7):
        key = f"{model}_seed{seed}"
        self.put(f"bc_{key}.log", b"log")
        self.put(f"td3_{key}.log", b"log")
        self.put(f"bc_{key}/metrics.json", {"model": f"v2_{model}", "seed": seed})
        self.put(f"td3_{key}/summary.json", {
            "model_type": model, "seed": seed, "stage_order": ["easy"],
            "stages": [{"stage": "easy"}]})
        prefix = "v2_snn_td3" if model == "snn" else "v2_td3"
        name = f"td3_{key}/{prefix}_easy_metrics"
        self.put(name + ".json", {"model_type": model, "seed_manifest": {"base_seed": seed},
                                  "result": {"stage": "easy"}})
        self.put(name + "_reports/stage_end.json", {"stage": "easy"})

    def test_unindexed_records_and_no_writes(self):
        self.seed_files()
        self.seed_files("snn", 11)

        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.read_bytes())
                    for p in self.root.rglob("*") if p.is_file()}

        before = snapshot()
        out = audit(self.root)
        self.assertEqual(before, snapshot())
        self.assertTrue(out["ok"])
        self.assertIsNone(out["planned"])
        self.assertIsNone(out["verified"])
        self.assertEqual(out["observed"], 2)

    def test_inconsistent_identities(self):
        self.seed_files()
        self.put("bc_ann_seed7/metrics.json", {"model": "v2_snn", "seed": 11})
        self.put("td3_ann_seed7/v2_td3_easy_metrics.json", {"model_type": "ann",
                 "seed_manifest": {"base_seed": 11}, "result": {"stage": "medium"}})
        out = audit(self.root)
        self.assertFalse(out["ok"])
        self.assertEqual(len(out["rows"][0]["issues"]), 3)

    def test_logs_only_and_truncated_record(self):
        self.put("td3_ann_seed7.log", b"log")
        self.put("td3_ann_seed7/summary.json", b"{")
        self.seed_files("snn", 7)
        out = audit(self.root)
        self.assertFalse(out["ok"])
        self.assertEqual(out["observed"], 2)
        self.assertTrue(out["rows"][0]["issues"])
        self.assertFalse(out["rows"][1]["issues"])

    def test_mixed_and_mislabeled_layouts(self):
        self.seed_files()
        with self.assertRaises(ValueError):
            audit(self.root, layout="v2-run")
        self.manifest(["runs/a.json"])
        with self.assertRaisesRegex(ValueError, "Mixed"):
            audit(self.root)

    def test_stage_order_and_duplicate(self):
        self.seed_files()
        self.put("td3_ann_seed7/summary.json", {"model_type": "ann", "seed": 7,
                 "stage_order": ["easy", "medium"], "stages": [{"stage": "easy"}] * 2})
        issues = audit(self.root)["rows"][0]["issues"]
        self.assertEqual(len(issues), 2)

    def test_stage_model_and_unlisted_metrics(self):
        self.seed_files()
        self.put("td3_ann_seed7/summary.json", {
            "model_type": "ann", "seed": 7, "stage_order": ["easy"],
            "stages": [{"stage": "easy", "model_type": "snn"}]})
        self.put("td3_ann_seed7/v2_td3_medium_metrics.json", {})
        out = audit(self.root)
        self.assertFalse(out["ok"])
        self.assertEqual([item[1] for item in out["rows"][0]["issues"]],
                         ["inconsistent_easy_model", "unlisted_stage_record"])

    def test_exit_codes(self):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main([str(self.root)]), 2)
            self.manifest(["runs/a.json"])
            self.assertEqual(main([str(self.root)]), 1)
            self.put("runs/a.json", b"data")
            self.assertEqual(main([str(self.root)]), 0)

    def course(self, stop=None, limit="hard", model="ann", seed=7, empty=False):
        self.seed_files(model, seed)
        td = f"td3_{model}_seed{seed}"
        order = ["easy", "medium", "hard"]
        order = order[:order.index(limit) + 1]
        stages = []
        for i, stage in enumerate(order):
            passed = stage != stop
            state = {"actor": sha256(f"{model}-{seed}-{stage}".encode()).hexdigest()}
            validations = [] if empty else [{"goal_count": 1}, {"goal_count": 2, "passed": passed}]
            result = dict(stage=stage, stage_steps=10, global_steps_start=i * 10,
                          global_steps_end=(i + 1) * 10, passed_validation=passed,
                          outcome_counts={"a": 3}, stop_reason="done", validation_records=validations)
            stages.append(dict(stage=stage, model_type=model, initial_state_sha256=state,
                               steps=10, global_steps_end=result["global_steps_end"], passed=passed,
                               outcome_counts=result["outcome_counts"], stop_reason="done",
                               validation_result=validations[-1] if validations else None))
            stem = "v2_td3" if model == "ann" else "v2_snn_td3"
            name = f"{td}/{stem}_{stage}_metrics"
            self.put(name + ".json", dict(model_type=model, initial_state_sha256=state,
                     formal_config=dict(stage=stage, seed=seed), seed_manifest=dict(base_seed=seed),
                     result=result))
            self.put(name + "_reports/stage_end.json", dict(result, initial_state_sha256=state))
            if not passed:
                break
        self.put(td + "/summary.json", dict(format_version=1, model_type=model, seed=seed,
                 max_stage=limit, stage_order=order, stages=stages, passed=stop is None,
                 failed_stage=stop, global_steps=len(stages) * 10))

    summary = "td3_ann_seed7/summary.json"
    metrics = "td3_ann_seed7/v2_td3_easy_metrics.json"
    end = "td3_ann_seed7/v2_td3_easy_metrics_reports/stage_end.json"

    def change(self, path, keys, value):
        data = json.loads((self.root / path).read_bytes())
        current = data
        for key in keys[:-1]:
            current = current[key]
        current[keys[-1]] = value
        self.put(path, data)

    def damaged(self, field):
        report = audit(self.root)
        self.assertFalse(report["ok"])
        row = report["rows"][0]
        self.assertIn(field, str(row["issues"]))
        self.assertEqual(row["archive_status"], "damaged")

    def test_swapped_models(self):
        self.course()
        self.course(model="snn")
        other = self.end.replace("ann", "snn").replace("v2_td3", "v2_snn_td3")
        self.put(self.end, (self.root / other).read_bytes())
        self.damaged("initial_state_sha256")

    def test_swapped_seeds(self):
        self.course()
        self.course(seed=41)
        self.put(self.end, (self.root / self.end.replace("seed7", "seed41")).read_bytes())
        self.damaged("initial_state_sha256")

    def test_formal_seed(self):
        self.course()
        self.change(self.metrics, ["formal_config", "seed"], 41)
        self.damaged("formal_config.seed")

    def test_initial_hash(self):
        self.course()
        self.change(self.summary, ["stages", 0, "initial_state_sha256", "actor"], "a" * 64)
        self.damaged("initial_state_sha256.actor")

    def test_stage_steps(self):
        self.course()
        self.change(self.end, ["stage_steps"], 1)
        self.damaged("stage_steps")

    def test_global_steps(self):
        self.course()
        self.change(self.metrics, ["result", "global_steps_end"], 42)
        self.damaged("global_steps_end")

    def test_last_validation_count(self):
        self.course()
        self.change(self.summary, ["stages", 0, "validation_result", "goal_count"], 0)
        self.damaged("validation_result.goal_count")

    def test_outcome_and_stop_reason(self):
        self.course()
        self.change(self.end, ["outcome_counts", "a"], 0)
        self.change(self.summary, ["stages", 0, "stop_reason"], "other")
        self.damaged("outcome_counts.a")
        self.damaged("stop_reason")

    def test_passed_conflict(self):
        self.course()
        self.change(self.end, ["passed_validation"], False)
        self.damaged("passed_validation")

    def test_empty_validation(self):
        self.course(stop="easy", empty=True)
        self.assertTrue(audit(self.root)["ok"])
        self.change(self.summary, ["stages", 0, "validation_result"], {})
        self.damaged("validation_result")

    def test_reverse_both_lists(self):
        self.course()
        data = json.loads((self.root / self.summary).read_bytes())
        for key in ("stage_order", "stages"):
            data[key].reverse()
        self.put(self.summary, data)
        self.damaged("stage_order")

    def check_stop(self, stage):
        self.course(stop=stage)
        report = audit(self.root)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["rows"][0]["experiment_status"], "not_passed")
        self.assertEqual(report["rows"][0]["archive_status"], "consistent")

    def test_easy_stop(self):
        self.check_stop("easy")

    def test_medium_stop(self):
        self.check_stop("medium")

    def test_hard_stop(self):
        self.check_stop("hard")

    def test_short_courses(self):
        for limit in ("easy", "medium"):
            self.course(limit=limit)
            self.assertTrue(audit(self.root)["ok"])

    def test_gap(self):
        self.course()
        data = json.loads((self.root / self.summary).read_bytes())
        data["stages"].pop(1)
        self.put(self.summary, data)
        self.damaged("consecutive prefix")

    def test_conflicting_failure(self):
        self.course(stop="medium")
        self.change(self.summary, ["failed_stage"], "hard")
        self.damaged("failed_stage")

    def test_false_completion(self):
        self.course(stop="easy")
        self.change(self.summary, ["passed"], True)
        self.damaged("missing planned stages")

    def interrupted(self, **fields):
        self.put("manifest.json", dict(plan={"format": "v2_training_pipeline"},
                 status="incomplete", error="RuntimeError: interrupted", **fields))

    def test_interrupted_without_hashes(self):
        self.interrupted(batches={})
        out = audit(self.root)
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "RuntimeError: interrupted")
        self.assertIsNone(out["verified"])
        self.assertFalse(out["all_listed_files_verified"])
        with redirect_stdout(StringIO()):
            self.assertEqual(main([str(self.root)]), 3)

    def test_completed_without_hashes(self):
        self.put("manifest.json", {"plan": {"format": "v2_training_pipeline"}, "status": "completed"})
        with self.assertRaises(ValueError):
            audit(self.root)
        with redirect_stderr(StringIO()):
            self.assertEqual(main([str(self.root)]), 1)

    def test_partial_batch_inventory(self):
        batches = {"easy-ann": {"status": "promoted"}}
        self.interrupted(batches=batches)
        path = "runs/easy-ann/seed7/worker_summary.json"
        self.put(path, {"execution_completed": True})
        out = audit(self.root)
        self.assertEqual(out["batches"], batches)
        self.assertEqual(out["visible_records"], [path])
        self.put(path, b"{")
        with redirect_stdout(StringIO()):
            self.assertEqual(main([str(self.root)]), 1)

    def test_course_read_only(self):
        self.course()

        def snapshot():
            return {p: (p.stat().st_mtime_ns, p.read_bytes())
                    for p in self.root.rglob("*") if p.is_file()}
        before = snapshot()
        self.assertTrue(audit(self.root)["ok"])
        self.assertEqual(before, snapshot())

    def test_empty_validation_cannot_pass(self):
        self.course(limit="easy", empty=True)
        self.damaged("requires validation")

    def test_matching_but_failed_validation(self):
        self.course(limit="easy")
        self.change(self.metrics, ["result", "validation_records", -1, "passed"], False)
        self.change(self.end, ["validation_records", -1, "passed"], False)
        self.change(self.summary, ["stages", 0, "validation_result", "passed"], False)
        self.damaged("validation_records[-1].passed")

    def test_unknown_schema(self):
        self.course()
        self.change(self.summary, ["format_version"], 999)
        self.damaged("format_version")

    def test_interrupted_with_checksums_and_evidence(self):
        batches = {"easy-ann": {"status": "promoted"}}
        self.interrupted(batches=batches, artifact_sha256={"pools.json": sha256(b"{}").hexdigest()})
        self.put("pools.json", b"{}")
        out = audit(self.root)
        self.assertEqual(out["archive_status"], "interrupted")
        self.assertEqual(out["verified"], 1)
        self.assertEqual(out["batches"], batches)
        self.assertIn("pools.json", out["visible_records"])
        self.assertEqual(out["error"], "RuntimeError: interrupted")

    def test_bad_root_documents(self):
        for data in (b"[]", b"{", b"\xff"):
            self.put("manifest.json", data)
            with redirect_stderr(StringIO()):
                self.assertEqual(main([str(self.root)]), 1)

    def test_seed_manifest_field_location(self):
        self.course()
        self.change(self.metrics, ["seed_manifest", "base_seed"], 41)
        self.damaged("seed_manifest.base_seed")

    selection = "winners/medium-ann.selection.json"

    def batch_archive(self, data=b'{"x": 1}\n', *, full=False):
        batch = dict(status="promoted", selection="/remote/ignore.json",
                     selection_sha256=sha256(data).hexdigest())
        extra = {}
        if full:
            self.put("pools.json", b"{}")
            extra["artifact_sha256"] = {"pools.json": sha256(b"{}").hexdigest()}
        self.interrupted(batches={"medium-ann": batch}, **extra)

    def assert_code(self, code):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main([str(self.root)]), code)
        return audit(self.root)

    def test_batch_digest_raw_bytes(self):
        self.batch_archive()
        self.put(self.selection, b'{"x": 1}\n')
        out = self.assert_code(3)
        self.assertEqual(out["batch_selections"]["medium-ann"], "verified")
        self.assertIsNone(out["verified"])
        self.assertIsNone(out["listed"])
        self.assertFalse(out["all_listed_files_verified"])

    def test_missing_selection_ignores_external_reference(self):
        self.batch_archive()
        external = self.put("outside.json", b'{"x": 1}\n', other=True)
        self.change("manifest.json", ["batches", "medium-ann", "selection"], str(external))
        self.assertIn("missing", str(self.assert_code(1)["issues"]))

    def test_selection_replacement(self):
        self.batch_archive()
        self.put(self.selection, b"{}")
        self.assertIn("hash_mismatch", str(self.assert_code(1)["issues"]))

    def test_invalid_selection_digest(self):
        self.batch_archive()
        for value in (None, True, "z" * 64, "abc"):
            with self.subTest(value=value):
                self.change("manifest.json", ["batches", "medium-ann", "selection_sha256"], value)
                self.assertIn("selection_sha256", str(self.assert_code(1)["issues"]))

    def test_selection_invalid_json_matching_digest(self):
        self.batch_archive(b"{")
        self.put(self.selection, b"{")
        self.assertIn(self.selection, str(self.assert_code(1)["issues"]))

    def test_parallel_digest_scopes(self):
        self.batch_archive(full=True)
        self.put(self.selection, b'{"x": 1}\n')
        out = self.assert_code(3)
        self.assertEqual((out["listed"], out["verified"]), (1, 1))
        self.put(self.selection, b"{}")
        self.assertEqual(self.assert_code(1)["verified"], 1)

    def test_blocked_and_legacy_batch(self):
        self.interrupted(batches={"hard-ann": {"status": "blocked_by_no_formal_pass"},
                                  "medium-ann": {"status": "promoted"}})
        self.assertEqual(self.assert_code(3)["batch_selections"],
                         {"hard-ann": "not_applicable", "medium-ann": "unchecked"})

    def test_invalid_batch_path(self):
        self.interrupted(batches={"../medium-ann": {"selection_sha256": "a" * 64}})
        self.assertIn("invalid batch", str(self.assert_code(1)["issues"]))

    def test_bc_formats(self):
        for model, fmt in (("ann", "v2_bc_training_metrics"), ("snn", "v2_snn_bc_training_metrics")):
            self.course(model=model)
            path = f"bc_{model}_seed7/metrics.json"
            self.change(path, ["format"], fmt)
            self.change(path, ["format_version"], 1)
        self.assert_code(0)
        for model, swapped in (("ann", "v2_snn_bc_training_metrics"), ("snn", "v2_bc_training_metrics")):
            self.change(f"bc_{model}_seed7/metrics.json", ["format"], swapped)
        for row in self.assert_code(1)["rows"]:
            self.assertIn("format:", str(row["issues"]))

    def test_bc_strict_version(self):
        self.course()
        for version in (999, True, "1", 1.0):
            with self.subTest(version=version):
                self.change("bc_ann_seed7/metrics.json", ["format_version"], version)
                self.damaged("format_version")

    def test_legacy_optional_evidence(self):
        self.seed_files()
        limits = str(self.assert_code(0)["rows"][0]["unchecked"])
        for key in ("bc_ann_seed7/metrics.json: format_version", "validation_pool.stage_seed",
                    "report_directory"):
            self.assertIn(key, limits)

    def reference_files(self, stop=None):
        self.course(stop=stop, limit="hard" if stop else "easy")
        pool = dict(master_seed=8, stage_seed=9, scenario_count=3, content_digest="a" * 64)
        self.change(self.summary, ["validation_seed"], 8)
        self.change(self.summary, ["validation_pools"], {"easy": pool})
        self.change(self.metrics, ["validation_pool"], dict(pool, curriculum_level="easy"))
        self.change(self.summary, ["stages", 0, "metrics"], "/server/" + self.metrics)
        report = self.end.rsplit("/", 1)[0]
        self.change(self.summary, ["stages", 0, "report_directory"], "/old/" + report)
        self.change(self.metrics, ["report_directory"], "D:\\new\\" + report.replace("/", "\\"))

    def test_pool_conflicts(self):
        for key, value in (("content_digest", "b" * 64), ("master_seed", 7), ("stage_seed", 4),
                           ("scenario_count", 4), ("curriculum_level", "hard"),
                           ("stage_seed", True), ("scenario_count", 0), ("content_digest", "bad")):
            with self.subTest(field=key, value=value):
                self.reference_files()
                self.change(self.metrics, ["validation_pool", key], value)
                self.damaged(key)

    def test_summary_pool_conflicts(self):
        self.reference_files()
        self.change(self.summary, ["validation_pools", "easy", "stage_seed"], 17)
        self.damaged("validation_pools.easy.stage_seed")
        self.change(self.summary, ["validation_seed"], 99)
        self.damaged("validation_seed")

    def test_reference_conflicts(self):
        for key, other in (("metrics", self.metrics.replace("ann", "snn")),
                           ("metrics", self.metrics.replace("seed7", "seed41")),
                           ("report_directory", self.end.rsplit("/", 1)[0].replace("easy", "hard"))):
            with self.subTest(path=other):
                self.reference_files()
                self.change(self.summary, ["stages", 0, key], "/old/" + other)
                self.damaged("stages[0]." + key)
        self.reference_files()
        self.change(self.metrics, ["report_directory"], self.end.rsplit("/", 1)[0].replace("seed7", "seed41"))
        self.damaged("report_directory")

    def test_migrated_paths_and_early_stop(self):
        for stop in (None, "easy"):
            with self.subTest(stop=stop):
                self.reference_files(stop)
                row = self.assert_code(0)["rows"][0]
                self.assertEqual(row["recorded_stages"], ["easy"])
                self.assertFalse(any("validation" in s or "report_directory" in s for s in row["unchecked"]))
