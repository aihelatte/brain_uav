"""Read-only inventory of archived files. No training imports or pickle loading."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
import stat
import sys


def archive_path(root, name):
    """Reject traversal, Windows drive/stream paths and linked directories."""
    parts = name.split("/")
    if any(part in ("", ".", "..") or part.endswith((" ", "."))
           or ":" in part or "\\" in part or "\0" in part
           or PureWindowsPath(part).is_reserved() for part in parts):
        raise ValueError(f"Unsafe path: {name!r}")
    path = root
    for part in parts:
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Linked path: {name!r}")
    return path


def unique_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ArchiveError(f"Duplicate key: {key!r}")
        obj[key] = value
    return obj


def read_object(path):
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ArchiveError(f"Expected object in {path.name}")
    return data


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


STAGES = ["easy", "medium", "hard"]


class ArchiveError(ValueError):
    """A recognizable archive with invalid contents."""


def selection_checks(root, batches, issues):
    """Use only local, validated names. Batch evidence is separate from artifact totals."""
    checks = {}
    for batch, item in batches.items():
        field = f"batches.{batch}.selection_sha256"
        if not re.fullmatch(r"(easy|medium|hard)-(ann|snn)", batch) or not isinstance(item, dict):
            issues.append(["manifest.json", field, "invalid batch"])
            continue
        if "selection_sha256" not in item:
            checks[batch] = ("not_applicable" if item.get("status") == "blocked_by_no_formal_pass"
                             and not item.get("selection") else "unchecked")
            continue
        digest = item["selection_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
            issues.append(["manifest.json", field, "invalid SHA-256"])
            checks[batch] = "invalid"
            continue
        name = f"winners/{batch}.selection.json"
        try:
            path = archive_path(root, name)
            if not path.is_file():
                raise ValueError("missing")
            if file_hash(path) != digest.lower():
                raise ValueError("hash_mismatch")
            checks[batch] = "verified"
        except (OSError, ValueError) as exc:
            issues.append([name, field, str(exc)])
            checks[batch] = "failed"
    return checks


def interrupted_inventory(root, manifest):
    """List local metadata only. Never follow paths recorded by another host."""
    batches = manifest.get("batches", {})
    error = manifest.get("error")
    if (not isinstance(batches, dict) or not all(isinstance(v, dict) for v in batches.values())
            or (error is None and "artifact_sha256" not in manifest)
            or (error is not None and (not isinstance(error, str) or not error.strip()))):
        raise ArchiveError("manifest.json: incomplete requires error and valid batches")
    issues, visible = [], []

    def visit(name, depth):
        try:
            path = archive_path(root, name)
            if path.is_dir():
                if depth:
                    for child in sorted(path.iterdir()):
                        visit(f"{name}/{child.name}", depth - 1)
            elif path.is_file() and name.endswith(".json"):
                visible.append(name)
                read_object(path)
        except (OSError, ValueError) as exc:
            issues.append([name, str(exc)])

    for name, depth in (("runs", 3), ("winners", 1), ("pools.json", 0)):
        visit(name, depth)
    return dict(error=error, batches=batches, visible_records=visible, issues=issues)


def difference(left, right, key=""):
    """First differing JSON field, including bool vs integer differences."""
    if type(left) is not type(right):
        return key
    if isinstance(left, dict):
        for field in sorted(left.keys() | right.keys()):
            child = f"{key}.{field}"
            if field not in left or field not in right:
                return child
            mismatch = difference(left[field], right[field], child)
            if mismatch is not None:
                return mismatch
    elif isinstance(left, list):
        if len(left) != len(right):
            return key + ".length"
        for i, (a, b) in enumerate(zip(left, right)):
            mismatch = difference(a, b, f"{key}[{i}]")
            if mismatch is not None:
                return mismatch
    elif left != right:
        return key
    return None


def check_course(td, summary, records, model, seed, issues):
    source = f"{td}/summary.json"
    order = summary.get("stage_order")
    stages = [entry["stage"] for entry, *_ in records]
    if not isinstance(order, list) or not order or order != STAGES[:len(order)]:
        issues.append([source, "stage_order: invalid course prefix"])
        order = []
    elif stages != order[:len(stages)]:
        issues.append([source, "stages: not a consecutive prefix of stage_order"])

    # Only accept a narrow, explicitly limited, unversioned inventory.
    if (set(summary) <= {"model_type", "seed", "stage_order", "stages"}
            and all(set(entry) <= {"stage", "model_type"}
                    and set(metrics) <= {"model_type", "seed_manifest", "result"}
                    and isinstance(metrics.get("result"), dict)
                    and set(metrics["result"]) == {"stage"}
                    and set(end) <= {"stage"} for entry, _, metrics, end in records)):
        if stages != order:
            issues.append([source, "stages: incomplete without failure evidence"])
        return "unknown", [], ["course outcome and cross-file evidence unavailable"]

    def expect(path, key, obj, field, expected, origin):
        if field not in obj:
            issues.append([path, f"{key}: missing"])
            return
        diff = difference(obj[field], expected)
        if diff is not None:
            issues.append([path, f"{key}{diff}: differs from {origin}"])

    def version(path, obj, suffix):
        if "format_version" in obj:
            expect(path, "format_version", obj, "format_version", 1, "supported schema")
        if "format" in obj:
            expect(path, "format", obj, "format", f"v2_formal_{model}_td3_{suffix}", td)

    version(source, summary, "curriculum_summary")
    if order:
        expect(source, "max_stage", summary, "max_stage", order[-1], "stage_order")
    passed = summary.get("passed")
    if type(passed) is not bool:
        issues.append([source, "passed: expected boolean"])
    if passed is True and stages != order:
        issues.append([source, "passed: missing planned stages"])
    failed = stages[-1] if passed is False and stages else None
    expect(source, "failed_stage", summary, "failed_stage", failed, "last stage and passed")
    total = 0
    counts = []
    for index, (entry, name, metrics, end) in enumerate(records):
        stage = entry["stage"]
        prefix = f"stages[{index}]."
        mp, ep = name + ".json", name + "_reports/stage_end.json"
        version(mp, metrics, "metrics")
        formal = metrics.get("formal_config")
        formal = formal if isinstance(formal, dict) else {}
        expect(mp, "formal_config.seed", formal, "seed", seed, td)
        expect(mp, "formal_config.stage", formal, "stage", stage, source)
        expect(source, prefix + "model_type", entry, "model_type", model, td)
        for path, obj in ((ep, end), (mp, metrics)):
            for field, value in (("seed", seed), ("model_type", model)):
                if field in obj:
                    expect(path, field, obj, field, value, td)
        if "seed" in entry:
            expect(source, prefix + "seed", entry, "seed", seed, td)
        result = metrics.get("result")
        if not isinstance(result, dict):
            issues.append([mp, "result: missing or invalid"])
            continue
        hashes = metrics.get("initial_state_sha256")
        if not isinstance(hashes, dict) or not hashes or not all(
                isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()):
            issues.append([mp, "initial_state_sha256: expected nonempty SHA-256 map"])
        for path, obj in ((source, entry), (ep, end)):
            expect(path, (prefix if path == source else "") + "initial_state_sha256",
                   obj, "initial_state_sha256", hashes, mp)
        for field, kind in (("stage_steps", int), ("global_steps_end", int),
                            ("global_steps_start", int), ("passed_validation", bool),
                            ("outcome_counts", dict), ("stop_reason", str),
                            ("validation_records", list)):
            value = result.get(field)
            if type(value) is not kind or (kind is int and value < 0):
                issues.append([mp, f"result.{field}: missing or invalid"])
            expect(ep, field, end, field, value, mp + ".result")
        expect(mp, "result.global_steps_start", result, "global_steps_start", total, "previous stage")
        if type(result.get("stage_steps")) is int:
            total += result["stage_steps"]
        expect(mp, "result.global_steps_end", result, "global_steps_end", total, "cumulative steps")
        expect(mp, "result.passed_validation", result, "passed_validation",
               stage != failed, source + " course outcome")
        for path, obj, key in ((mp, result, "result.status"), (ep, end, "status")):
            if "status" in obj:
                expect(path, key, obj, "status", "failed" if stage == failed else "passed",
                       source + " course outcome")
        outcomes = result.get("outcome_counts")
        if isinstance(outcomes, dict) and any(type(n) is not int or n < 0 for n in outcomes.values()):
            issues.append([mp, "result.outcome_counts: expected nonnegative integers"])
        for key, field in (("steps", "stage_steps"), ("passed", "passed_validation"),
                           ("global_steps_end", "global_steps_end"), ("outcome_counts", "outcome_counts"),
                           ("stop_reason", "stop_reason")):
            expect(source, prefix + key, entry, key, result.get(field), mp + ".result." + field)
        validations = result.get("validation_records")
        if not isinstance(validations, list) or not all(isinstance(v, dict) for v in validations):
            issues.append([mp, "result.validation_records: expected list of objects"])
            continue
        last = validations[-1] if validations else None
        if last is None and result.get("passed_validation") is True:
            issues.append([mp, "result.validation_records: passed stage requires validation"])
        if last is not None:
            expect(mp, "result.validation_records[-1].passed", last, "passed",
                   result.get("passed_validation"), "result.passed_validation")
        if last is not None and (type(last.get("goal_count")) is not int or last["goal_count"] < 0):
            issues.append([mp, "result.validation_records[-1].goal_count: missing or invalid"])
        expect(source, prefix + "validation_result", entry, "validation_result", last,
               mp + ".result.validation_records (last or null)")
        counts.append(last.get("goal_count") if last else None)
    expect(source, "global_steps", summary, "global_steps", total, "cumulative steps")
    return ("passed" if passed else "not_passed"), counts, []


def audit_manifest(root, companion, split):
    manifest = read_object(archive_path(root, "manifest.json"))
    plan = manifest.get("plan")
    if not isinstance(plan, dict) or plan.get("format") != "v2_training_pipeline":
        raise ValueError("Unrecognized archive manifest")
    status = manifest.get("status")
    layout = "v2-results" if split else "v2-run"
    info = interrupted_inventory(root, manifest) if status == "incomplete" else {}
    batches = manifest.get("batches", {})
    if not isinstance(batches, dict):
        raise ArchiveError("manifest.json: invalid batches")
    info["batch_selections"] = selection_checks(root, batches, info.setdefault("issues", []))
    if status == "incomplete" and "artifact_sha256" not in manifest:
        return dict(layout=layout, recorded_status=status, scope="metadata_only",
                    verified=None, listed=None, all_listed_files_verified=False,
                    archive_status="damaged" if info["issues"] else "interrupted",
                    ok=False, **info)
    entries = manifest.get("artifact_sha256")
    if not isinstance(entries, dict) or not entries:
        raise ArchiveError("No original artifact checksums available")
    issues, deferred = info.pop("issues", []), []
    if status not in ("completed", "incomplete"):
        issues.append(["archive", "manifest.json", "invalid status"])
    verified = 0
    seen_paths = set()
    for name, expected in entries.items():
        relative = Path(name)
        if relative in seen_paths:
            raise ArchiveError(f"Duplicate artifact path: {name!r}")
        seen_paths.add(relative)
        if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
            raise ArchiveError(f"Invalid SHA-256 for {name!r}")
        first = name.split("/")[0]
        if first not in ("runs", "winners", "pools", "independent") and name not in (
                "pools.json", "independent.csv"):
            raise ArchiveError(f"Unexpected artifact path: {name!r}")
        other = split and (first == "pools" or
                           (first in ("runs", "winners") and name.endswith(".pt")))
        optional_copy = other and first == "winners"
        required_copy = optional_copy and plan.get("export_winner_pt") is True
        try:
            local = archive_path(root, name)
            if other and companion is None:
                deferred.append(name)
            paths = []
            if not other or required_copy or (optional_copy and local.exists()):
                paths.append(("results", local))
            if other and companion is not None:
                paths.append(("companion", archive_path(companion, name)))
            problems = len(issues)
            for volume, path in paths:
                if not path.is_file():
                    issues.append([volume, name, "missing"])
                elif file_hash(path) != expected:
                    issues.append([volume, name, "hash_mismatch"])
            if paths and problems == len(issues):
                verified += 1
        except (OSError, ValueError) as exc:
            issues.append(["archive", name, str(exc)])
    if not verified and not issues:
        issues.append(["archive", "manifest.json", "no_files_verified"])
    return dict(layout=layout, recorded_status=status, **info,
                archive_status=("damaged" if issues else "interrupted" if status == "incomplete"
                                else "partial" if deferred else "checked"),
                listed=len(entries), verified=verified, issues=issues,
                companion_unchecked=deferred,
                all_listed_files_verified=verified == len(entries) and not deferred,
                scope="manifest_entries_only", ok=not issues and status == "completed")


FOLDER = re.compile(r"(bc|td3)_(ann|snn)_seed([1-9][0-9]*)(?:\.log)?")


def check_references(source, summary, records, issues, unchecked):
    """Compare only executed stages. Treat serialized paths strictly as text."""
    pools = summary.get("validation_pools", {})
    if not isinstance(pools, dict):
        issues.append([source, "validation_pools: expected object"])
        pools = {}
    master = summary.get("validation_seed")
    if "validation_seed" not in summary:
        unchecked.append(f"{source}: validation_seed")
    elif type(master) is not int or master < 0:
        issues.append([source, "validation_seed: expected nonnegative integer"])
    for index, (entry, name, metrics, _) in enumerate(records):
        stage = entry["stage"]
        mp = name + ".json"
        prefix = f"validation_pools.{stage}"
        values = {}
        for path, key, pool in ((source, prefix, pools.get(stage, {})),
                                (mp, "validation_pool", metrics.get("validation_pool", {}))):
            if not isinstance(pool, dict):
                issues.append([path, f"{key}: expected object"])
                continue
            if "curriculum_level" in pool:
                if pool["curriculum_level"] != stage:
                    issues.append([path, f"{key}.curriculum_level: expected {stage}"])
            elif path == mp:
                unchecked.append(f"{path}: {key}.curriculum_level")
            for field in ("master_seed", "stage_seed", "scenario_count", "content_digest"):
                label = f"{key}.{field}"
                if field not in pool:
                    unchecked.append(f"{path}: {label}")
                    continue
                value = pool[field]
                if field == "content_digest":
                    if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
                        issues.append([path, f"{label}: invalid SHA-256"])
                        continue
                    value = value.lower()
                elif type(value) is not int or value < (1 if field == "scenario_count" else 0):
                    issues.append([path, f"{label}: invalid integer or range"])
                    continue
                if field == "master_seed" and "validation_seed" in summary and value != master:
                    issues.append([path, f"{label}: differs from {source} validation_seed"])
                if field in values and value != values[field]:
                    issues.append([path, f"{label}: differs from {source} {prefix}.{field}"])
                values[field] = value

        for path, obj, field, expected in (
                (source, entry, "metrics", mp),
                (source, entry, "report_directory", name + "_reports"),
                (mp, metrics, "report_directory", name + "_reports")):
            key = f"stages[{index}].{field}" if path == source else field
            value = obj.get(field)
            if field not in obj or (field == "report_directory" and value is None):
                unchecked.append(f"{path}: {key}")
                continue
            parts = value.replace("\\", "/").rstrip("/").split("/") if isinstance(value, str) else []
            if not parts or parts[-1] != expected.split("/")[-1]:
                issues.append([path, f"{key}: expected {expected}"])
            elif len(parts) == 1:
                unchecked.append(f"{path}: {key} seed directory")
            elif parts[-2:] != expected.split("/"):
                issues.append([path, f"{key}: expected {expected}"])


def audit_folders(root, names):
    """Cross-check metadata without inferring byte integrity or planned seed counts."""
    rows = []
    for model, seed in sorted({(m[2], int(m[3])) for m in names}):
        issues = []

        def record(name, fields=None):
            try:
                path = archive_path(root, name)
                if not path.is_file() or not path.stat().st_size:
                    issues.append([name, "missing_or_empty"])
                    return {}
                if fields is None:
                    return {}
                data = read_object(path)
                for key, expected in fields.items():
                    value = data.get(key)
                    if type(value) is not type(expected) or value != expected:
                        issues.append([name, f"inconsistent_{key}"])
                return data
            except (OSError, ValueError) as exc:
                issues.append([name, str(exc)])
                return {}

        suffix = f"{model}_seed{seed}"
        bc, td = f"bc_{suffix}", f"td3_{suffix}"
        record(bc + ".log")
        record(td + ".log")
        bc_path = f"{bc}/metrics.json"
        bc_data = record(bc_path, {"model": f"v2_{model}", "seed": seed})
        optional = []
        bc_format = "v2_bc_training_metrics" if model == "ann" else "v2_snn_bc_training_metrics"
        for field, expected in (("format", bc_format), ("format_version", 1)):
            if field not in bc_data:
                optional.append(f"{bc_path}: {field}")
            elif type(bc_data[field]) is not type(expected) or bc_data[field] != expected:
                issues.append([bc_path, f"{field}: expected {expected!r}, got {bc_data[field]!r}"])
        summary = record(f"{td}/summary.json", {"model_type": model, "seed": seed})
        stages = summary.get("stages")
        seen = []
        if not isinstance(stages, list) or not stages:
            issues.append([td + "/summary.json", "stages: missing or empty"])
            stages = []
        declared = set()
        records = []
        for entry in stages:
            stage = entry.get("stage") if isinstance(entry, dict) else None
            if stage not in ("easy", "medium", "hard") or stage in seen:
                issues.append([td + "/summary.json", "stages.stage: invalid or duplicate"])
                continue
            seen.append(stage)
            if entry.get("model_type", model) != model:
                issues.append([td + "/summary.json", f"inconsistent_{stage}_model"])
            stem = "v2_snn_td3" if model == "snn" else "v2_td3"
            name = f"{td}/{stem}_{stage}_metrics"
            declared.add(name + ".json")
            metrics = record(name + ".json", {"model_type": model})
            identity = metrics.get("seed_manifest")
            result = metrics.get("result")
            conflicts = []
            if (not isinstance(identity, dict) or type(identity.get("base_seed")) is not int
                    or identity["base_seed"] != seed):
                conflicts.append("seed_manifest.base_seed")
            if not isinstance(result, dict) or result.get("stage") != stage:
                conflicts.append("result.stage")
            if conflicts:
                issues.append([name + ".json", ", ".join(conflicts) + ": inconsistent with path"])
            end = record(name + "_reports/stage_end.json", {"stage": stage})
            records.append((entry, name, metrics, end))
        outcome, counts, unchecked = check_course(td, summary, records, model, seed, issues)
        check_references(td + "/summary.json", summary, records, issues, optional)
        try:
            directory = archive_path(root, td)
            if directory.is_dir():
                for path in sorted(directory.iterdir()):
                    name = f"{td}/{path.name}"
                    if path.name.endswith("_metrics.json") and name not in declared:
                        issues.append([name, "unlisted_stage_record"])
        except (OSError, ValueError) as exc:
            issues.append([td, str(exc)])
        rows.append(dict(model=model, seed=seed, recorded_stages=seen, issues=issues,
                         archive_status="damaged" if issues else "limited" if unchecked else "consistent",
                         experiment_status="unknown" if issues else outcome,
                         validation_goal_counts=counts, unchecked=unchecked + optional))
    return dict(layout="seed-folders", scope="metadata_only", verified=None,
                all_listed_files_verified=False, observed=len(rows), planned=None, rows=rows, ok=all(not r["issues"] for r in rows))


def audit(root, companion=None, layout="auto"):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected an archive directory")
    if companion is not None:
        companion = companion.resolve(strict=True)
        if not companion.is_dir() or companion == root:
            raise ValueError("Expected a separate companion directory")
    manifest = archive_path(root, "manifest.json")
    if manifest.exists() and not manifest.is_file():
        raise ValueError("Expected a regular manifest file")
    has_manifest = manifest.is_file()
    names = [m for p in root.iterdir() if (m := FOLDER.fullmatch(p.name))]
    if has_manifest and names:
        raise ValueError("Mixed archive layouts")
    if layout == "auto":
        if names:
            layout = "seed-folders"
        elif companion is not None or re.match(r"^\d{8}_\d{6}--实验结果--", root.name):
            layout = "v2-results"
        else:
            layout = "v2-run"
    if companion is not None and layout != "v2-results":
        raise ValueError("Companion requires v2-results layout")
    if layout == "seed-folders" and names:
        return audit_folders(root, names)
    if layout in ("v2-results", "v2-run") and has_manifest:
        return audit_manifest(root, companion, layout == "v2-results")
    raise ValueError("Missing or incompatible archive layout")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--layout", choices=("auto", "v2-run", "v2-results", "seed-folders"),
                        default="auto")
    parser.add_argument("--companion", type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit(args.root, args.companion, args.layout)
    except (ArchiveError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    if report.get("archive_status") == "interrupted":
        return 3
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
