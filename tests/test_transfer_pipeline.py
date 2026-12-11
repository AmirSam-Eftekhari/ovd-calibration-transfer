import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ovd_calib.config import load_config, parse_config
from ovd_calib.errors import ConfigError, InsufficientCalibrationData, ValidationError
from ovd_calib.io import parse_detections, parse_ground_truth, parse_prompt_sets
from ovd_calib.matching import match_detections
from ovd_calib.splits import ImageSplit, split_images
from ovd_calib.synthetic import generate
from ovd_calib.transfer import TransferSettings, run_transfer_experiment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synth():
    return generate(n_images=200, seed=1)


def _prepare(synth, mutate=None):
    data = copy.deepcopy(synth)
    if mutate:
        mutate(data)
    gt = parse_ground_truth(data["ground_truth.json"])
    ps = parse_prompt_sets(data["prompts.json"], gt.categories)
    d = parse_detections(data["detections.json"], gt, ps)
    return gt, d, match_detections(gt, d)


def _settings(**kw):
    base = dict(methods=["platt", "isotonic"], min_positives=10, min_negatives=10,
                n_bins=10, n_bootstrap=30)
    base.update(kw)
    return TransferSettings(**base)


def test_condition_structure_and_gaps(synth):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    res = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories), _settings(), seed=0)
    mt = res.metrics[res.metrics.metric == "brier"]
    k, n_meth = 4, 2
    assert (mt.condition == "uncalibrated").sum() == k
    assert (mt.condition == "oracle").sum() == k * n_meth
    assert (mt.condition == "cross").sum() == k * (k - 1) * n_meth
    assert (mt.condition == "pooled_others").sum() == k * n_meth
    oracle = mt[mt.condition == "oracle"]
    assert (oracle.source_prompt == oracle.target_prompt).all()
    cross = mt[mt.condition == "cross"]
    assert (cross.source_prompt != cross.target_prompt).all()
    assert (res.metrics.status == "ok").all()
    assert res.metrics.n_valid.min() > 0
    # gap point == difference of point estimates
    g = res.gaps[(res.gaps.metric == "brier") & (res.gaps.reference == "oracle")].iloc[0]
    pt = lambda c, src: mt[(mt.target_prompt == g.target_prompt) & (mt.method == g.method)
                           & (mt.condition == c) & (mt.source_prompt == src)].point.item()
    assert g.point == pytest.approx(pt(g.condition, g.source_prompt) - pt("oracle", g.target_prompt))
    # detection metrics are reported separately, including missed objects
    assert {"map", "recall", "n_missed_gt"} <= set(res.detection.columns)
    assert (res.detection.n_missed_gt > 0).all()
    # oracle calibration should beat uncalibrated on this synthetic data (by construction)
    ece = res.metrics[res.metrics.metric == "adaptive_ece"]
    for t in d.prompt_ids:
        unc = ece[(ece.target_prompt == t) & (ece.condition == "uncalibrated")].point.item()
        orc = ece[(ece.target_prompt == t) & (ece.condition == "oracle") & (ece.method == "platt")].point.item()
        assert orc < unc


def test_identical_prompt_copy_transfers_exactly(synth):
    """If prompt 'copy' has exactly the same detections as 'canonical', fitting on
    'copy' must give exactly the oracle result for 'canonical'."""
    def add_copy(data):
        data["prompts.json"]["prompt_sets"].append(
            dict(data["prompts.json"]["prompt_sets"][0], id="copy"))  # copy of 'base'
        dets = data["detections.json"]
        dets["detections"] += [dict(x, prompt_id="copy") for x in dets["detections"]
                               if x["prompt_id"] == "base"]
        dets["meta"]["prompt_ids"].append("copy")

    gt, d, m = _prepare(synth, add_copy)
    split = split_images(d.image_ids, 0.5, seed=0)
    res = run_transfer_experiment(m, split, ["base", "copy"], sorted(gt.categories),
                                  _settings(n_bootstrap=5), seed=0)
    g = res.gaps[(res.gaps.target_prompt == "base") & (res.gaps.reference == "oracle")]
    np.testing.assert_allclose(g.point.to_numpy(), 0.0, atol=1e-12)


def test_calibrators_never_see_test_images(synth):
    """Changing every test-image detection must not change fitted calibrators."""
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    s = _settings(n_bootstrap=0)
    r1 = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories), s, seed=0)
    det2 = m.detections.copy()
    test_mask = det2.image_id.isin(split.test)
    det2.loc[test_mask, "score"] = 1.0 - det2.loc[test_mask, "score"]
    det2.loc[test_mask & det2.in_calibration, "label"] = 1.0 - det2.loc[test_mask & det2.in_calibration, "label"]
    m2 = type(m)(detections=det2, gt_stats=m.gt_stats, filter_summary=m.filter_summary)
    r2 = run_transfer_experiment(m2, split, d.prompt_ids, sorted(gt.categories), s, seed=0)
    assert json.dumps(r1.calibrator_params, sort_keys=True) == json.dumps(r2.calibrator_params, sort_keys=True)
    assert not r1.metrics.point.equals(r2.metrics.point)


def test_overlapping_split_rejected(synth):
    from ovd_calib.errors import LeakageError

    gt, d, m = _prepare(synth)
    bad = ImageSplit(calibration=d.image_ids[:100], test=d.image_ids[90:])
    with pytest.raises(LeakageError):
        run_transfer_experiment(m, bad, d.prompt_ids, sorted(gt.categories), _settings(), seed=0)


def test_insufficient_data_skip_and_error(synth):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    res = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories),
                                  _settings(min_positives=10**6, n_bootstrap=5), seed=0)
    calibrated = res.metrics[res.metrics.condition != "uncalibrated"]
    assert (calibrated.status == "skipped_insufficient_data").all()
    assert calibrated.point.isna().all() and (calibrated.n_valid == 0).all()
    assert len(res.skipped) == 2 * 8  # 2 methods x (4 single + 4 pooled sources)
    unc = res.metrics[res.metrics.condition == "uncalibrated"]
    assert unc.point.notna().all()
    with pytest.raises(InsufficientCalibrationData):
        run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories),
                                _settings(min_positives=10**6, on_insufficient="error"), seed=0)


def test_per_category_granularity(synth):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    res = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories),
                                  _settings(granularity="per_category", min_positives=3,
                                            min_negatives=3, n_bootstrap=5), seed=0)
    key = next(iter(res.calibrator_params))
    assert set(res.calibrator_params[key]) == {str(c) for c in gt.categories}


def test_deterministic(synth):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    a = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories), _settings(), seed=42)
    b = run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories), _settings(), seed=42)
    pd.testing.assert_frame_equal(a.metrics, b.metrics)
    pd.testing.assert_frame_equal(a.gaps, b.gaps)


@pytest.mark.parametrize("kw", [{"methods": []}, {"methods": ["temp"]}, {"on_insufficient": "x"},
                                {"n_bins": 1}, {"confidence_level": 1.0}, {"granularity": "x"}])
def test_bad_settings(synth, kw):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    with pytest.raises(ConfigError):
        run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories), _settings(**kw), seed=0)


def test_too_few_test_detections(synth):
    gt, d, m = _prepare(synth)
    split = split_images(d.image_ids, 0.5, seed=0)
    with pytest.raises(ValidationError, match="fewer than n_bins"):
        run_transfer_experiment(m, split, d.prompt_ids, sorted(gt.categories),
                                _settings(n_bins=100000), seed=0)


# ----------------------------- config + pipeline ----------------------------- #
def _config(tmp_path, **overrides):
    raw = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    for k in ("ground_truth", "prompts", "detections", "contrasts"):
        raw["data"][k] = str(ROOT / "data" / "synthetic" / f"{k}.json")
    raw["output_dir"] = str(tmp_path / "out")
    raw["bootstrap"]["n_replicates"] = 20
    for k, v in overrides.items():
        if isinstance(v, dict):
            raw.setdefault(k, {}).update(v)
        else:
            raw[k] = v
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_pipeline_end_to_end_and_reproducible(tmp_path):
    from ovd_calib.pipeline import run

    cfg = load_config(_config(tmp_path))
    run(cfg)
    out = tmp_path / "out"
    expected = {"run_manifest.json", "split.json", "match_summary.json", "calibrator_params.json",
                "skipped.json", "matched_detections.csv", "calibration_metrics.csv", "transfer_gaps.csv",
                "detection_metrics.csv", "calibration_population.csv", "summary.md"}
    assert expected <= {p.name for p in out.iterdir()}
    man = json.loads((out / "run_manifest.json").read_text())
    assert len(man["inputs"]["detections"]["sha256"]) == 64
    assert "SYNTHETIC DATA" in (out / "summary.md").read_text()
    first = {f: (out / f).read_bytes() for f in ("calibration_metrics.csv", "transfer_gaps.csv", "split.json")}
    run(cfg)
    for f, content in first.items():
        assert (out / f).read_bytes() == content, f"{f} not reproducible"


def test_cli_run_and_error_exit_code(tmp_path, capsys):
    from ovd_calib.cli import main

    assert main(["run", "--config", str(_config(tmp_path))]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\ndata: {}\noutput_dir: x\n")
    assert main(["run", "--config", str(bad)]) == 2
    assert "ConfigError" in capsys.readouterr().err


@pytest.mark.parametrize("raw, msg", [
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o",
      "typo": 1}, "unknown top-level key"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o",
      "matching": {"iou": 0.5}}, "unknown key"),
    ({"data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o"}, "missing required"),
    ({"seed": "1", "data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o"}, "seed"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o",
      "experiment": {"mode": "prompt_sets"}, "calibration": {"min_positives": True}}, "min_positives"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c"}, "output_dir": "o"},
     "requires data.contrasts"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c", "contrasts": "d"},
      "output_dir": "o", "experiment": {"mode": "x"}}, "experiment.mode"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c", "contrasts": "d"},
      "output_dir": "o", "experiment": {"include_relations": ["synonymish"]}}, "include_relations"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c", "contrasts": "d"},
      "output_dir": "o", "calibration": {"platt_min_slope": 0}}, "platt_min_slope"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c", "contrasts": "d"},
      "output_dir": "o", "matching": {"max_dets_per_image": 100}}, "unknown key"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b", "detections": "c", "contrasts": "d"},
      "output_dir": "o", "matching": {"max_dets_per_image_category": 0}}, "max_dets_per_image_category"),
    ({"seed": 1, "data": {"ground_truth": "a", "prompts": "b"}, "output_dir": "o"}, "data"),
])
def test_config_validation(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_config(raw)


def test_config_paths_relative_to_config_file(tmp_path):
    cfg = load_config(ROOT / "configs" / "synthetic.yaml")
    assert cfg.resolve(cfg.data.detections) == (ROOT / "data" / "synthetic" / "detections.json").resolve()


def test_all_shipped_configs_parse():
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = load_config(p)
        assert cfg.seed == 20261203, p.name
    assert load_config(ROOT / "configs" / "coco_pilot_template.yaml").experiment.inference_mode == \
        "independent_class_queries"
    assert load_config(ROOT / "configs" / "synthetic_independent.yaml").matching.max_dets_per_image_category is None

def test_pipeline_multilabel_stratified_end_to_end(tmp_path):
    from ovd_calib.pipeline import run

    cfg = load_config(_config(
        tmp_path,
        split={"method": "multilabel_stratified"},
    ))
    run(cfg)

    out = tmp_path / "out"
    split_data = json.loads((out / "split.json").read_text())
    manifest = json.loads((out / "run_manifest.json").read_text())

    calibration = set(split_data["calibration"])
    test = set(split_data["test"])

    gt_path = ROOT / "data" / "synthetic" / "ground_truth.json"
    gt = parse_ground_truth(json.loads(gt_path.read_text()))

    n_images = len(gt.image_ids)
    n_calibration = int(n_images * 0.5)

    assert split_data["method"] == "multilabel_stratified"
    assert len(calibration) == n_calibration
    assert len(test) == n_images - n_calibration
    assert calibration.isdisjoint(test)
    assert calibration | test == set(gt.image_ids.tolist())

    assert manifest["split"]["method"] == "multilabel_stratified"
    assert manifest["split"]["n_calibration_images"] == n_calibration
    assert manifest["split"]["n_test_images"] == n_images - n_calibration

    prevalence = split_data["category_prevalence"]
    assert prevalence == manifest["split"]["category_prevalence"]

    target_categories = split_data["stratification_categories"]
    assert sorted(int(k) for k in prevalence) == target_categories

    for category_id in target_categories:
        positive_ids = set(
            gt.annotations.loc[
                (gt.annotations["category_id"] == category_id)
                & (gt.annotations["iscrowd"] == 0),
                "image_id",
            ].astype(int)
        )
        stats = prevalence[str(category_id)]

        assert stats["positive_images_total"] == len(positive_ids)
        assert stats["positive_images_calibration"] == len(positive_ids & calibration)
        assert stats["positive_images_test"] == len(positive_ids & test)

def test_json_sqlite_pipeline_parity_end_to_end(tmp_path):
    from ovd_calib.pipeline import run
    from ovd_calib.sqlite_store import SQLiteDetectionStore

    source = ROOT / "data" / "synthetic" / "detections.json"
    data = json.loads(source.read_text(encoding="utf-8"))

    # Build a SQLite copy while preserving metadata and detection order.
    sqlite_path = tmp_path / "detections.sqlite"
    with SQLiteDetectionStore(sqlite_path) as store:
        store.set_meta(data["meta"])
        store.add_batch(data["detections"])
        assert store.count() == len(data["detections"])

    # Prepare independent configurations and output directories.
    json_dir = tmp_path / "json"
    sqlite_dir = tmp_path / "sqlite"
    json_dir.mkdir()
    sqlite_dir.mkdir()

    json_cfg = load_config(_config(json_dir))
    sqlite_cfg = load_config(
        _config(sqlite_dir, data={"detections": str(sqlite_path)})
    )

    # Execute both complete pipelines.
    run(json_cfg)
    run(sqlite_cfg)

    json_out = json_dir / "out"
    sqlite_out = sqlite_dir / "out"

    # JSON artifacts must be byte-identical.
    for name in [
        "split.json",
        "match_summary.json",
        "calibrator_params.json",
        "skipped.json",
    ]:
        assert (json_out / name).read_bytes() == (
            sqlite_out / name
        ).read_bytes(), name

    # All metric tables must be exactly equal.
    for name in [
        "calibration_metrics.csv",
        "transfer_gaps.csv",
        "detection_metrics.csv",
        "calibration_population.csv",
    ]:
        left = pd.read_csv(json_out / name)
        right = pd.read_csv(sqlite_out / name)
        pd.testing.assert_frame_equal(left, right, check_exact=True)

    # Matched rows may be emitted in a different order.
    left = pd.read_csv(json_out / "matched_detections.csv")
    right = pd.read_csv(sqlite_out / "matched_detections.csv")

    left = left.sort_values("det_id").reset_index(drop=True)
    right = right.sort_values("det_id").reset_index(drop=True)

    pd.testing.assert_frame_equal(left, right, check_exact=True)

    # Input paths and hashes differ; scientific split metadata must not.
    left_manifest = json.loads(
        (json_out / "run_manifest.json").read_text(encoding="utf-8")
    )
    right_manifest = json.loads(
        (sqlite_out / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert left_manifest["split"] == right_manifest["split"]
