"""Command-line interface: ``python -m ovd_calib <command> ...``."""

from __future__ import annotations

import argparse
import sys

from .errors import OVDCalibError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ovd_calib", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the calibration-transfer experiment from a YAML config")
    r.add_argument("--config", required=True)

    s = sub.add_parser("make-synthetic", help="write the synthetic smoke-test dataset")
    s.add_argument("--out", required=True)
    s.add_argument("--n-images", type=int, default=400, help="(independent_mock default 250 if you pass --n-images 250)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--kind", choices=["direct", "independent_mock"], default="direct",
                   help="direct = score-distortion generator; independent_mock = MOCK raw logits/boxes run "
                        "through the real independent_class_queries code path (not OWLv2)")

    v = sub.add_parser("validate", help="validate ground truth, prompts and detections only")
    v.add_argument("--config", required=True)

    m = sub.add_parser("make-coco-prompts", help="build prompts.json + contrasts.json for COCO from a spec")
    m.add_argument("--coco", required=True, help="COCO instances json (categories are read from it)")
    m.add_argument("--spec", required=True)
    m.add_argument("--out-dir", required=True)

    i = sub.add_parser("infer", help="(optional, untested here) run OWLv2 to create detections")
    i.add_argument("--ground-truth", required=True)
    i.add_argument("--prompts", required=True)
    i.add_argument("--image-dir", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--inference-mode", required=True,
                   choices=["independent_class_queries", "max_class_postprocess"],
                   help="REQUIRED (no default, so modes are never mixed silently). independent_class_queries = "
                        "per-class sigmoid scores, no max over classes (recommended); max_class_postprocess = "
                        "original HF post-processing")
    i.add_argument("--class-chunk-size", type=int,
                   help="process classes in chunks of this size (memory control; results identical)")
    i.add_argument("--contrasts", help="contrast manifest; validates prompt sets before any model call")
    i.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    i.add_argument("--prompt-ids", nargs="*")
    i.add_argument("--score-threshold", type=float, default=0.01)
    i.add_argument("--top-k-per-category", type=int, default=100,
                   help="per-image, per-category cap (same for every prompt set)")
    i.add_argument("--no-cap", action="store_true", help="disable the per-category cap")
    i.add_argument("--max-images", type=int,
                   help="seeded random sample of this many images (sorted before inference)")
    i.add_argument("--device")
    i.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            from .config import load_config
            from .pipeline import run

            cfg = load_config(args.config)
            res = run(cfg)
            print(f"Done. Outputs in {cfg.resolve(cfg.output_dir)}")
            if res.skipped:
                print(f"WARNING: {len(res.skipped)} calibrator(s) skipped for insufficient data; see skipped.json")
        elif args.cmd == "make-synthetic":
            if args.kind == "direct":
                from .synthetic import write
            else:
                from .synthetic_raw import write
            for p in write(args.out, args.n_images, args.seed):
                print(f"wrote {p}")
        elif args.cmd == "validate":
            from .config import load_config
            from .io import load_detections, load_ground_truth, load_prompt_sets

            cfg = load_config(args.config)
            gt = load_ground_truth(cfg.resolve(cfg.data.ground_truth))
            ps = load_prompt_sets(cfg.resolve(cfg.data.prompts), gt.categories)
            d = load_detections(cfg.resolve(cfg.data.detections), gt, ps)
            from .provenance import check_provenance

            check_provenance(d.meta, gt, ps, d.prompt_ids, cfg.experiment.inference_mode)
            print(f"OK: {len(gt.image_ids)} GT images, {len(gt.annotations)} annotations, "
                  f"{len(ps)} prompt sets, {len(d.table)} detections on {len(d.image_ids)} images.")
        elif args.cmd == "make-coco-prompts":
            from .coco_prompts import write

            for p in write(args.coco, args.spec, args.out_dir):
                print(f"wrote {p}")
        elif args.cmd == "infer":
            from .inference import run_owlv2

            p = run_owlv2(args.ground_truth, args.prompts, args.image_dir, args.out,
                          inference_mode=args.inference_mode, model_name=args.model,
                          prompt_ids=args.prompt_ids, score_threshold=args.score_threshold,
                          top_k_per_category=None if args.no_cap else args.top_k_per_category,
                          class_chunk_size=args.class_chunk_size, max_images=args.max_images,
                          device=args.device, seed=args.seed, contrasts=args.contrasts)
            print(f"wrote {p}")
    except OVDCalibError as e:
        print(f"ERROR ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
