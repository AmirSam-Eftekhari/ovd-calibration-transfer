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
    s.add_argument("--n-images", type=int, default=400)
    s.add_argument("--seed", type=int, default=0)

    v = sub.add_parser("validate", help="validate ground truth, prompts and detections only")
    v.add_argument("--config", required=True)

    i = sub.add_parser("infer", help="(optional, untested here) run OWLv2 to create detections")
    i.add_argument("--ground-truth", required=True)
    i.add_argument("--prompts", required=True)
    i.add_argument("--image-dir", required=True)
    i.add_argument("--out", required=True)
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
            from .synthetic import write

            for p in write(args.out, args.n_images, args.seed):
                print(f"wrote {p}")
        elif args.cmd == "validate":
            from .config import load_config
            from .io import load_detections, load_ground_truth, load_prompt_sets

            cfg = load_config(args.config)
            gt = load_ground_truth(cfg.resolve(cfg.data.ground_truth))
            ps = load_prompt_sets(cfg.resolve(cfg.data.prompts), gt.categories)
            d = load_detections(cfg.resolve(cfg.data.detections), gt, ps)
            print(f"OK: {len(gt.image_ids)} GT images, {len(gt.annotations)} annotations, "
                  f"{len(ps)} prompt sets, {len(d.table)} detections on {len(d.image_ids)} images.")
        elif args.cmd == "infer":
            from .inference import run_owlv2

            p = run_owlv2(args.ground_truth, args.prompts, args.image_dir, args.out, args.model,
                          args.prompt_ids, args.score_threshold,
                          None if args.no_cap else args.top_k_per_category, args.max_images,
                          args.device, args.seed)
            print(f"wrote {p}")
    except OVDCalibError as e:
        print(f"ERROR ({type(e).__name__}): {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
