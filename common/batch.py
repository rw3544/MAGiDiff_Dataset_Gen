"""Run independent timestamp jobs with restartable, per-output locks."""

from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
import traceback

from common.pairing import output_path, process_single_cube
from common.reprojection import make_parser


def _is_stale(processing_dir, timeout_minutes):
    """Check if a .processing lock is stale (older than timeout_minutes)."""
    if timeout_minutes <= 0:
        return False
    try:
        mtime = os.path.getmtime(processing_dir)
        age_minutes = (time.time() - mtime) / 60.0
        return age_minutes >= timeout_minutes
    except OSError:
        return False


def _reclaim_stale_lock(processing_dir):
    """Try to remove a stale .processing directory so it can be re-acquired."""
    try:
        os.rmdir(processing_dir)
        return True
    except OSError:
        return False


def _process(args, destination):
    locks = destination.parent / "locks"
    locks.mkdir(exist_ok=True)
    lock = locks / f"{destination.stem}.processing"
    failed = locks / f"{destination.stem}.failed"
    if _is_stale(lock, args.lock_timeout):
        _reclaim_stale_lock(lock)
    try:
        lock.mkdir()
    except FileExistsError:
        return "locked"

    try:
        if destination.is_file() and not args.overwrite:
            return "exists"
        if failed.exists() and not (args.retry_failed or args.overwrite):
            return "previously failed"
        if process_single_cube(args, verbose=False) is None:
            return "no match"
        failed.unlink(missing_ok=True)
        return "written"
    except Exception:
        failed.write_text(traceback.format_exc())
        return "failed"
    finally:
        lock.rmdir()


def run_batch(instrument):
    parser = make_parser(instrument, batch=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    pattern = f"*_{instrument}_cube_upsampled.fits"
    cubes = sorted(Path(args.cube_dir).glob(pattern))
    if not cubes:
        parser.error(f"No {pattern} files found under {args.cube_dir}")

    # A single root may span years. Multiple SYIA roots are named by year.
    roots = args.hmi_base_dir
    by_year = {Path(folder).name[-4:]: folder for folder in roots}
    if len(roots) > 1 and (len(by_year) != len(roots) or not all(y.isdigit() and len(y) == 4 for y in by_year)):
        parser.error("Each SuperSynthIA input root must end in a different four-digit year")
    jobs = []
    for cube in cubes:
        hmi_root = roots[0] if len(roots) == 1 else by_year.get(cube.name[:4])
        if hmi_root is None:
            print(f"Skipping {cube.name}, no SuperSynthIA root for {cube.name[:4]}")
            continue
        job = Namespace(**vars(args))
        job.hmi_base_dir = hmi_root
        job.hmi_files = None
        job.cube_fits = str(cube)
        destination = output_path(args.output_dir, job.cube_fits)
        if destination.is_file() and not args.overwrite:
            continue
        if args.dry_run:
            print(f"{cube.name} + {hmi_root} -> {destination}")
        jobs.append((job, destination))

    print(f"{len(jobs)} of {len(cubes)} observations selected")
    if args.dry_run or not jobs:
        return

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process, job, path): path for job, path in jobs}
        for future in as_completed(futures):
            status = future.result()
            print(f"{futures[future].name} {status}")
            failures += status in ("failed", "previously failed")
    if failures:
        raise SystemExit(f"{failures} failures. See --output-dir/locks and use --retry-failed.")
