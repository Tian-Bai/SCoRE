"""Seed loops, raw-CSV output, and argument checks shared by the experiments."""

from concurrent.futures import ProcessPoolExecutor
import hashlib

import numpy as np
import pandas as pd
from tqdm import tqdm


def _call(task):
    function, arguments = task
    return function(**arguments)


def run_tasks(function, calls, desc, jobs=1):
    """Concatenate the rows of function(**call) over calls, in order.

    With jobs > 1 the calls run in worker processes, so function must be
    defined at the top level of its module. Results do not depend on jobs.
    """
    tasks = [(function, call) for call in calls]
    if jobs == 1:
        return [row for rows in tqdm(map(_call, tasks), total=len(tasks), desc=desc) for row in rows]
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        return [row for rows in tqdm(executor.map(_call, tasks), total=len(tasks), desc=desc) for row in rows]


def seed_range(args):
    return range(args.seed_start, args.seed_start + args.nrep)


def seed_label(args):
    """File-name suffix; separate seed ranges can be run and plotted together."""
    return f"seeds_{args.seed_start}_{args.seed_start + args.nrep - 1}"


def raw_frame(rows, metadata):
    """Raw replication rows, with the run configuration in constant columns."""
    frame = pd.DataFrame(rows)
    for key, value in metadata.items():
        frame[key] = value
    return frame


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_positive(parser, args, names):
    if any(getattr(args, name) <= 0 for name in names):
        parser.error(f"{', '.join(name.replace('_', '-') for name in names)} must be positive.")


def require_unique(parser, args, names):
    for name in names:
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"{name.replace('_', '-')} must not contain duplicates.")


def require_unit_interval(parser, name, values):
    if any(not 0 < value < 1 for value in values):
        parser.error(f"{name} must lie strictly between 0 and 1.")


def require_finite(parser, name, value, allow_zero=False):
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        parser.error(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
