"""Luigi task ids that survive new parameters."""

from __future__ import annotations

from typing import Dict, Iterable

import luigi


def drop_id_neutral_defaults(task: luigi.Task, params: Dict[str, str], names: Iterable[str]) -> Dict[str, str]:
    """Remove from ``params`` (``to_str_params`` output) the ``names`` that are at their default value.

    Luigi hashes every significant parameter, defaults included, into the task
    id. A parameter added later would therefore change the id (the cache key)
    of every existing run; leaving it out while it is at its default keeps the
    old ids, and only non-default values create new tasks.
    """
    declared = dict(task.get_params())
    for name in names:
        if name in params and params[name] == declared[name].serialize(declared[name]._default):
            del params[name]
    return params
