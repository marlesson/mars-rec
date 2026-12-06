# CLI

The `mars-rec` command is installed with the package (`pip install -e .`). This page is
generated from the Click definitions in `mars_rec/cli.py`.

!!! note "`run supervised` forwards Luigi parameters"
    Apart from `--no-cache`, `--task-class` and `--config`, every flag of `mars-rec run supervised` is
    passed verbatim to the Luigi task. For the list, see [Training parameters](../guides/training-parameters.md).
    `--config run.toml` reads the parameters from a [run file](../guides/training-parameters.md#run-files).
    The flags override it. `mars-rec task-id` takes the same options and prints the run's task id
    without running it.

!!! note "Run files instead of task ids"
    `evaluate`, `predict`, `export`, `visualize` and `compare` accept `run:<file>[?seed=N&...]` wherever
    they take a task id, e.g. `--task-id "run:configs/a.toml?seed=7"`. See
    [Run files](../guides/training-parameters.md#run-files).

!!! note "Logs go to stderr"
    Log lines (`<time> : INFO : ...`) are written to **stderr**; stdout carries only a command's
    output, so `mars-rec task-id --json | python -m json.tool` works. To keep a training log in a
    file, redirect both streams: `mars-rec run supervised ... > train.log 2>&1`.
    `mars_rec.utils.logging.setup_logging(stream=sys.stdout, force=True)` restores the old destination in
    your own scripts.

::: mkdocs-click
    :module: mars_rec.cli
    :command: cli
    :prog_name: mars-rec
    :depth: 1
    :style: table
    :list_subcommands: true
