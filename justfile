# Task runner for this repo. Install `just`, then run `just` from anywhere in the repo to list recipes.
# Notebooks open in the pinned 00-foundations environment (its uv.lock), never a throwaway one.

lessons_dir := "roadmap-2027/00-foundations/lessons"
foundations := justfile_directory() / "roadmap-2027/00-foundations"
marimo := "uv run --locked --project " + quote(foundations) + " marimo"

# List the available recipes
default:
    @{{ just_executable() }} --list --unsorted --justfile {{ quote(justfile()) }}

# Open one foundations lesson in marimo with --watch, e.g. `just lesson lesson_m1_linear_algebra`
lesson name:
    #!/usr/bin/env bash
    set -euo pipefail
    file={{ quote(lessons_dir / trim_end_match(name, ".py") + ".py") }}
    if [ ! -f "$file" ]; then
        echo "error: no lesson named '{{ trim_end_match(name, ".py") }}' in {{ lessons_dir }}/" >&2
        echo "available lessons:" >&2
        for f in {{ lessons_dir }}/*.py; do echo "  $(basename "$f" .py)" >&2; done
        exit 1
    fi
    exec {{ marimo }} edit --watch "$file"

# Open the whole lessons folder in marimo with --watch and pick a notebook from the file browser
lessons:
    {{ marimo }} edit --watch {{ lessons_dir }}

# Open any marimo notebook with --watch, using the 00-foundations environment by default
nb path project=foundations:
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ quote(invocation_directory()) }}
    if [ ! -f {{ quote(path) }} ]; then
        echo "error: notebook not found: {{ path }}" >&2
        exit 1
    fi
    exec uv run --locked --project {{ quote(project) }} marimo edit --watch {{ quote(path) }}
