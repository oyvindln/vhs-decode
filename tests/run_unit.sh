#!/bin/bash

VHS_DECODE_ROOT="${GITHUB_WORKSPACE:-$(pwd)}"

# Three of ld-decode's suites compare against values that move with the
# library versions: two fail from scipy 1.18, one with numpy 2.5 and numba
# 0.68.  pip installs the newest; the Nix functional job, which pins older
# ones, still runs them.
DESELECT=(
    --deselect "tests/unit/test_demod_half_rate.py::test_the_full_rate_delays_are_unchanged[PAL]"
    --deselect "tests/unit/test_start_finder.py::test_sync_only_demodulation_matches_the_normal_sync_path"
    --deselect "tests/unit/test_pulses_burst_lines.py::test_burst_levels_at_the_buffer_edges_and_on_bad_samples[NTSC]"
)

python3 -m pytest --rootdir="$VHS_DECODE_ROOT" "$VHS_DECODE_ROOT/tests/unit" -v "${DESELECT[@]}"
