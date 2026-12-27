"""Change over time in OASIS-2 (an extra study: no model, no enhancement).

    uv run python -m scripts.run_oasis2 measure 1    # every scan in archive part 1, then: measure 2
    uv run python -m scripts.run_oasis2 evaluate

Needs `run_dementia_cleaned prepare` first (it builds the template), and from the OASIS website (registration):
data/oasis2/raw/OAS2_RAW_PART1.tar.gz, OAS2_RAW_PART2.tar.gz and data/oasis2/oasis_longitudinal_demographics.xlsx.
"""
import sys

from dementia import longitudinal
from scripts.run_dementia_cleaned import write

if __name__ == "__main__":
    match sys.argv[1:]:
        case ["measure", ("1" | "2") as part]:
            longitudinal.measure(int(part))
        case ["evaluate"]:
            write("oasis2_change_over_time.csv", longitudinal.evaluate())
        case _:
            raise SystemExit(__doc__)
