"""Print the complete verification trace for one claim."""

import argparse
import sys

from src.pipeline import verify_one_claim


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("claim")
    parser.add_argument("--claim-id")
    args = parser.parse_args()
    result = verify_one_claim(args.claim, args.claim_id)
    sys.stdout.reconfigure(encoding="utf-8")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
