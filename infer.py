"""Run SparkRT inference from the repository checkout."""

import sys

from sparkrt.__main__ import main


if __name__ == "__main__":
    main(["infer", *sys.argv[1:]], infer_prog="python infer.py")
