"""Run the dual square insertion experiment."""

import sys

from .fit_eval import main

if __name__ == "__main__":
    args = sys.argv[1:]
    raise SystemExit(main(args[1:] if args[:1] == ["fit"] else args))
