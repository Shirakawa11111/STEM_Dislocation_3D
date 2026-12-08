"""Allow ``python -m stem3d`` to behave like the installed command."""

from stem3d.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
