"""Run the Flask app.

Development:  python run.py --debug
Production:   python run.py            (uses waitress)
"""

from __future__ import annotations

import argparse
import os

from app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--host", default=os.environ.get("BTD_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BTD_PORT", "5000")))
    parser.add_argument(
        "--debug", action="store_true", help="Flask development server with reloader"
    )
    args = parser.parse_args()
    app = create_app()
    if args.debug:
        app.run(host=args.host, port=args.port, debug=True)
    else:
        from waitress import serve

        serve(app, host=args.host, port=args.port, threads=4)


if __name__ == "__main__":
    main()
