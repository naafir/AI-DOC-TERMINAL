"""
app.py
======

WHY THIS FILE EXISTS:
----------------------
`app.py` is the ENTRY POINT of the backend - the file you actually run
with `python app.py`. Its job is deliberately narrow:
    1. Validate configuration (fail fast if misconfigured).
    2. Create the Flask application object.
    3. Register the routes (via the Blueprint from routes.py).
    4. Start the web server.

Everything else (HTTP handling logic, Gemini calls, validation, logging
setup) is delegated to other files. This keeps app.py readable as a
"table of contents" for the whole backend - anyone opening this file first
should understand the overall shape of the app in a few seconds.

DESIGN PATTERN USED:
This follows the "Application Factory" spirit (a very common Flask
pattern) - even though we keep it simple with a single `create_app()`
function rather than a full factory class, the idea is the same: building
the Flask app is a DELIBERATE, explicit step, not just a bare
`app = Flask(__name__)` at module level with everything bolted on.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why call Config.validate() before creating the Flask app?"
  -> Fail-fast: there's no point starting a web server that will fail on
     its very first real request. We want a broken config to be OBVIOUS
     immediately, with a helpful message, not buried in a stack trace
     after a user's first request.
- "Why `if __name__ == '__main__':`?"
  -> This guard ensures `app.run(...)` only executes when app.py is run
     DIRECTLY (`python app.py`), not when it's imported as a module (e.g.
     by a test file, or by a production WSGI server like gunicorn, which
     imports the `app` object directly without wanting it to auto-start).
- "Why not just use Flask's built-in dev server in production?"
  -> Flask's built-in server is single-threaded-by-default, not hardened
     for concurrent traffic, and prints a warning about this itself. In
     real production you'd run this via gunicorn/uwsgi behind a reverse
     proxy - explained further in README.md's "Future Improvements".
"""

from flask import Flask

from config import Config
from routes import api
from utils import logger


def create_app():
    """
    Build and configure the Flask application object.

    WHY A FUNCTION INSTEAD OF MODULE-LEVEL CODE?
    Wrapping app creation in a function means we can call create_app()
    from a test suite too (e.g. `app = create_app()` inside a pytest
    fixture) without needing to run this whole file as a script. It also
    makes the startup SEQUENCE explicit and easy to follow top-to-bottom.
    """
    # STEP 1: Validate configuration FIRST, before anything else touches
    # the network or the filesystem. If GEMINI_API_KEY is missing, this
    # call prints a friendly error and exits the whole program (sys.exit).
    Config.validate()

    # STEP 2: Create the actual Flask application instance.
    # `__name__` tells Flask the "import name" of this module, which it
    # uses internally to locate resources (templates/static files) relative
    # to this file - standard boilerplate for every Flask app.
    app = Flask(__name__)

    # STEP 3: Register our Blueprint (all routes from routes.py) onto the
    # app. Without this line, Flask would have no idea that GET /health or
    # POST /prompt exist - the Blueprint object holds route definitions,
    # but they only become "live" once registered on an app.
    app.register_blueprint(api)

    logger.info("Flask application created and routes registered.")
    return app


# We call create_app() at MODULE level (not inside the __name__ guard)
# so that the resulting `app` object is importable by WSGI servers like
# gunicorn (`gunicorn app:app`) without needing app.py to be executed as
# a script. This is standard Flask convention.
app = create_app()


if __name__ == "__main__":
    # This block ONLY runs when you execute `python app.py` directly - see
    # the docstring above for why that distinction matters.
    logger.info(
        f"Starting Flask dev server on {Config.HOST}:{Config.PORT} "
        f"(debug={Config.DEBUG})"
    )

    # app.run() starts Flask's built-in development web server, which
    # blocks (keeps running) until you press Ctrl+C.
    #   host: which network interface to bind to (0.0.0.0 = all interfaces,
    #         so it's reachable from other devices on your network too).
    #   port: which TCP port to listen on.
    #   debug: enables auto-reload on code changes + detailed error pages.
    #          NEVER leave this True in a real production deployment - it
    #          can leak stack traces (including source code!) to clients.
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
