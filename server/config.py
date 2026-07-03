"""
config.py
=========

WHY THIS FILE EXISTS:
----------------------
Every real backend needs a single, trusted place where configuration values
(API keys, model names, ports, log paths, etc.) are read and validated.

If we scattered `os.environ.get("GEMINI_API_KEY")` calls across app.py,
routes.py, and gemini_service.py, we would end up with:
    - Duplicate logic for validation
    - Different files potentially reading different values
    - No single place to look when config is wrong

This is called the "Single Source of Truth" pattern for configuration.

DESIGN PATTERN USED:
---------------------
This is a "Configuration Object" pattern (sometimes called a Settings
Module). Instead of passing raw strings around, other files import the
`Config` class and use `Config.GEMINI_API_KEY`, `Config.MODEL_NAME`, etc.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why not just use os.environ.get() everywhere?"
  -> Because centralizing config makes it testable, mockable, and prevents
     scattered/duplicate validation logic.
- "Why load .env with python-dotenv instead of exporting env vars manually?"
  -> .env files let developers keep secrets out of shell history and out of
     version control (.env is gitignored), while still using standard
     os.environ under the hood.
- "What happens if GEMINI_API_KEY is missing?"
  -> We fail LOUDLY and EARLY (at startup), not silently at request time.
     This is called "fail-fast" design.
"""

import os
import sys

# python-dotenv reads a ".env" file and loads its key=value pairs into
# os.environ, exactly as if you had typed `export GEMINI_API_KEY=...` in
# your terminal. We do this so developers don't have to manually export
# environment variables every time they open a new terminal.
from dotenv import load_dotenv

# load_dotenv() looks for a file named ".env" in the current working
# directory (or parent directories) and loads it. It must be called BEFORE
# we try to read any environment variables below, otherwise they won't
# exist yet in os.environ.
load_dotenv()


class Config:
    """
    Config is a plain class used as a "namespace" for settings.

    WHY A CLASS INSTEAD OF A DICTIONARY OR MODULE-LEVEL VARIABLES?
    We use a class (not instantiated - we never do Config()) purely as an
    organizational container. This gives us:
        - Dot-notation access: Config.MODEL_NAME
        - IDE autocomplete support
        - A natural place to attach validation methods (see validate())

    All attributes below are "class attributes" - they belong to the class
    itself, not to an instance of the class. This is intentional: we only
    ever need ONE configuration for the whole app (a "singleton"-like use).
    """

    # ------------------------------------------------------------------
    # GEMINI / AI CONFIGURATION
    # ------------------------------------------------------------------

    # We NEVER hardcode secrets in source code. Instead we read the API key
    # from an environment variable. This means:
    #   1. The key never gets committed to Git (as long as .env is gitignored)
    #   2. Different environments (dev, staging, prod) can use different keys
    #      without changing a single line of code.
    # os.environ.get() returns None if the variable is not set, instead of
    # raising an exception - we handle that None case explicitly in validate().
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

    # The model name is intentionally hardcoded per the project spec.
    # In a larger production system, you MIGHT make this an env var too
    # (so you can swap models without a code deploy), but hardcoding it
    # here keeps the learning project simple and explicit.
    MODEL_NAME = "gemini-2.5-flash"

    # ------------------------------------------------------------------
    # FLASK SERVER CONFIGURATION
    # ------------------------------------------------------------------

    # HOST "0.0.0.0" means "listen on all available network interfaces".
    # We read it from an env var with a sensible default ("0.0.0.0") using
    # os.environ.get(key, default) so the server still works out-of-the-box
    # even if the developer didn't set FLASK_HOST.
    HOST = os.environ.get("FLASK_HOST", "0.0.0.0")

    # PORT is read as a string from the environment and must be converted
    # to an int, because Flask's app.run(port=...) expects an integer.
    PORT = int(os.environ.get("FLASK_PORT", 5000))

    # DEBUG mode enables Flask's auto-reloader and detailed error pages.
    # We compare the string against "true" (case-insensitively) because
    # ALL environment variables are strings - there is no "boolean" type
    # in a .env file. "True", "true", "TRUE" should all work.
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    # ------------------------------------------------------------------
    # GEMINI GENERATION PARAMETERS
    # ------------------------------------------------------------------
    # These control HOW the model generates text. We centralize them here
    # so gemini_service.py doesn't have magic numbers scattered in it.

    # temperature: controls randomness/creativity of output.
    #   0.0 = fully deterministic (same input -> same output almost always)
    #   1.0+ = more random/creative, more prone to "hallucination-like" variety
    # 0.7 is a common default that balances coherence with variety.
    TEMPERATURE = float(os.environ.get("GEMINI_TEMPERATURE", 0.7))

    # max_output_tokens: hard ceiling on how long the model's response can be.
    # Tokens are roughly ~4 characters of English text each. We cap this to
    # avoid runaway costs and runaway response times.
    MAX_OUTPUT_TOKENS = int(os.environ.get("GEMINI_MAX_TOKENS", 2048))

    # Request timeout (in seconds) for how long we wait for Gemini to respond
    # before giving up. Without a timeout, a hung network call could freeze
    # our Flask worker thread forever - a serious production bug.
    GEMINI_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", 30))

    # ------------------------------------------------------------------
    # LOGGING CONFIGURATION
    # ------------------------------------------------------------------

    LOG_DIR = os.environ.get("LOG_DIR", "logs")
    LOG_FILE = os.path.join(LOG_DIR, "server.log")

    @staticmethod
    def validate():
        """
        Validate that all REQUIRED configuration is present and sane.

        WHY A STATIC METHOD?
        We don't need any instance state (self) - this function only reads
        class attributes and either passes silently or exits the program.
        A @staticmethod signals to readers: "this doesn't depend on any
        particular Config object, just call it directly as Config.validate()".

        WHY sys.exit() INSTEAD OF RAISING AN EXCEPTION?
        This is called once, at application startup, from app.py. If config
        is invalid, there is NO valid way to continue running the server -
        every request would fail anyway. Printing a friendly, human-readable
        error and exiting immediately (fail-fast) is far more helpful to a
        developer than letting the app start and crash mysteriously on the
        first real request.
        """
        errors = []

        # Check 1: API key must exist at all.
        if not Config.GEMINI_API_KEY:
            errors.append(
                "GEMINI_API_KEY is missing. "
                "Create a '.env' file in the server/ directory "
                "(copy .env.example) and set GEMINI_API_KEY=your_key_here. "
                "Get a key from https://aistudio.google.com/apikey"
            )

        # Check 2: API key must not be an obviously-placeholder value.
        # New developers often forget to replace the example value - this
        # catches that common mistake with a helpful message instead of a
        # confusing Gemini "invalid API key" error later.
        elif Config.GEMINI_API_KEY.strip() in ("", "your_api_key_here", "YOUR_API_KEY"):
            errors.append(
                "GEMINI_API_KEY looks like a placeholder value. "
                "Please replace it with your real Gemini API key."
            )

        # If we collected any errors, print them all at once (better UX than
        # failing on the first error, fixing it, then discovering a second
        # error on the next run) and exit with a non-zero status code.
        # Exit code 1 is the Unix convention for "the program failed".
        if errors:
            print("\n" + "=" * 60)
            print("CONFIGURATION ERROR")
            print("=" * 60)
            for err in errors:
                print(f"  - {err}")
            print("=" * 60 + "\n")
            sys.exit(1)

        # Ensure the logs directory exists before any logger tries to write
        # to it. exist_ok=True prevents an exception if the folder is
        # already there (idempotent operation).
        os.makedirs(Config.LOG_DIR, exist_ok=True)
