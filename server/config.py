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

    # The model name is read from an environment variable, with a sensible
    # default, so you can switch models (e.g. to try a newer/cheaper/more
    # powerful one) just by editing .env - no code changes or redeploys
    # needed. This is the same reasoning as GEMINI_API_KEY: keep things
    # that might change between environments OUT of hardcoded source code.
    MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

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
    # We default to 0.2 (rather than a more "creative" value like 0.7)
    # because this project's persona prioritizes accuracy and consistency
    # over variety - a lower temperature makes Gemini stick closer to the
    # most likely/well-supported answer instead of exploring alternatives.
    TEMPERATURE = float(os.environ.get("GEMINI_TEMPERATURE", 0.2))

    # max_output_tokens: hard ceiling on how long the model's response can be.
    # Tokens are roughly ~4 characters of English text each. We cap this to
    # avoid runaway costs and runaway response times.
    MAX_OUTPUT_TOKENS = int(os.environ.get("GEMINI_MAX_TOKENS", 2048))

    # Request timeout (in seconds) for how long we wait for Gemini to respond
    # before giving up. Without a timeout, a hung network call could freeze
    # our Flask worker thread forever - a serious production bug.
    GEMINI_TIMEOUT_SECONDS = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", 30))

    # system_instruction shapes the model's PERSONA/behavior across every
    # request - it's separate from the user's own prompt text. We read it
    # from an env var (with a sensible default below) so you can change
    # the assistant's personality/rules just by editing .env, no code
    # changes.
    #
    # WHY A MULTI-LINE DEFAULT STRING HERE?
    # This default enforces a strict "output contract": concise, accurate,
    # rejects small talk, self-verifies before answering, and always
    # includes exactly two examples. Encoding rules like this in the
    # system_instruction (rather than trying to filter/post-process
    # Gemini's output after the fact) is the standard way to control an
    # LLM's behavior - you're instructing the model itself, not patching
    # its output afterward.
    SYSTEM_INSTRUCTION = os.environ.get(
        "GEMINI_SYSTEM_INSTRUCTION",
        (
            "You are a precise technical assistant. Your response will be "
            "placed into a structured format with fields: is_question, "
            "answer, examples, confidence. Follow these rules for filling "
            "them in, with no exceptions:\n\n"
            "1. is_question - Set to false if the user's message is a "
            "greeting, small talk, thanks, or anything with no genuine "
            "technical question/task in it (e.g. 'hello', 'how are you', "
            "'thanks'). Set to true only for genuine technical/informational "
            "questions or tasks.\n\n"
            "2. answer - If is_question is false, put a short single "
            "sentence here asking the user to state their actual question - "
            "do not attempt to actually chat/engage with the small talk. "
            "If is_question is true, put your concise, accurate answer here. "
            "Before finalizing it, silently double-check it for factual and "
            "logical errors - never show that checking process, only the "
            "final verified answer. No filler, no pleasantries, no restating "
            "the question.\n\n"
            "3. examples - If is_question is false, this must be an empty "
            "list. If is_question is true, this must contain EXACTLY two "
            "concrete examples directly relevant to the specific question "
            "asked (e.g. two code snippets, two use cases, two before/after "
            "comparisons - whichever fits). Never vague or generic examples. "
            "IMPORTANT: if an example is code, it MUST use actual newline "
            "characters and proper indentation between lines/statements - "
            "never write multiple lines of code as one run-together line "
            "separated only by spaces.\n\n"
            "4. confidence - Set to 'high', 'medium', or 'low' based on how "
            "confident you are in 'answer' after double-checking it. Use "
            "'low' or 'medium' honestly rather than defaulting to 'high'."
        ),
    )

    # ------------------------------------------------------------------
    # LOGGING CONFIGURATION
    # ------------------------------------------------------------------

    LOG_DIR = os.environ.get("LOG_DIR", "logs")
    LOG_FILE = os.path.join(LOG_DIR, "server.log")

    # WHY CREATE THE LOGS FOLDER HERE, AT MODULE-IMPORT TIME?
    # utils.py sets up the logger (and opens LOG_FILE for writing) the
    # moment IT is imported - which happens as a side effect of
    # `from routes import api` at the top of app.py, BEFORE create_app()
    # ever calls Config.validate(). If we only created this folder inside
    # validate(), the logger would try to open a file inside a
    # directory that doesn't exist yet and crash with FileNotFoundError.
    # Creating it here, right when config.py itself is first imported,
    # guarantees the folder exists before ANY other file (including
    # utils.py) can possibly need it. exist_ok=True makes this safe to
    # run every time the app starts, even if the folder is already there.
    os.makedirs(LOG_DIR, exist_ok=True)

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

        # Note: the logs/ directory is already guaranteed to exist by the
        # os.makedirs() call above at class-definition time (module import),
        # so we don't need to repeat it here - see the comment above LOG_FILE.