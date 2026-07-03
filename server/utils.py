"""
utils.py
========

WHY THIS FILE EXISTS:
----------------------
Cross-cutting concerns - things that MANY files need but that don't belong
to any single "business logic" file - live here. In this project that means:
    1. Logging setup (used by app.py, routes.py, gemini_service.py)
    2. Small pure helper functions (e.g. validating a prompt string)

Keeping these separate from routes.py and gemini_service.py follows the
"Single Responsibility Principle": routes.py should only know about HTTP,
gemini_service.py should only know about talking to Gemini, and this file
handles the "plumbing" both of them share.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why use Python's built-in `logging` module instead of print()?"
  -> print() statements can't be turned off, don't have severity levels
     (INFO/WARNING/ERROR), can't easily be redirected to a file AND the
     console at once, and don't include timestamps automatically.
- "Why log to both a file and the console?"
  -> The console is useful while developing (immediate feedback). The file
     is useful for production debugging after the fact - you can grep it,
     ship it to a log aggregator, etc.
"""

import logging
import time
from functools import wraps

from config import Config


def setup_logger():
    """
    Configure and return a logger instance used across the whole server.

    WHY A FUNCTION INSTEAD OF CONFIGURING AT IMPORT TIME?
    Wrapping this in a function makes it explicit WHEN configuration
    happens (called once from app.py's startup code) rather than as a
    hidden side-effect of importing this module. This makes execution
    order easier to reason about.

    RETURNS:
        logging.Logger: A configured logger named "ai-assistant".
    """
    # getLogger(name) returns the SAME logger object every time it's called
    # with the same name, anywhere in the program (it's a registry lookup).
    # This means app.py, routes.py, and gemini_service.py can all call
    # logging.getLogger("ai-assistant") and get the exact same configured
    # logger, without needing to pass a logger object around manually.
    logger = logging.getLogger("ai-assistant")
    logger.setLevel(logging.INFO)

    # Guard against adding duplicate handlers. Flask's debug/reloader mode
    # re-imports modules, which could otherwise cause this setup function
    # to run twice and attach two copies of every handler (duplicate logs).
    if logger.handlers:
        return logger

    # A "Formatter" defines the exact text layout of each log line.
    # %(asctime)s   -> human readable timestamp
    # %(levelname)s -> INFO / WARNING / ERROR / etc.
    # %(name)s      -> logger name ("ai-assistant")
    # %(message)s   -> the actual message we passed to logger.info(...)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # FileHandler writes every log line to disk, so we have a persistent
    # record even after the terminal is closed - essential for debugging
    # production incidents that happened hours or days ago.
    file_handler = logging.FileHandler(Config.LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)

    # StreamHandler (with no arguments) defaults to writing to sys.stderr,
    # which is what shows log output directly in your terminal while the
    # Flask dev server is running - immediate feedback during development.
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # A logger can have multiple "handlers" - each handler decides WHERE
    # a log record ends up. Here we attach both, so every log call writes
    # to BOTH destinations simultaneously.
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# Create the logger once, at import time, so every other file can simply do:
#     from utils import logger
# and immediately start calling logger.info(...), logger.error(...), etc.
logger = setup_logger()


def validate_prompt(data):
    """
    Validate the incoming JSON body for the POST /prompt endpoint.

    WHY A SEPARATE FUNCTION INSTEAD OF INLINE CHECKS IN routes.py?
    1. Testability: we can unit-test validate_prompt() in isolation,
       without spinning up a Flask test client.
    2. Reusability: if we ever add a second endpoint that also accepts a
       prompt (e.g. a streaming endpoint), we reuse this exact logic.
    3. Readability: routes.py stays focused on HTTP concerns (status
       codes, JSON responses) rather than being cluttered with string
       validation logic.

    ARGS:
        data: The parsed JSON body (a dict), or None if parsing failed.

    RETURNS:
        tuple (is_valid: bool, error_message: str or None, prompt: str or None)
        We return a tuple instead of raising an exception because "invalid
        input" is an EXPECTED, routine outcome here (not an exceptional
        one) - exceptions in Python are best reserved for truly unexpected
        situations, per the language's own style guidance.
    """
    # Case 1: request body wasn't valid JSON at all, or was empty.
    # This happens if request.get_json(silent=True) returned None because
    # the client sent malformed JSON or no body.
    if data is None:
        return False, "Request body must be valid JSON.", None

    # Case 2: JSON was valid but didn't include the "prompt" key at all.
    # We use `not in` on the dict rather than data.get("prompt") is None
    # so that we can distinguish "key missing" from "key present but None"
    # with a clearer error message for the user in each case.
    if "prompt" not in data:
        return False, "Missing required field: 'prompt'.", None

    prompt = data["prompt"]

    # Case 3: "prompt" key exists but isn't a string (e.g. a number, list).
    # We check this explicitly because calling .strip() on a non-string
    # would raise an AttributeError and crash the request handler.
    if not isinstance(prompt, str):
        return False, "Field 'prompt' must be a string.", None

    # Case 4: prompt is present but empty, or only whitespace ("   ").
    # .strip() removes leading/trailing whitespace; if nothing is left,
    # the prompt is effectively empty and Gemini would just error out or
    # waste an API call on nothing.
    stripped = prompt.strip()
    if stripped == "":
        return False, "Field 'prompt' cannot be empty.", None

    # All checks passed - return the CLEANED (stripped) prompt so callers
    # don't have to worry about stray leading/trailing whitespace later.
    return True, None, stripped


def timed(func):
    """
    A decorator that measures and logs how long a function takes to run.

    WHY A DECORATOR INSTEAD OF MANUALLY TIMING INSIDE EACH FUNCTION?
    Decorators let us add "cross-cutting" behavior (timing, logging,
    auth checks, etc.) to a function WITHOUT modifying that function's
    own code - separating "what the function does" from "how we monitor
    it". This is the Decorator design pattern, native to Python via the
    `@decorator_name` syntax.

    HOW IT WORKS (for beginners):
    `@timed` above a function definition is syntactic sugar for:
        my_function = timed(my_function)
    So `timed` receives the ORIGINAL function as `func`, and returns a
    NEW function (`wrapper`) that Python will call instead from now on.
    The wrapper calls the original function internally, timing it.
    """

    @wraps(func)  # preserves func.__name__/__doc__ for debugging/introspection
    def wrapper(*args, **kwargs):
        # time.perf_counter() is preferred over time.time() for measuring
        # durations because it uses the highest-resolution clock available
        # and is monotonic (never jumps backward due to system clock sync).
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start

        logger.info(f"{func.__name__} completed in {elapsed:.3f}s")
        return result

    return wrapper
