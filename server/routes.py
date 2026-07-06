"""
routes.py
=========

WHY THIS FILE EXISTS:
----------------------
This file defines the "HTTP layer" - the part of the app that speaks the
language of the web: HTTP methods (GET/POST), status codes (200/400/500),
URL paths (/prompt, /health), and JSON bodies.

We use a Flask "Blueprint" instead of registering routes directly on the
`app` object. A Blueprint is a self-contained collection of routes that can
be defined in one file and "plugged into" the main Flask app elsewhere
(in app.py). This keeps app.py small (just wiring/startup) and keeps all
URL-handling logic together in one place - a common Flask project pattern
once your app grows beyond a couple of routes.

DESIGN PATTERN USED:
This is essentially the "Controller" in an MVC-like split:
    - routes.py         = Controller (handles HTTP in/out)
    - gemini_service.py = Model/Service (business logic)
    - (no View - we return raw JSON, since this is an API not a webpage)

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why validate the request in utils.py instead of directly in the route?"
  -> Separation of concerns - keeps this file focused on translating
     between "HTTP request/response" and "plain Python function calls".
- "Why does every route return a tuple like (jsonify(...), 200)?"
  -> Flask view functions can return (body, status_code). If you omit the
     status code, Flask defaults to 200. Being explicit makes the intent
     of every branch obvious to a reader.
- "What HTTP status codes did you choose and why?"
  -> 200 OK: success.
     400 Bad Request: the CLIENT sent something wrong (missing/empty
       prompt, invalid JSON) - the server did nothing wrong.
     401 Unauthorized: our own Gemini API key is invalid (server misconfig,
       but semantically closest to 401/502 - we chose 401 to be transparent
       that it's an auth problem, logged clearly server-side).
     504 Gateway Timeout: Gemini (an upstream dependency) took too long.
     502 Bad Gateway: Gemini (upstream) returned some other failure.
     500 Internal Server Error: anything unexpected/unhandled on our side.
"""

from flask import Blueprint, jsonify, request

from config import Config
from gemini_service import (
    generate_response,
    GeminiAuthError,
    GeminiTimeoutError,
    GeminiAPIError,
)
from utils import logger, validate_prompt, timed

# A Blueprint groups related routes together. "api" is just the internal
# name Flask uses to refer to this group (shows up in error messages/URL
# building) - it is not part of the actual URL path.
api = Blueprint("api", __name__)


@api.route("/", methods=["GET"])
def index():
    """
    GET /

    WHY THIS ROUTE EXISTS:
    A friendly root endpoint so anyone (including you, testing in a
    browser) who hits the base URL gets a helpful description instead of
    Flask's default 404 page. This is a common convention for API roots -
    it acts as minimal, human-readable "documentation".
    """
    return (
        jsonify(
            {
                "service": "AI Assistant Backend",
                "status": "running",
                # We report the ACTUAL model currently configured (read from
                # Config, which itself reads GEMINI_MODEL from .env) rather
                # than a hardcoded string, so any client asking this
                # endpoint always sees the truth - even if the model is
                # changed via .env without anyone updating client code.
                "model": Config.MODEL_NAME,
                "endpoints": {
                    "GET /": "This message.",
                    "GET /health": "Health check endpoint.",
                    "POST /prompt": "Send {'prompt': 'your text'} to get an AI response.",
                },
            }
        ),
        200,
    )


@api.route("/health", methods=["GET"])
def health():
    """
    GET /health

    WHY THIS ROUTE EXISTS:
    "Health check" endpoints are a standard production pattern. Load
    balancers, container orchestrators (like Kubernetes), and uptime
    monitors periodically call this endpoint to verify the service is
    alive WITHOUT the cost/risk of triggering a real AI request each time.
    It should be cheap, fast, and never depend on external services being
    up (that's what makes it useful for detecting "is FLASK itself okay").
    """
    return jsonify({"status": "healthy"}), 200


@api.route("/prompt", methods=["POST"])
@timed  # logs how long the whole request/response cycle for this route took
def prompt():
    """
    POST /prompt

    Expected request body (JSON):
        { "prompt": "Hello, Gemini!" }

    Success response (200) - structured output:
        {
            "is_question": true,
            "answer": "A palindrome check compares a string to its reverse.",
            "examples": ["s = 'racecar'; s == s[::-1]  # True", "s = 'hello'; s == s[::-1]  # False"],
            "confidence": "high",
            "usage": {"prompt_tokens": 12, "response_tokens": 45, "total_tokens": 57}
        }
        If the user's message wasn't a real question (e.g. a greeting),
        "is_question" is false, "answer" holds a short clarification
        request, and "examples" is an empty list.

    Error responses:
        400 - malformed/missing/empty prompt
        401 - Gemini API key invalid
        502 - Gemini API returned an error
        504 - Gemini API timed out
        500 - any other unexpected server-side failure
    """
    # request.get_json(silent=True) attempts to parse the request body as
    # JSON. silent=True means: if parsing fails (e.g. malformed JSON, or
    # wrong Content-Type header), return None INSTEAD OF raising an
    # exception - we want to handle that failure ourselves with a clean
    # 400 response, not let Flask's default error page take over.
    data = request.get_json(silent=True)

    # Log the incoming request BEFORE we do anything else with it. This
    # gives us a complete audit trail even if validation or Gemini itself
    # fails a moment later.
    logger.info(f"Incoming POST /prompt request. Raw body keys: "
                f"{list(data.keys()) if isinstance(data, dict) else 'N/A'}")

    # Delegate validation to utils.validate_prompt() (see utils.py for the
    # full reasoning on why this lives in its own function).
    is_valid, error_message, clean_prompt = validate_prompt(data)

    if not is_valid:
        # We WARN (not error) here because an invalid request from a
        # client is an expected, routine occurrence - not a bug in OUR
        # code. Reserving logger.error for problems on OUR side keeps the
        # log file's severity levels meaningful.
        logger.warning(f"Rejected invalid /prompt request: {error_message}")
        return jsonify({"error": error_message}), 400

    logger.info(f"Prompt validated. Length={len(clean_prompt)} chars.")

    try:
        # Call into the service layer. This is the ONLY line in this
        # entire file that "knows" an AI call is about to happen - routes.py
        # doesn't know or care HOW generate_response() talks to Gemini.
        # generate_response now returns (result, usage):
        #   result -> dict matching schemas.AssistantResponse:
        #             {"is_question", "answer", "examples", "confidence"}
        #   usage  -> dict of token counts.
        result, usage = generate_response(clean_prompt)

        logger.info(
            f"Token usage for this request: "
            f"prompt={usage['prompt_tokens']}, "
            f"response={usage['response_tokens']}, "
            f"total={usage['total_tokens']}"
        )

        # We return the structured fields directly (rather than flattening
        # them into a single "response" string) so the client can make
        # real decisions based on them - e.g. checking is_question before
        # deciding whether to render examples at all, instead of trying to
        # detect that from prose text.
        return (
            jsonify(
                {
                    "is_question": result["is_question"],
                    "answer": result["answer"],
                    "examples": result["examples"],
                    "confidence": result["confidence"],
                    "usage": usage,
                }
            ),
            200,
        )

    # We catch our custom exception TYPES (defined in gemini_service.py)
    # individually, in order from MOST specific to LEAST specific, so each
    # failure mode maps to the most semantically correct HTTP status code.

    except GeminiAuthError as e:
        logger.error(f"Gemini auth error: {e}")
        return (
            jsonify(
                {
                    "error": "Server configuration error: invalid Gemini API key.",
                    "detail": str(e),
                }
            ),
            401,
        )

    except GeminiTimeoutError as e:
        logger.error(f"Gemini timeout error: {e}")
        return (
            jsonify({"error": "The AI service took too long to respond.", "detail": str(e)}),
            504,  # Gateway Timeout - correct code when an UPSTREAM dependency times out
        )

    except GeminiAPIError as e:
        logger.error(f"Gemini API error: {e}")
        return (
            jsonify({"error": "The AI service returned an error.", "detail": str(e)}),
            502,  # Bad Gateway - correct code when an UPSTREAM dependency fails
        )

    except Exception as e:
        # Final safety net for this route specifically. Even though
        # gemini_service.py already has its own safety net, defense in
        # depth means we ALSO guard here in case something unrelated to
        # Gemini goes wrong (e.g. a bug in jsonify serialization).
        logger.error(f"Unexpected error in /prompt route: {e}")
        return jsonify({"error": "An unexpected server error occurred."}), 500


@api.errorhandler(404)
def not_found(e):
    """
    Custom handler for requests to URLs that don't exist.

    WHY OVERRIDE FLASK'S DEFAULT 404?
    Flask's default 404 page is HTML, which is awkward for an API whose
    clients expect JSON. Returning JSON consistently (even for errors)
    means client code never has to special-case "is this response HTML or
    JSON?" - it can always safely call response.json().
    """
    return jsonify({"error": "Endpoint not found. See GET / for available endpoints."}), 404


@api.errorhandler(405)
def method_not_allowed(e):
    """Custom JSON handler for wrong HTTP methods (e.g. GET on /prompt)."""
    return jsonify({"error": "Method not allowed on this endpoint."}), 405