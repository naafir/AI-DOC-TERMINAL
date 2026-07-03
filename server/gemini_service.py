"""
gemini_service.py
==================

WHY THIS FILE EXISTS:
----------------------
This file is the ONLY place in the entire project that is allowed to know
about the Gemini SDK (`google-genai`). routes.py never imports `google.genai`
directly - it calls functions in THIS file instead.

This is the "Service Layer" pattern (very common in production backends):
    - routes.py   = "HTTP layer"    (knows about Flask, status codes, JSON)
    - gemini_service.py = "Service layer" (knows about Gemini, business logic)

WHY DOES THIS SEPARATION MATTER?
If Google changes their SDK, or you swap Gemini for OpenAI/Claude/etc, you
ONLY need to change this one file. routes.py doesn't need to change at all,
because it only ever calls `generate_response(prompt)` and gets back either
a string or a raised exception - it doesn't care HOW that happens internally.
This is called "encapsulation" - hiding implementation details behind a
stable interface.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why create the genai Client once at module level instead of per-request?"
  -> Creating a client is relatively cheap here, but reusing one client
     object across requests avoids redundant setup and mirrors how you'd
     manage a database connection pool - initialize once, reuse many times.
- "How do you handle Gemini being slow or down?"
  -> We wrap the call in a try/except that catches timeout and generic
     exceptions separately, converting them into a custom exception type
     the HTTP layer knows how to translate into a proper status code.
- "What's the difference between an SDK exception and an HTTP exception?"
  -> The SDK raises Python exceptions (e.g. google.genai.errors.APIError).
     Our job is to CATCH those low-level exceptions and re-raise them as
     our OWN app-specific exceptions (GeminiServiceError subtypes), so the
     HTTP layer only ever needs to know about a handful of app-specific
     error types instead of every possible SDK exception.
"""

import time

# The official Google GenAI Python SDK. `genai.Client` is the main entry
# point for talking to the Gemini API - it handles auth, HTTP transport,
# and request/response serialization for us.
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from config import Config
from utils import logger


# ----------------------------------------------------------------------
# CUSTOM EXCEPTION HIERARCHY
# ----------------------------------------------------------------------
# WHY DEFINE OUR OWN EXCEPTIONS?
# The Gemini SDK can raise MANY different low-level exception types
# (network errors, auth errors, rate limit errors, etc). If routes.py had
# to know about every single one, it would be tightly coupled to the SDK's
# internals. Instead, we define a small, STABLE set of app-specific
# exceptions. routes.py only needs to know about these three.
# This is the same idea as a "translation layer" between two systems.

class GeminiServiceError(Exception):
    """Base class for all errors raised by this service module.

    WHY A BASE CLASS?
    It lets routes.py catch ALL Gemini-related errors with a single
    `except GeminiServiceError:` if it wants to, OR catch specific
    subclasses individually for more precise handling - both work because
    of Python's exception inheritance rules (a subclass IS-A instance of
    its parent class too).
    """
    pass


class GeminiAuthError(GeminiServiceError):
    """Raised when the API key is invalid or unauthorized (HTTP 401/403)."""
    pass


class GeminiTimeoutError(GeminiServiceError):
    """Raised when Gemini does not respond within the configured timeout."""
    pass


class GeminiAPIError(GeminiServiceError):
    """Raised for any other Gemini API failure (rate limits, 5xx, etc)."""
    pass


# ----------------------------------------------------------------------
# CLIENT INITIALIZATION
# ----------------------------------------------------------------------

# We create the genai.Client ONCE, at module import time (not inside a
# function), so it is created exactly once when gemini_service.py is first
# imported by app.py, and then REUSED for every single request afterward.
#
# Passing api_key=Config.GEMINI_API_KEY explicitly (rather than relying on
# the SDK's default environment variable lookup) makes the dependency
# EXPLICIT and keeps all config reads funneled through config.py - our
# single source of truth.
_client = genai.Client(api_key=Config.GEMINI_API_KEY)


def generate_response(prompt: str) -> str:
    """
    Send a prompt to the Gemini model and return its text response.

    This is the ONE function routes.py calls. Everything about HOW we talk
    to Gemini (which model, what temperature, error translation) is hidden
    inside this function - that's the whole point of a service layer.

    ARGS:
        prompt (str): The user's already-validated, non-empty prompt text.

    RETURNS:
        str: The model's generated text response.

    RAISES:
        GeminiAuthError:    invalid/missing API key.
        GeminiTimeoutError: Gemini took too long to respond.
        GeminiAPIError:     any other Gemini-side failure.
    """
    start_time = time.perf_counter()

    try:
        # types.GenerateContentConfig bundles all the "how should the
        # model behave" parameters into a single typed object, instead of
        # passing a dozen loose keyword arguments. Explained parameter by
        # parameter below:
        generation_config = types.GenerateContentConfig(
            # temperature: randomness of output. 0 = deterministic/focused,
            # higher = more varied/creative. We read this from Config so
            # it's tunable via environment variable without a code change.
            temperature=Config.TEMPERATURE,

            # max_output_tokens: hard cap on response length (in tokens,
            # roughly ~4 characters each for English). Protects against
            # unexpectedly huge (slow, expensive) responses.
            max_output_tokens=Config.MAX_OUTPUT_TOKENS,

            # system_instruction: a persistent instruction that shapes the
            # model's behavior/persona across the whole conversation turn,
            # separate from the user's own prompt text. We use it here to
            # nudge the model toward concise, helpful answers, similar to
            # a "system prompt" you may have heard of in chat APIs.
            system_instruction=(
                "You are a helpful, concise AI assistant running inside a "
                "learning project. Answer clearly and directly."
            ),
        )

        # client.models.generate_content() is the core SDK call that
        # actually sends an HTTPS request to Google's servers.
        #   - model: which Gemini model variant to use (hardcoded per spec).
        #   - contents: the actual prompt text. The SDK accepts a plain
        #     string here for single-turn requests (it wraps it into the
        #     proper "Content" structure internally).
        #   - config: the GenerateContentConfig object built above.
        response = _client.models.generate_content(
            model=Config.MODEL_NAME,
            contents=prompt,
            config=generation_config,
        )

        elapsed = time.perf_counter() - start_time

        # response.text is a convenience property the SDK provides that
        # extracts and concatenates the plain text out of the (potentially
        # multi-part) response structure, so we don't have to manually
        # walk response.candidates[0].content.parts ourselves.
        text = response.text

        # Defensive check: Gemini can, in rare cases (e.g. safety filters
        # blocking all candidates), return a response with no usable text.
        # We treat that as an API error rather than silently returning None
        # to the client, so the failure is visible and logged.
        if not text:
            raise GeminiAPIError(
                "Gemini returned an empty response "
                "(the prompt may have been blocked by safety filters)."
            )

        logger.info(
            f"Gemini call succeeded in {elapsed:.3f}s "
            f"(prompt_len={len(prompt)}, response_len={len(text)})"
        )
        return text

    # ------------------------------------------------------------------
    # ERROR TRANSLATION
    # ------------------------------------------------------------------
    # We catch SDK-specific exceptions here and re-raise them as OUR
    # exception types, so routes.py never has to import or know about
    # `google.genai.errors` directly.

    except genai_errors.ClientError as e:
        # ClientError from the SDK generally corresponds to 4xx-style
        # problems - most commonly an invalid/unauthorized API key.
        # We inspect the status code to give a more specific error type.
        elapsed = time.perf_counter() - start_time
        logger.error(f"Gemini auth/client error after {elapsed:.3f}s: {e}")

        status = getattr(e, "code", None)
        if status in (401, 403):
            raise GeminiAuthError(
                "Gemini API rejected the request - the API key is invalid, "
                "expired, or lacks permission."
            ) from e
        raise GeminiAPIError(f"Gemini rejected the request: {e}") from e

    except genai_errors.ServerError as e:
        # ServerError corresponds to 5xx-style problems on Google's side -
        # not something the client did wrong, but still a failure we must
        # surface (as a 502/503-ish response) rather than crash on.
        elapsed = time.perf_counter() - start_time
        logger.error(f"Gemini server error after {elapsed:.3f}s: {e}")
        raise GeminiAPIError(f"Gemini's servers returned an error: {e}") from e

    except TimeoutError as e:
        # A plain TimeoutError can bubble up from the underlying HTTP
        # transport if the request exceeds configured timeouts.
        elapsed = time.perf_counter() - start_time
        logger.error(f"Gemini call timed out after {elapsed:.3f}s")
        raise GeminiTimeoutError(
            f"Gemini did not respond within {Config.GEMINI_TIMEOUT_SECONDS}s."
        ) from e

    except GeminiServiceError:
        # Re-raise our OWN exceptions (like the "empty response" one above)
        # unchanged - we don't want the generic `except Exception` below to
        # accidentally re-wrap an already-well-formed error.
        raise

    except Exception as e:
        # Final safety net: ANY other unexpected exception (network issues,
        # SDK bugs, JSON parsing issues inside the SDK, etc.) gets caught
        # here so a single bad request can NEVER crash the whole Flask
        # server process - it's converted into a clean, loggable error.
        elapsed = time.perf_counter() - start_time
        logger.error(f"Unexpected Gemini error after {elapsed:.3f}s: {e}")
        raise GeminiAPIError(f"Unexpected error calling Gemini: {e}") from e
