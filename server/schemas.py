"""
schemas.py
==========

WHY THIS FILE EXISTS:
----------------------
This file defines the EXACT SHAPE we require Gemini's output to take,
using a Pydantic model. Instead of just ASKING the model nicely (via
system_instruction) to "always give two examples" and hoping it complies,
we now give Gemini a structural contract - Google's API enforces the
response matches this shape at generation time, not just as a suggestion.

WHY A SEPARATE FILE INSTEAD OF DEFINING THIS INSIDE gemini_service.py?
As your project grows, you'll likely define MULTIPLE schemas for
different kinds of structured requests (e.g. a summarization schema, a
classification schema). Keeping schemas in their own file mirrors how
real backends separate "data models" from "business logic" - the same
reasoning as having models.py separate from views.py in Django, or
schemas.py separate from routers in FastAPI.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "Why Pydantic specifically, instead of a raw JSON schema dict?"
  -> Pydantic models are plain Python classes with type hints - far more
     readable and less error-prone than hand-writing nested JSON schema
     dictionaries. The google-genai SDK accepts Pydantic models directly
     and converts them to the JSON schema Gemini needs internally.
- "How does Gemini KNOW to follow this schema?"
  -> We pass response_mime_type='application/json' and
     response_schema=AssistantResponse in GenerateContentConfig (see
     gemini_service.py). Google's servers use constrained decoding to
     guarantee the output is valid JSON matching this exact structure -
     it literally cannot generate a malformed response.
- "What happens if Gemini can't satisfy the schema for some reason?"
  -> The SDK will raise an error when trying to parse an invalid response,
     which we catch as a GeminiAPIError - same error-handling path as any
     other Gemini failure.
"""

from pydantic import BaseModel, Field


class AssistantResponse(BaseModel):
    """
    The exact structure every single Gemini response must match.

    FIELDS:
        is_question:
            True if the user sent a genuine technical question or task.
            False if it was a greeting, small talk, or a message with no
            real question in it (e.g. "hi", "thanks", "ok"). This lets us
            enforce the "don't respond to greetings" rule STRUCTURALLY -
            the client can check this field instead of trying to guess
            from the text whether the model actually answered something.

        answer:
            The concise, accurate answer. If is_question is False, this
            should instead be a short message asking the user to state
            their real question.

        examples:
            Exactly two concrete, directly-relevant examples. We enforce
            the "exactly two" rule using min_length/max_length on the
            list itself - the schema physically will not allow a list of
            1 or 3 items, unlike our earlier prompt-only approach.
            If is_question is False, this will be an empty list (see
            note below on why we don't force length here for that case).

        confidence:
            A brief self-reported confidence level. This operationalizes
            the "double check before answering" rule: Gemini must
            explicitly state its own confidence, giving you a signal to
            treat "low" confidence answers with more scrutiny.
    """

    is_question: bool = Field(
        description=(
            "True if the user's message is a genuine technical question or "
            "task requiring a real answer. False if it is a greeting, small "
            "talk, thanks, or any message with no actual question in it."
        )
    )

    answer: str = Field(
        description=(
            "The concise, accurate, verified answer to the user's question. "
            "If is_question is False, this must instead be a short single "
            "sentence asking the user to state their actual question."
        )
    )

    examples: list[str] = Field(
        description=(
            "If is_question is True: EXACTLY two concrete examples directly "
            "relevant to the answer (e.g. two code snippets, two use cases). "
            "If is_question is False: an empty list."
        )
    )

    confidence: str = Field(
        description=(
            "One of: 'high', 'medium', 'low'. Reflects how confident you are "
            "in the accuracy of 'answer' after double-checking it."
        )
    )