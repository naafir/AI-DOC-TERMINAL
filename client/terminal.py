"""
terminal.py
===========

WHY THIS FILE EXISTS:
----------------------
This is Application 2: the Terminal Client. Its ONLY job is to be a
pretty, user-friendly front-end that talks to our Flask backend over
plain HTTP - exactly like a web browser talks to a web server, or like
a mobile app talks to a REST API.

*** THIS FILE NEVER IMPORTS google-genai. ***
That is the single most important architectural rule of this project.
If you search this file for the word "genai", you will find nothing.
All AI logic lives on the SERVER (server/gemini_service.py). This
terminal only knows how to:
    1. Build an HTTP request (a Python dict -> JSON).
    2. Send it with `requests.post()`.
    3. Parse the HTTP response (JSON -> a Python dict).
    4. Display it nicely.

This mirrors EXACTLY how a real production frontend (web, mobile, CLI)
would talk to a real production backend - the backend hides the AI
provider, the API key, and the business logic entirely.

DESIGN PATTERN USED:
This is a lightweight "Client" in the classic client-server architecture.
The `APIClient` class below encapsulates all HTTP communication details
(base URL, timeouts, error translation) so the rest of the code just calls
plain-looking methods like `api_client.send_prompt(text)`.

WHAT YOUR MENTOR MIGHT ASK:
-----------------------------
- "How would this code change if we swapped Flask for FastAPI?"
  -> It wouldn't need to change AT ALL - the client only depends on the
     HTTP contract (URL, JSON shape, status codes), not on what web
     framework the server happens to use. That's the whole point of
     REST APIs: they decouple client and server implementations.
- "What happens if the server is not running?"
  -> requests.exceptions.ConnectionError is raised, which we catch and
     turn into a friendly message instead of a scary traceback.
- "Why store conversation history locally in the client at all, if the
   server doesn't use it?"
  -> This is a STATELESS backend design (each POST /prompt request is
     handled independently, with no memory of previous messages). The
     client keeps a LOCAL log purely for the `history` command and
     timestamps - it is not sent back to the server. In a more advanced
     version, you could send prior turns along with each request to give
     Gemini conversation context - see README's "Future Improvements".
"""

import sys
import time
from datetime import datetime

import requests
from colorama import init as colorama_init, Fore, Style
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.align import Align
from rich.spinner import Spinner
from rich.live import Live
from rich.syntax import Syntax

# colorama.init() patches stdout so ANSI color codes (used internally by
# both colorama's Fore/Style AND by rich) render correctly on Windows
# terminals too, not just macOS/Linux. Safe to call even on platforms that
# don't need it (it becomes a harmless no-op there).
colorama_init(autoreset=True)

# rich.Console is the main object used to print styled/formatted output.
# We create ONE shared instance and reuse it everywhere, rather than
# creating new Console() objects ad-hoc - this keeps output consistent
# (rich tracks terminal width, color support, etc. per Console instance).
console = Console()


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------

# The base URL of our Flask backend. In a more advanced version this could
# be read from an environment variable or a config file, but hardcoding it
# here keeps the client dead simple to run for a learning project.
SERVER_URL = "http://127.0.0.1:5000"

# How long (in seconds) the client will wait for the server to respond
# before giving up. This should be slightly LONGER than the server's own
# Gemini timeout (30s by default), so the server has a chance to return
# its own clean timeout error before requests.post() gives up first.
REQUEST_TIMEOUT_SECONDS = 35


class APIClient:
    """
    Encapsulates all HTTP communication with the Flask backend.

    WHY A CLASS INSTEAD OF LOOSE FUNCTIONS?
    Bundling the base_url and a `requests.Session` together as instance
    state means every method automatically shares the same connection
    pool (via Session) and the same server address, without needing to
    pass `base_url` as an argument to every single function call.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url

        # requests.Session() reuses the underlying TCP connection across
        # multiple requests (HTTP keep-alive), which is faster than calling
        # the module-level requests.post()/get() functions repeatedly,
        # each of which opens a brand new connection.
        self.session = requests.Session()

    def check_health(self) -> bool:
        """
        Calls GET /health to verify the server is reachable before we let
        the user start chatting - avoids a confusing failure on their
        very first message.
        """
        try:
            response = self.session.get(
                f"{self.base_url}/health", timeout=5
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            # Any network-level failure (connection refused, DNS failure,
            # timeout, etc.) means the server isn't reachable.
            return False

    def get_server_info(self):
        """
        Calls GET / to fetch metadata about the server - specifically,
        WHICH Gemini model it's actually configured to use right now.

        WHY ASK THE SERVER INSTEAD OF HARDCODING THE MODEL NAME HERE?
        The model is configurable server-side via the GEMINI_MODEL
        environment variable (see server/config.py). If the client
        hardcoded a model name in its banner text, that text could easily
        go stale/wrong the moment someone changes .env on the server
        without also editing client code - two sources of truth drifting
        apart. Asking the server directly means the client ALWAYS shows
        the real, currently-active model, with zero risk of it going
        out of sync.

        RETURNS:
            str or None: the model name, or None if it couldn't be fetched
            (e.g. server unreachable, or an older server version without
            this field).
        """
        try:
            response = self.session.get(f"{self.base_url}/", timeout=5)
            if response.ok:
                return response.json().get("model")
        except requests.exceptions.RequestException:
            pass
        return None

    def send_prompt(self, prompt_text: str):
        """
        Sends the user's prompt to POST /prompt and returns the parsed
        result.

        RETURNS:
            tuple (success: bool, result: dict, usage: dict or None)
            On success, `result` is a dict matching the server's
            structured output shape:
                {"is_question": bool, "answer": str,
                 "examples": list[str], "confidence": str}
            `usage` is a dict of token counts ({"prompt_tokens",
            "response_tokens", "total_tokens"}).
            On failure, `result` is instead {"error": "human readable
            message"} and `usage` is None - keeping BOTH branches as
            dicts (rather than a string on one branch and a dict on the
            other) means calling code only ever has to handle one shape.

        We return a tuple (rather than raising) because "the server
        returned an error" is an EXPECTED possible outcome of a network
        call, not a bug in the client - the caller (main chat loop) always
        needs to handle both cases gracefully, and a tuple makes that
        contract explicit at the call site.
        """
        # This is THE critical line of the whole client. We build a plain
        # Python dict and pass it as `json=...` - the `requests` library
        # automatically:
        #   1. Serializes the dict to a JSON string.
        #   2. Sets the "Content-Type: application/json" header for us.
        # This is the HTTP POST request leaving our terminal and traveling
        # to the Flask server.
        try:
            response = self.session.post(
                f"{self.base_url}/prompt",
                json={"prompt": prompt_text},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ConnectTimeout:
            return False, {"error": "Connection to the server timed out. Is it running?"}, None
        except requests.exceptions.ConnectionError:
            return False, {"error": (
                f"Could not connect to the server at {self.base_url}. "
                "Make sure the Flask server is running (see server/app.py)."
            )}, None
        except requests.exceptions.ReadTimeout:
            return False, {"error": (
                "The server took too long to respond (Gemini may be slow "
                "or the network is unstable)."
            )}, None
        except requests.exceptions.RequestException as e:
            # Catch-all for any other requests-library-level failure we
            # didn't anticipate individually above.
            return False, {"error": f"Network error: {e}"}, None

        # At this point we successfully got SOME HTTP response back - now
        # we need to parse its JSON body and check its status code.
        try:
            body = response.json()
        except ValueError:
            # response.json() raises ValueError if the body isn't valid
            # JSON at all - e.g. the server crashed and returned raw HTML.
            return False, {"error": (
                f"Server returned an unreadable response "
                f"(HTTP {response.status_code})."
            )}, None

        # HTTP status codes in the 200-299 range indicate success by
        # convention. `response.ok` is a requests-library shortcut for
        # exactly that check.
        if response.ok:
            # On success, our server's contract guarantees these keys
            # (see routes.py) - we pull them out explicitly rather than
            # just returning `body` as-is, so this is the ONE place that
            # documents exactly what fields the client relies on.
            result = {
                "is_question": body.get("is_question", True),
                "answer": body.get("answer", ""),
                "examples": body.get("examples", []),
                "confidence": body.get("confidence", "unknown"),
            }
            return True, result, body.get("usage")
        else:
            # On failure, our server's contract guarantees an "error" key
            # (see routes.py). We fall back to a generic message just in
            # case the server is unreachable in some unexpected way that
            # still returns valid-but-unexpected JSON.
            error_msg = body.get("error", "Unknown server error.")
            detail = body.get("detail")
            if detail:
                error_msg = f"{error_msg} ({detail})"
            return False, {"error": f"[HTTP {response.status_code}] {error_msg}"}, None


# A single shared APIClient instance for the whole program - see the
# reasoning above about why Session reuse matters.
api_client = APIClient(SERVER_URL)

# Local, in-memory conversation history. Each entry is a dict:
#   {"role": "user"/"assistant", "text": "...", "timestamp": "..."}
# WHY A MODULE-LEVEL LIST?
# For a small single-user CLI script, a simple global list is the
# simplest possible way to accumulate state across loop iterations
# without the overhead of a class just to hold one list. In a larger
# app, you'd likely wrap this in a class - see README's future ideas.
conversation_history = []

# Running total of tokens consumed THIS SESSION, across every prompt sent.
# WHY TRACK THIS IN THE CLIENT AT ALL, IF THE SERVER ALREADY LOGS IT?
# The server's log file (server/logs/server.log) is the authoritative,
# permanent record - but a developer sitting at the terminal usually wants
# an at-a-glance running total WITHOUT tailing a log file in another
# window. This is purely a convenience running counter, reset every time
# you restart terminal.py.
session_token_total = 0


# ----------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------

def print_banner(model_name: str = None):
    """
    Displays a colorful startup banner using rich's Panel component.

    ARGS:
        model_name: the ACTUAL model the server reports using (fetched via
            GET /), so this text is never out of sync with reality. Falls
            back to a generic label if we don't have it yet (e.g. the
            server info call hasn't happened, or the server is old).
    """
    display_model = model_name or "unknown - checking connection..."

    banner_text = Text()
    banner_text.append("  AI ASSISTANT — Terminal Client\n", style="bold cyan")
    banner_text.append(f"  Powered by Flask + Gemini ({display_model})\n", style="dim")
    banner_text.append(f"  Connected to: {SERVER_URL}", style="dim italic")

    # Panel draws a bordered box around content - a nice visual anchor for
    # the very first thing a user sees when the program starts.
    console.print(
        Panel(
            Align.center(banner_text),
            border_style="cyan",
            title="[bold white]Welcome[/bold white]",
            subtitle="[dim]type 'help' for commands[/dim]",
        )
    )
    console.print()


def print_help():
    """Displays the list of available slash-style commands."""
    help_text = (
        "[bold]Available commands:[/bold]\n"
        "  [cyan]help[/cyan]     Show this help message\n"
        "  [cyan]clear[/cyan]    Clear the terminal screen\n"
        "  [cyan]history[/cyan]  Show this session's conversation history\n"
        "  [cyan]exit[/cyan]     Leave the chat (also: quit)\n"
        "  [cyan]quit[/cyan]     Same as exit\n\n"
        "Anything else you type is sent to the AI as a prompt."
    )
    console.print(Panel(help_text, border_style="blue", title="Help"))


def print_history():
    """Prints every message exchanged so far in this session, with timestamps."""
    if not conversation_history:
        console.print("[dim]No messages yet this session.[/dim]")
        return

    for entry in conversation_history:
        timestamp = entry["timestamp"]
        if entry["role"] == "user":
            console.print(f"[dim]{timestamp}[/dim] [bold green]You:[/bold green] {entry['text']}")
        else:
            result = entry["result"]
            console.print(f"[dim]{timestamp}[/dim] [bold cyan]AI:[/bold cyan] {result['answer']}")
            if result.get("is_question") and result.get("examples"):
                for i, example in enumerate(result["examples"], start=1):
                    console.print(f"           [bold]Example {i}:[/bold] {example}")
            usage = entry.get("usage")
            if usage:
                console.print(
                    f"[dim]           tokens → total: {usage.get('total_tokens', 0)}[/dim]"
                )

    console.print(f"\n[dim]Session token total so far: {session_token_total}[/dim]")


def type_out(text: str, delay: float = 0.012):
    """
    Prints text character-by-character to simulate a "typing" animation,
    similar to how many chat UIs reveal AI responses gradually.

    WHY IMPLEMENT THIS MANUALLY INSTEAD OF JUST print(text)?
    It's purely a UX/polish touch requested for this project - it makes
    the terminal feel more like an interactive chat application. We use
    sys.stdout.write() + flush() (instead of print()) because print()
    would add its own newline after EVERY character if called in a loop,
    whereas we want characters to appear seamlessly on the same line.
    """
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()  # force the character to appear immediately,
        # instead of sitting in an internal buffer waiting to be flushed
        # later (Python normally buffers stdout for performance).
        time.sleep(delay)
    print()  # final newline once the whole message has been "typed" out


def show_spinner_while_waiting(prompt_text: str):
    """
    Shows an animated spinner while we wait for the server (and therefore
    Gemini) to respond, then sends the request and returns the result.

    WHY A SPINNER AT ALL?
    Gemini calls can take a few seconds. Without ANY feedback, the
    terminal would appear frozen/broken during that wait. A spinner
    communicates "working on it" to the user - standard UX practice for
    any operation taking longer than ~1 second.

    HOW rich.Live WORKS (for beginners):
    `Live` repeatedly re-renders a piece of content in place (overwriting
    the previous frame) at a fixed refresh rate, which is how the spinner
    animates smoothly instead of printing dozens of new lines.
    """
    spinner = Spinner("dots", text="[cyan]Thinking...[/cyan]")

    # We can't literally run the network call "inside" the animation loop
    # on a separate thread without added complexity, so instead we use
    # Live as a context manager: it starts animating immediately, we make
    # our (blocking) network call, and then the `with` block exits and
    # stops the animation right as we get our result back.
    with Live(spinner, console=console, refresh_per_second=10, transient=True):
        success, result, usage = api_client.send_prompt(prompt_text)

    return success, result, usage


def timestamp_now() -> str:
    """Returns the current time formatted as HH:MM:SS for display/history."""
    return datetime.now().strftime("%H:%M:%S")


def render_example(example_text: str):
    """
    Renders a single example, using syntax-highlighted code formatting when
    the text looks like code, or plain text otherwise.

    WHY DETECT "LOOKS LIKE CODE" INSTEAD OF ALWAYS USING Syntax()?
    Per config.py's SYSTEM_INSTRUCTION, examples can be code snippets, use
    cases, OR before/after comparisons - not everything is code. Forcing
    every example through a code-block renderer would look wrong for a
    plain-English example. We use a simple heuristic (presence of common
    code tokens) rather than trying to parse/validate the text as actual
    Python - good enough for display purposes, not meant to be perfect.
    """
    code_markers = ("def ", "class ", "import ", "print(", "return ", "==", "->", "    ")
    looks_like_code = any(marker in example_text for marker in code_markers)

    if looks_like_code:
        # rich.syntax.Syntax renders text with language-aware syntax
        # highlighting AND preserves line breaks/indentation exactly as
        # given - this is what actually fixes code examples rendering as
        # one squashed line, as long as the text itself contains real
        # newline characters (see the SYSTEM_INSTRUCTION update in
        # config.py, which now explicitly asks Gemini to include them).
        syntax = Syntax(
            example_text, "python", theme="monokai", word_wrap=True, background_color="default"
        )
        console.print(syntax)
    else:
        console.print(example_text)


# ----------------------------------------------------------------------
# MAIN CHAT LOOP
# ----------------------------------------------------------------------

def main():
    """
    The main program loop: read user input, act on commands or forward to
    the AI, repeat until the user exits.

    WHY A `while True` LOOP WITH EXPLICIT `break` STATEMENTS?
    A chat client is inherently an ongoing, unbounded conversation - we
    don't know in advance how many messages the user will send. `while
    True` with `break` on exit conditions is the standard Python idiom for
    "loop until some runtime condition tells us to stop", as opposed to a
    `for` loop (which needs to know its bound in advance).
    """
    # Try to fetch the server's actual configured model BEFORE printing
    # the banner, so the banner shows real information from the very
    # first thing the user sees, rather than a generic placeholder that
    # then gets replaced a moment later.
    current_model = api_client.get_server_info()
    print_banner(current_model)

    # Verify the server is actually reachable BEFORE letting the user type
    # their first message - fail fast, with a clear, actionable message,
    # rather than letting them discover the problem after typing something.
    with console.status("[cyan]Checking connection to server...[/cyan]"):
        server_ok = api_client.check_health()

    if not server_ok:
        console.print(
            Panel(
                f"[bold red]Cannot reach the server at {SERVER_URL}[/bold red]\n\n"
                "Make sure the Flask backend is running:\n"
                "  [cyan]cd server[/cyan]\n"
                "  [cyan]python app.py[/cyan]",
                border_style="red",
                title="Connection Failed",
            )
        )
        sys.exit(1)

    console.print("[bold green]✓ Connected to server.[/bold green]\n")

    # try/except around the ENTIRE loop (not just individual input() calls)
    # is what lets us catch Ctrl+C (KeyboardInterrupt) gracefully no matter
    # WHERE in the loop the user happens to press it - whether they're
    # mid-typing, or the program is mid-spinner waiting on the server.
    try:
        while True:
            # `input()` blocks execution until the user presses Enter.
            # We print the prompt manually via console.print first, then
            # call the built-in input() with a plain "> " so the cursor
            # position after typing looks clean in every terminal type.
            console.print("[bold green]You[/bold green]", end=" ")
            try:
                user_input = input("> ").strip()
            except EOFError:
                # EOFError happens if stdin is closed unexpectedly (e.g.
                # input piped from a file that ran out of lines) - treat
                # it the same as the user typing "exit".
                console.print("\n[yellow]Input closed. Goodbye![/yellow]")
                break

            # Ignore completely empty input (user just pressed Enter) -
            # no point sending a blank prompt or cluttering history.
            if user_input == "":
                continue

            command = user_input.lower()

            # ------------------------------------------------------
            # COMMAND HANDLING
            # ------------------------------------------------------
            if command in ("exit", "quit"):
                console.print("[yellow]Goodbye! 👋[/yellow]")
                break

            elif command == "help":
                print_help()
                continue

            elif command == "clear":
                # console.clear() sends the appropriate terminal escape
                # sequence to clear the screen, cross-platform.
                console.clear()
                continue

            elif command == "history":
                print_history()
                continue

            # ------------------------------------------------------
            # NORMAL PROMPT: send to the server over HTTP
            # ------------------------------------------------------

            # Record the user's message in local history BEFORE sending,
            # so it's captured even if the network call later fails.
            conversation_history.append(
                {"role": "user", "text": user_input, "timestamp": timestamp_now()}
            )

            # This call blocks (waits) until the server responds, showing
            # an animated spinner the whole time. Internally, this is
            # exactly: terminal -> HTTP POST -> Flask -> Gemini -> Flask
            # -> HTTP response -> terminal, as described in the project's
            # architecture diagram.
            success, result, usage = show_spinner_while_waiting(user_input)

            if success:
                # is_question tells us whether Gemini treated this as a
                # real technical question or as small talk/a greeting -
                # see schemas.AssistantResponse and config.py's
                # SYSTEM_INSTRUCTION for how this is enforced. We branch
                # our DISPLAY on it, but note the enforcement itself
                # happened on the server/model side, not here.
                if not result["is_question"]:
                    # Small talk / greeting case: show only the short
                    # clarification request, styled differently (yellow)
                    # so it's visually obvious this wasn't a full answer.
                    console.print("[bold cyan]AI[/bold cyan] ", end="")
                    console.print(f"[yellow]{result['answer']}[/yellow]")
                else:
                    console.print("[bold cyan]AI[/bold cyan] ", end="")
                    # Typing animation makes the AI's reply feel "live"
                    # rather than dumped onto the screen all at once.
                    type_out(result["answer"])

                    # Render the two examples clearly separated and
                    # labeled, plus the self-reported confidence level -
                    # both are now STRUCTURAL guarantees from the schema
                    # (see schemas.py), not something we have to parse out
                    # of free text.
                    examples = result.get("examples", [])
                    for i, example in enumerate(examples, start=1):
                        console.print(f"\n[bold]Example {i}:[/bold]")
                        render_example(example)

                    confidence = result.get("confidence", "unknown")
                    confidence_color = {
                        "high": "green",
                        "medium": "yellow",
                        "low": "red",
                    }.get(confidence, "dim")
                    console.print(
                        f"\n[dim]confidence: [{confidence_color}]{confidence}[/{confidence_color}][/dim]"
                    )

                # Display token usage for THIS exchange, plus a running
                # session total, right under the response. This directly
                # answers "how many tokens did that cost, and how does it
                # compare to before?" - the number will almost never repeat
                # exactly, because prompt length, response length, AND
                # Gemini's own randomness (temperature) all affect it.
                if usage:
                    global session_token_total
                    session_token_total += usage.get("total_tokens", 0)
                    console.print(
                        f"[dim]tokens → prompt: {usage.get('prompt_tokens', 0)} "
                        f"| response: {usage.get('response_tokens', 0)} "
                        f"| this message: {usage.get('total_tokens', 0)} "
                        f"| session total: {session_token_total}[/dim]"
                    )

                conversation_history.append(
                    {
                        "role": "assistant",
                        "result": result,
                        "timestamp": timestamp_now(),
                        "usage": usage,
                    }
                )
            else:
                # Errors are shown in red via colorama's Fore.RED, styled
                # distinctly from normal AI responses so failures are
                # immediately, visually obvious.
                console.print(f"{Fore.RED}✗ Error: {result['error']}{Style.RESET_ALL}")

            console.print()  # blank line for readability between turns

    except KeyboardInterrupt:
        # Ctrl+C raises KeyboardInterrupt. Catching it here lets us print
        # a clean goodbye message and exit with status 0, instead of
        # showing Python's default (scary-looking) traceback to the user.
        console.print("\n[yellow]Interrupted. Goodbye! 👋[/yellow]")
        sys.exit(0)


# Standard Python entry-point guard: this block only runs when terminal.py
# is executed directly (`python terminal.py`), not if it were ever
# imported as a module elsewhere (e.g. by a future test suite).
if __name__ == "__main__":
    main()