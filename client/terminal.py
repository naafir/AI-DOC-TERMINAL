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

    def send_prompt(self, prompt_text: str):
        """
        Sends the user's prompt to POST /prompt and returns the parsed
        result.

        RETURNS:
            tuple (success: bool, message: str)
            On success, `message` is the AI's response text.
            On failure, `message` is a human-readable error explanation.

        We return a tuple (rather than raising) because "the server
        returned an error" is an EXPECTED possible outcome of a network
        call, not a bug in the client - the caller (main chat loop) always
        needs to handle both cases gracefully, and a tuple makes that
        two-outcome contract explicit at the call site.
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
            return False, "Connection to the server timed out. Is it running?"
        except requests.exceptions.ConnectionError:
            return False, (
                f"Could not connect to the server at {self.base_url}. "
                "Make sure the Flask server is running (see server/app.py)."
            )
        except requests.exceptions.ReadTimeout:
            return False, (
                "The server took too long to respond (Gemini may be slow "
                "or the network is unstable)."
            )
        except requests.exceptions.RequestException as e:
            # Catch-all for any other requests-library-level failure we
            # didn't anticipate individually above.
            return False, f"Network error: {e}"

        # At this point we successfully got SOME HTTP response back - now
        # we need to parse its JSON body and check its status code.
        try:
            body = response.json()
        except ValueError:
            # response.json() raises ValueError if the body isn't valid
            # JSON at all - e.g. the server crashed and returned raw HTML.
            return False, (
                f"Server returned an unreadable response "
                f"(HTTP {response.status_code})."
            )

        # HTTP status codes in the 200-299 range indicate success by
        # convention. `response.ok` is a requests-library shortcut for
        # exactly that check.
        if response.ok:
            # On success, our server's contract guarantees a "response" key.
            return True, body.get("response", "")
        else:
            # On failure, our server's contract guarantees an "error" key
            # (see routes.py). We fall back to a generic message just in
            # case the server is unreachable in some unexpected way that
            # still returns valid-but-unexpected JSON.
            error_msg = body.get("error", "Unknown server error.")
            detail = body.get("detail")
            if detail:
                error_msg = f"{error_msg} ({detail})"
            return False, f"[HTTP {response.status_code}] {error_msg}"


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


# ----------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------

def print_banner():
    """Displays a colorful startup banner using rich's Panel component."""
    banner_text = Text()
    banner_text.append("  AI ASSISTANT — Terminal Client\n", style="bold cyan")
    banner_text.append("  Powered by Flask + Gemini (gemini-2.5-flash)\n", style="dim")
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
            console.print(f"[dim]{timestamp}[/dim] [bold cyan]AI:[/bold cyan] {entry['text']}")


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
        success, message = api_client.send_prompt(prompt_text)

    return success, message


def timestamp_now() -> str:
    """Returns the current time formatted as HH:MM:SS for display/history."""
    return datetime.now().strftime("%H:%M:%S")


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
    print_banner()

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
            success, message = show_spinner_while_waiting(user_input)

            if success:
                console.print("[bold cyan]AI[/bold cyan] ", end="")
                # Typing animation makes the AI's reply feel "live" rather
                # than dumped onto the screen all at once.
                type_out(message)

                conversation_history.append(
                    {"role": "assistant", "text": message, "timestamp": timestamp_now()}
                )
            else:
                # Errors are shown in red via colorama's Fore.RED, styled
                # distinctly from normal AI responses so failures are
                # immediately, visually obvious.
                console.print(f"{Fore.RED}✗ Error: {message}{Style.RESET_ALL}")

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
