# architecture.md — Deep Dive

This document explains every core concept behind this project, then walks
through the exact execution flow of a single chat message from keystroke
to screen, with ASCII diagrams.

---

## 1. Core Concepts, Explained

### HTTP (HyperText Transfer Protocol)
The protocol (set of rules) computers use to request and exchange data
over a network. It's *request/response* based: a client sends a request,
a server sends back a response, and the connection can then be reused or
closed. Almost the entire internet — every web page, every mobile app's
backend, every REST API — is built on HTTP.

### REST API
"REST" (Representational State Transfer) is a set of *conventions* for
designing HTTP APIs so they're predictable:
- Resources are identified by URLs (`/prompt`, `/health`).
- HTTP methods signal intent (`GET` = read, `POST` = create/submit).
- Responses use standard status codes (`200`, `400`, `500`, ...).
- Data is typically exchanged as JSON.

Our Flask server IS a REST API — a small one, with 3 endpoints.

### JSON (JavaScript Object Notation)
A lightweight, human-readable text format for representing structured
data (objects, arrays, strings, numbers, booleans, null). It looks almost
identical to a Python dictionary:

```json
{ "prompt": "Hello", "temperature": 0.7 }
```

JSON is the *lingua franca* of web APIs because virtually every
programming language can parse and generate it. In Python, `dict` ↔ JSON
conversion is handled by the built-in `json` module (Flask and `requests`
use it internally for us).

### Client
The program that *initiates* a request. In this project, `terminal.py` is
the client — it sends HTTP requests and displays responses. A client
never listens for incoming connections; it only reaches out.

### Server
The program that *listens* for incoming requests and sends back
responses. Our Flask app (`app.py`) is the server — it binds to a port
(`5000` by default) and waits.

### Request
A message sent FROM the client TO the server. It has:
- A method (`POST`)
- A path (`/prompt`)
- Headers (`Content-Type: application/json`)
- Optionally, a body (our JSON payload)

### Response
A message sent FROM the server BACK TO the client. It has:
- A status code (`200`, `400`, etc.)
- Headers
- A body (our JSON result)

### Gemini API
Google's hosted service for running the Gemini family of large language
models. Instead of running a multi-billion-parameter model on your own
laptop, you send your prompt over HTTPS to Google's servers, and they
send back generated text. The `google-genai` Python SDK is a convenience
wrapper around those raw HTTPS calls.

### Flask
A lightweight Python *web framework* — a library that handles the
low-level details of speaking HTTP (parsing requests, routing URLs to
Python functions, building responses) so we can focus on writing
`def my_route(): return "hello"`-style code instead of raw socket
programming.

### Environment Variables
Key-value pairs available to a running process from its operating system
environment (e.g. `GEMINI_API_KEY=abc123`). They're the standard way to
inject configuration/secrets into an app WITHOUT hardcoding them into
source code — critical because source code often ends up in version
control (Git), which should never contain secrets.

### API Key
A secret string that identifies (and authorizes) whoever is making
requests to an API. Think of it like a password specifically for
programs/scripts rather than humans. Anyone with your Gemini API key can
make requests billed to your account — hence why it must never be
hardcoded or committed to Git.

### SDK (Software Development Kit)
A pre-built library provided by a company (here, Google) that wraps their
raw API in convenient, language-native functions/classes. Instead of
manually constructing HTTPS requests with the right headers and JSON
shape for Gemini, we just call `client.models.generate_content(...)` and
the SDK handles the low-level HTTP details for us internally.

### Model
The actual trained neural network that generates text. `gemini-2.5-flash`
is the specific model we've hardcoded — a fast, cost-efficient member of
the Gemini model family, well-suited for interactive chat use cases like
this one.

### `generate_content()`
The core SDK method that sends a prompt to a specified model and returns
its generated output. We call it once per user message. Key parameters we
use (defined in `server/gemini_service.py`):
- `model`: which Gemini model variant to use.
- `contents`: the input text/prompt.
- `config`: a `GenerateContentConfig` object bundling `temperature`,
  `max_output_tokens`, and `system_instruction`.

---

## 2. ASCII Diagrams

### 2.1 Project Structure

```
ai-assistant/
│
├── server/                     ┐
│   ├── app.py                  │  Application 1
│   ├── gemini_service.py       │  (Flask Backend API)
│   ├── config.py               │
│   ├── routes.py               │
│   ├── utils.py                │
│   ├── requirements.txt        │
│   └── .env.example            ┘
│
├── client/                     ┐
│   ├── terminal.py             │  Application 2
│   └── requirements.txt        │  (Terminal Client)
│                                ┘
├── README.md
└── architecture.md
```

### 2.2 High-Level HTTP Flow

```
   ┌────────────────────┐                         ┌────────────────────┐
   │   TERMINAL CLIENT   │                         │    FLASK SERVER     │
   │   (client/terminal.py) │                      │   (server/app.py)   │
   └─────────┬───────────┘                         └──────────┬──────────┘
             │                                                │
             │   1. HTTP POST /prompt                         │
             │      Body: {"prompt": "Hello"}                 │
             │ ──────────────────────────────────────────────>│
             │                                                │
             │                                       2. Flask routes
             │                                          request to
             │                                          routes.py
             │                                                │
             │                                       3. routes.py calls
             │                                          gemini_service.py
             │                                                │
             │                                       4. gemini_service.py
             │                                          calls Gemini API
             │                                                │
             │                              ┌─────────────────▼────────────────┐
             │                              │        GEMINI MODEL (Google)      │
             │                              │        gemini-2.5-flash           │
             │                              └─────────────────┬────────────────┘
             │                                                │
             │                                       5. Gemini returns
             │                                          generated text
             │                                                │
             │   6. HTTP Response 200 OK                      │
             │      Body: {"response": "Hi there!"}           │
             │<──────────────────────────────────────────────│
             │                                                │
      7. terminal.py prints                                   │
         the response                                         │
```

### 2.3 Request Flow (Inside the Server)

```
HTTP POST /prompt
       │
       ▼
┌─────────────────┐
│   routes.py      │  request.get_json(silent=True)
│   prompt()        │──────────────────────┐
└─────────┬────────┘                       │
          │                                ▼
          │                      ┌───────────────────┐
          │                      │     utils.py        │
          │                      │  validate_prompt() │
          │                      └─────────┬──────────┘
          │        is_valid? ───────────────┘
          │
   ┌──────┴───────┐
   │ invalid?      │──> return 400 + {"error": "..."}
   └──────┬────────┘
          │ valid
          ▼
┌─────────────────────┐
│  gemini_service.py    │
│  generate_response()  │
└─────────┬────────────┘
          │
          ▼
   client.models.generate_content(
       model="gemini-2.5-flash",
       contents=prompt,
       config=GenerateContentConfig(...)
   )
          │
          ▼
   Gemini API (Google's servers)
```

### 2.4 Response Flow (Back to the Client)

```
Gemini returns response object
          │
          ▼
gemini_service.py extracts response.text
          │
          ▼
routes.py: jsonify({"response": text}), 200
          │
          ▼
Flask serializes dict → JSON string
          │
          ▼
HTTP Response travels over the network
          │
          ▼
terminal.py: response = api_client.send_prompt(...)
          │
          ▼
response.json() parses JSON string → Python dict
          │
          ▼
type_out(message)  →  printed to the terminal, character by character
```

### 2.5 Function Call Chain (Full Picture)

```
main()                              [terminal.py]
  └─> show_spinner_while_waiting()  [terminal.py]
        └─> api_client.send_prompt()[terminal.py]
              └─> requests.Session.post()   ── HTTP ──>  Flask receives request
                                                              │
                                                              ▼
                                                    prompt()               [routes.py]
                                                      ├─> validate_prompt() [utils.py]
                                                      └─> generate_response() [gemini_service.py]
                                                            └─> client.models.generate_content()
                                                                  └─> Gemini API (network call)
```

### 2.6 Gemini-Specific Flow

```
generate_response(prompt)
        │
        ▼
Build GenerateContentConfig
  - temperature
  - max_output_tokens
  - system_instruction
        │
        ▼
client.models.generate_content(
    model, contents, config
)
        │
        ▼
   ┌─────────────────────────┐
   │   Success?                │
   └─────┬──────────┬─────────┘
         │Yes        │No
         ▼           ▼
  return response.text   raise GeminiAuthError /
                          GeminiTimeoutError /
                          GeminiAPIError
```

---

## 3. Step-by-Step Execution Trace

Using the example prompt `"Hello"`:

```
Step 1   User types "Hello" and presses Enter in the terminal client.
              ↓
Step 2   terminal.py's main() loop reads it via input().
              ↓
Step 3   show_spinner_while_waiting("Hello") starts an animated spinner
         and calls api_client.send_prompt("Hello").
              ↓
Step 4   requests.Session.post() builds and sends an HTTP POST request:
              POST /prompt HTTP/1.1
              Host: 127.0.0.1:5000
              Content-Type: application/json

              {"prompt": "Hello"}
              ↓
Step 5   The request travels over TCP/IP to the Flask server process,
         listening on port 5000.
              ↓
Step 6   Flask's routing layer matches "POST /prompt" to routes.py's
         prompt() function (registered via the `api` Blueprint).
              ↓
Step 7   prompt() calls request.get_json(silent=True) to parse the body,
         then utils.validate_prompt(data) to check it.
              ↓
Step 8   Validation passes → prompt() calls
         gemini_service.generate_response("Hello").
              ↓
Step 9   generate_response() builds a GenerateContentConfig and calls
         client.models.generate_content(model="gemini-2.5-flash",
         contents="Hello", config=...).
              ↓
Step 10  The google-genai SDK sends an HTTPS request to Google's Gemini
         servers.
              ↓
Step 11  The Gemini model processes the prompt and generates a text
         response, e.g. "Hello! How can I help you today?"
              ↓
Step 12  Google's servers send the generated text back to the SDK, which
         wraps it in a response object.
              ↓
Step 13  generate_response() extracts response.text and returns it up to
         routes.py.
              ↓
Step 14  routes.py builds a Flask JSON response:
              jsonify({"response": "Hello! How can I help you today?"}), 200
              ↓
Step 15  Flask serializes this into an HTTP response and sends it back
         over the same TCP connection to the terminal client.
              ↓
Step 16  requests.Session.post() (inside api_client.send_prompt) receives
         the HTTP response and returns it to show_spinner_while_waiting().
              ↓
Step 17  The spinner stops. terminal.py checks response.ok (True),
         extracts body["response"].
              ↓
Step 18  type_out() prints the AI's reply character-by-character:
              AI Hello! How can I help you today?
              ↓
Step 19  The exchange is appended to conversation_history (local, in the
         client only).
              ↓
Step 20  main()'s loop prints a new "You >" prompt and waits for the next
         message.
```

That's the entire round trip — from a single keystroke in a terminal, all
the way to Google's Gemini model and back — expressed as plain HTTP
requests and responses, with no hidden magic.
