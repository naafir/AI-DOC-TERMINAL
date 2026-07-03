# AI Assistant — Flask + Gemini Learning Project

A two-application AI Assistant built to teach the **fundamentals of how AI
applications actually work under the hood**: HTTP, REST APIs, JSON,
client-server architecture, and how a backend talks to an LLM provider.

```
User → Terminal Client → HTTP POST → Flask Backend → Gemini API → Gemini Model
                                                            ↓
User ← Terminal Client ← HTTP Response ← Flask Backend ← AI Response
```

**The terminal client never talks to Gemini directly.** It only ever
speaks HTTP to the Flask server. This is intentional — it's the whole
point of the project.

---

## 1. Project Structure

```
ai-assistant/
│
├── server/                    # Application 1: Flask Backend API
│   ├── app.py                 # Entry point — creates & runs the Flask app
│   ├── gemini_service.py      # ONLY file that talks to the Gemini SDK
│   ├── config.py              # Reads & validates environment variables
│   ├── routes.py              # HTTP endpoints (/, /health, /prompt)
│   ├── utils.py                # Logging setup + validation helpers
│   ├── requirements.txt
│   └── .env.example           # Template — copy to .env and fill in your key
│
├── client/                    # Application 2: Terminal Client
│   ├── terminal.py             # Interactive CLI chat client (uses `requests`)
│   └── requirements.txt
│
├── README.md                  # You are here
└── architecture.md            # Deep-dive into every concept used
```

---

## 2. Prerequisites

- Python 3.12+
- A free Gemini API key from https://aistudio.google.com/apikey

---

## 3. Installation

### 3.1 Clone / download the project

You already have the files locally — just `cd` into `ai-assistant/`.

### 3.2 Set up the SERVER

```bash
cd ai-assistant/server

# Create an isolated virtual environment so this project's dependencies
# don't clash with other Python projects on your machine.
python3 -m venv venv

# Activate it.
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# Install dependencies listed in requirements.txt.
pip install -r requirements.txt

# Create your real .env file from the template.
cp .env.example .env

# Open .env in an editor and paste your real Gemini API key:
#   GEMINI_API_KEY=AIzaSy...your_real_key...
```

### 3.3 Set up the CLIENT

Open a **second terminal window** (the client and server run as two
separate processes, exactly like a real browser + web server):

```bash
cd ai-assistant/client

python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

---

## 4. Running the Project

### Step 1 — Start the Flask server (Terminal window #1)

```bash
cd ai-assistant/server
source venv/bin/activate
python app.py
```

You should see something like:

```
2026-07-03 10:00:00 | INFO     | ai-assistant | Flask application created and routes registered.
2026-07-03 10:00:00 | INFO     | ai-assistant | Starting Flask dev server on 0.0.0.0:5000 (debug=True)
 * Running on http://127.0.0.1:5000
```

Leave this running.

### Step 2 — Start the terminal client (Terminal window #2)

```bash
cd ai-assistant/client
source venv/bin/activate
python terminal.py
```

You'll see a welcome banner, a connection check, and then a `>` prompt.
Start chatting! Type `help` any time to see available commands.

---

## 5. How HTTP Works (Quick Primer)

HTTP (HyperText Transfer Protocol) is the language computers use to talk
to each other over a network. Every interaction is a **request** followed
by a **response**:

```
CLIENT                                   SERVER
  │                                         │
  │  HTTP Request                           │
  │  POST /prompt                           │
  │  Content-Type: application/json         │
  │  Body: {"prompt": "Hello"}              │
  │ ───────────────────────────────────────>│
  │                                         │  (server does work here)
  │  HTTP Response                          │
  │  Status: 200 OK                         │
  │  Body: {"response": "Hi there!"}        │
  │<─────────────────────────────────────── │
  │                                         │
```

Key ideas:

- **Method** (`GET`, `POST`, etc.): what kind of action you're asking for.
  `GET` = "give me data", `POST` = "here's data, do something with it".
- **URL/Path**: which resource/endpoint you're talking to (e.g. `/prompt`).
- **Headers**: metadata about the request/response (e.g.
  `Content-Type: application/json` tells the server the body is JSON).
- **Body**: the actual data being sent (our JSON payload).
- **Status Code**: a 3-digit number telling you what happened
  (`200` = success, `400` = you sent something wrong, `500` = server broke).

This project's terminal client and Flask server communicate using
**exactly** this request/response cycle.

---

## 6. REST API Design in This Project

| Method | Path       | Purpose                                   |
|--------|-----------|--------------------------------------------|
| GET    | `/`        | Human-readable service info                |
| GET    | `/health`  | Health check (is the server alive?)        |
| POST   | `/prompt`  | Send a prompt, get back an AI response     |

**POST /prompt** request body:
```json
{ "prompt": "What is the capital of France?" }
```

**POST /prompt** success response (`200`):
```json
{ "response": "The capital of France is Paris." }
```

**POST /prompt** error response example (`400`):
```json
{ "error": "Field 'prompt' cannot be empty." }
```

---

## 7. How the Gemini Integration Works

1. `server/config.py` reads `GEMINI_API_KEY` from the environment (loaded
   from `.env` via `python-dotenv`) and validates it exists.
2. `server/gemini_service.py` creates ONE `google.genai.Client` at
   import time, reusing it across every request.
3. When `POST /prompt` is called, `routes.py` calls
   `gemini_service.generate_response(prompt)`.
4. That function calls `client.models.generate_content()`, passing:
   - `model="gemini-2.5-flash"` (hardcoded per project spec)
   - `contents=prompt` (the user's text)
   - `config=GenerateContentConfig(...)` with `temperature`,
     `max_output_tokens`, and a `system_instruction`.
5. The SDK sends an HTTPS request to Google's servers, waits for the
   model to generate text, and returns a `response` object.
6. We extract `response.text` and return it back up through
   `routes.py` → Flask's JSON response → the terminal client.

See `architecture.md` for a much deeper breakdown of every concept.

---

## 8. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `CONFIGURATION ERROR: GEMINI_API_KEY is missing` on server start | No `.env` file, or key not set | `cp .env.example .env` and add your real key |
| Client says "Cannot reach the server" | Flask server isn't running, or wrong port | Start `python app.py` in `server/` first |
| `401` error in the client | Invalid/expired API key | Double-check the key at https://aistudio.google.com/apikey |
| `504` Gateway Timeout | Gemini is slow / network issue | Try again, or raise `GEMINI_TIMEOUT_SECONDS` in `.env` |
| `502` Bad Gateway | Gemini's servers returned an error | Check Google's status page, try again shortly |
| Colors look broken on Windows | `colorama.init()` should handle this automatically | Make sure you're using Windows Terminal or a modern console |
| `ModuleNotFoundError` | Virtual environment not activated, or deps not installed | Re-run `pip install -r requirements.txt` inside an activated venv |

Check `server/logs/server.log` for a detailed log of every request,
response time, and error — this is the first place to look when
debugging.

---

## 9. Future Improvements

These are intentionally **left out** of this learning project to keep it
focused, but are worth knowing about for real production systems:

- **Conversation memory on the server**: currently every `/prompt`
  request is stateless (Gemini has no memory of previous turns). A real
  chat app would send the full message history with each request, or
  store a `session_id` server-side.
- **Streaming responses**: instead of waiting for the full AI response,
  use Gemini's streaming API + Flask's `Response(stream_with_context(...))`
  to show tokens as they're generated (like ChatGPT's typing effect,
  but actually real-time instead of simulated).
- **Authentication**: add an API key / JWT check on the Flask server so
  not just anyone on your network can call `/prompt`.
- **Rate limiting**: protect against abuse and control Gemini API costs
  (e.g. with `Flask-Limiter`).
- **Production WSGI server**: run via `gunicorn`/`uwsgi` behind
  `nginx`, instead of Flask's built-in dev server.
- **Automated tests**: unit tests for `validate_prompt()`, integration
  tests for the routes using Flask's test client, and mocked Gemini
  responses for `gemini_service.py`.
- **Dockerization**: a `Dockerfile` + `docker-compose.yml` so both
  server and client can be spun up with one command.
