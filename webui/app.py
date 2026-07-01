"""Entry point: `python app.py` starts the server and opens the UI in your browser."""

import threading
import webbrowser

import uvicorn

HOST = "127.0.0.1"
PORT = 8000


def _open_browser() -> None:
    webbrowser.open(f"http://{HOST}:{PORT}")


if __name__ == "__main__":
    threading.Timer(1.0, _open_browser).start()
    uvicorn.run("backend.server:app", host=HOST, port=PORT, reload=False)
