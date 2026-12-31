import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from beam import function

DEMO_URL = "http://127.0.0.1:8765/result"


def start_demo_receiver(expected):
    """Accept one callback inside this task's container, without an external server."""

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (
                self.path != "/result"
                or self.headers.get("X-Task-Status") != "COMPLETE"
                or not self.headers.get("X-Task-Signature")
                or body != {"data": expected}
            ):
                self.send_error(400)
                return
            print("Received the expected task result", flush=True)
            self.send_response(204)
            self.end_headers()

    def receive(server):
        with server:
            server.timeout = 30
            server.handle_request()

    server = HTTPServer(("127.0.0.1", 8765), Receiver)
    Thread(target=receive, args=(server,), daemon=True).start()


@function(callback_url=os.getenv("EXAMPLE_CALLBACK_URL", DEMO_URL))
def handler(x):
    result = {"result": x}
    # Beam posts the callback after this function returns.
    if os.environ.get("CALLBACK_URL") == DEMO_URL:
        start_demo_receiver(result)
    return result


if __name__ == "__main__":
    handler.remote(x=10)
