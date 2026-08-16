"""
Production HTTP Server runner managing socket server lifecycle and handler initialization.
"""

from http.server import HTTPServer
import socketserver
import threading
import time
from nysi.inference.generator import TextGenerator
from nysi.server.routes import NysiRequestHandler


class NysiServer(HTTPServer):
    """
    HTTP Server runner binding NysiRequestHandler to TextGenerator.
    """

    def __init__(
        self,
        server_address: tuple[str, int],
        generator: TextGenerator,
    ) -> None:
        NysiRequestHandler.generator = generator
        NysiRequestHandler.start_time = time.time()
        super().__init__(server_address, NysiRequestHandler)


def start_server_in_thread(
    generator: TextGenerator,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> tuple[NysiServer, threading.Thread]:
    """Helper function starting server in a background thread for testing or non-blocking runs."""
    server = NysiServer((host, port), generator)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
