"""
Unit tests for NysiServer and HTTP API Endpoints.
"""

import json
import time
import unittest
import urllib.error
import urllib.request
from nysi.inference.generator import TextGenerator
from nysi.nn.language_model import TransformerLanguageModel
from nysi.server.server import start_server_in_thread
from nysi.tokenizer.bpe import BPETokenizer


class TestServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_size = 256
        cls.tokenizer = BPETokenizer(vocab_size=cls.vocab_size)
        cls.tokenizer.train(["Hello HTTP server test corpus."], vocab_size=cls.vocab_size)
        cls.model = TransformerLanguageModel(vocab_size=cls.vocab_size, d_model=16, num_heads=2, num_layers=1, seed=42)
        cls.generator = TextGenerator(cls.model, cls.tokenizer)

        cls.port = 18080
        cls.server, cls.thread = start_server_in_thread(cls.generator, port=cls.port)
        time.sleep(0.1)  # Allow server socket to bind

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.server.shutdown()
            cls.server.server_close()
            cls.thread.join(timeout=1.0)
        except Exception:
            pass

    def test_health_endpoint(self) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/health"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "ok")

    def test_models_endpoint(self) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/models"
        with urllib.request.urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["object"], "list")
            self.assertEqual(data["data"][0]["id"], "nysi-v14")

    def test_generate_endpoint(self) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/generate"
        payload = json.dumps({"prompt": "Hello HTTP", "max_new_tokens": 5}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["prompt"], "Hello HTTP")
            self.assertIn("generated_text", data)

    def test_chat_completions_endpoint(self) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        payload = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_new_tokens": 5}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["choices"][0]["message"]["role"], "assistant")

    def test_chat_completions_streaming(self) -> None:
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        payload = json.dumps({"messages": [{"role": "user", "content": "Stream"}], "stream": True, "max_new_tokens": 5}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            body = resp.read().decode("utf-8")
            self.assertIn("data: {", body)
            self.assertIn("data: [DONE]", body)


if __name__ == "__main__":
    unittest.main()
