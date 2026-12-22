import json
import unittest
from unittest.mock import MagicMock

from cli import handle_stream_event


class TestCliEventHandling(unittest.TestCase):
    def setUp(self):
        self.out = []
        self.bot = MagicMock()

    def _output(self, text, end="\n", flush=False):
        self.out.append(text + end)

    def test_renders_token_text(self):
        handle_stream_event(json.dumps({"token": "Hello world"}), self.bot, output_fn=self._output)
        self.assertEqual("".join(self.out), "Hello world")

    def test_approval_event_prompts_and_approves(self):
        event = json.dumps({"type": "approval", "req_id": "r1", "tool": "execute_shell", "args": {"command": "ls"}})
        handle_stream_event(event, self.bot, input_fn=lambda _p: "y", output_fn=self._output)
        self.bot.approve_tool.assert_called_once_with("r1", True)

    def test_approval_event_defaults_to_deny(self):
        event = json.dumps({"type": "approval", "req_id": "r2", "tool": "execute_shell", "args": {"command": "rm"}})
        handle_stream_event(event, self.bot, input_fn=lambda _p: "", output_fn=self._output)
        self.bot.approve_tool.assert_called_once_with("r2", False)

    def test_approval_result_and_plain_fallback(self):
        handle_stream_event(
            json.dumps({"type": "approval_result", "approved": True, "result": "ok"}),
            self.bot,
            output_fn=self._output,
        )
        handle_stream_event(
            json.dumps({"type": "approval_result", "approved": False, "reason": "timeout"}),
            self.bot,
            output_fn=self._output,
        )
        handle_stream_event("plain text", self.bot, output_fn=self._output)
        joined = "".join(self.out)
        self.assertIn("[APPROVED] ok", joined)
        self.assertIn("[DENIED] (timeout)", joined)
        self.assertIn("plain text", joined)


if __name__ == "__main__":
    unittest.main()
