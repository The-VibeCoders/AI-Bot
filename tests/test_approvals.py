import threading
import unittest
from unittest.mock import patch

from app.core.agent import LocalDoremonMaster


class _FakePersonality:
    requires_approval = ["execute_shell"]

    def __init__(self):
        self.calls = []

    def execute_tool(self, tool_name, tool_args, work_dir=""):
        self.calls.append((tool_name, tool_args, work_dir))
        return "ran ok"


def _make_stub_bot():
    bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
    bot.pending_approvals = {}
    bot._approval_lock = threading.Lock()
    bot._cancel_events = {}
    bot._cancel_lock = threading.Lock()
    personality = _FakePersonality()
    bot.get_active_personality = lambda _uid: personality
    return bot, personality


class TestApprovalLifecycle(unittest.TestCase):
    def test_approve_unknown_returns_false(self):
        bot, _ = _make_stub_bot()
        self.assertFalse(bot.approve_tool("missing", True))

    def test_approve_executes_and_cleans_up(self):
        bot, personality = _make_stub_bot()
        gen = bot._handle_tool_calls(
            '[[TOOL_CALL: execute_shell(command="echo hi")]]',
            {"work_dir": "/tmp"},
            "local_user",
            "s1",
        )
        req = next(gen)
        self.assertEqual(req["type"], "approval")
        self.assertIn(req["req_id"], bot.pending_approvals)

        self.assertTrue(bot.approve_tool(req["req_id"], True))
        rest = list(gen)
        approval_res = next(e for e in rest if isinstance(e, dict) and e.get("type") == "approval_result")
        self.assertTrue(approval_res["approved"])
        self.assertEqual(len(personality.calls), 1)
        self.assertEqual(bot.pending_approvals, {})

    def test_deny_skips_execution_and_cleans_up(self):
        bot, personality = _make_stub_bot()
        gen = bot._handle_tool_calls(
            '[[TOOL_CALL: execute_shell(command="echo hi")]]',
            {"work_dir": "/tmp"},
            "local_user",
            "s1",
        )
        req = next(gen)
        self.assertTrue(bot.approve_tool(req["req_id"], False))
        rest = list(gen)
        self.assertFalse(rest[0]["approved"])
        self.assertEqual(personality.calls, [])
        self.assertEqual(bot.pending_approvals, {})

    def test_timeout_expires_and_cleans_up(self):
        bot, personality = _make_stub_bot()
        with patch("app.core.agent.APPROVAL_TIMEOUT", 0.05):
            events = list(
                bot._handle_tool_calls(
                    '[[TOOL_CALL: execute_shell(command="echo hi")]]',
                    {"work_dir": "/tmp"},
                    "local_user",
                    "s1",
                )
            )
        self.assertEqual(events[1]["type"], "approval_result")
        self.assertFalse(events[1]["approved"])
        self.assertEqual(events[1]["reason"], "timeout")
        self.assertEqual(personality.calls, [])
        self.assertEqual(bot.pending_approvals, {})

    def test_cancel_unblocks_and_cleans_up(self):
        bot, personality = _make_stub_bot()
        bot._get_cancel_event("s1")
        gen = bot._handle_tool_calls(
            '[[TOOL_CALL: execute_shell(command="echo hi")]]',
            {"work_dir": "/tmp"},
            "local_user",
            "s1",
        )
        next(gen)
        bot.cancel_stream("s1")
        rest = list(gen)
        self.assertEqual(rest[0]["type"], "approval_result")
        self.assertEqual(rest[0]["reason"], "cancelled")
        self.assertEqual(personality.calls, [])
        self.assertEqual(bot.pending_approvals, {})


if __name__ == "__main__":
    unittest.main()
