import unittest
from unittest.mock import patch

from app.core.providers.base import (
    AUTH_ERROR,
    CONTEXT_LENGTH_EXCEEDED,
    LLMProvider,
    MODEL_NOT_FOUND,
    NETWORK_ERROR,
    PROVIDER_UNAVAILABLE,
    ProviderError,
    RATE_LIMIT,
    TIMEOUT,
    UNKNOWN,
    classify_error,
    sanitize_error,
)


class _FlakyProvider(LLMProvider):
    def __init__(self, behaviors):
        super().__init__("m", "k")
        self.behaviors = list(behaviors)
        self.calls = 0

    def _do_chat_stream(self, messages, stream=True):
        self.calls += 1
        action = self.behaviors.pop(0)
        yield from action()

    def is_available(self):
        return True


class TestProviderBase(unittest.TestCase):
    def test_classify_unmatched_error_returns_unknown(self):
        err = classify_error(RuntimeError("something completely unexpected"), "TestProvider")
        self.assertEqual(err.code, UNKNOWN)
        self.assertEqual(err.provider, "TestProvider")
        self.assertIn("something completely unexpected", str(err))

    def test_classify_known_error_codes(self):
        cases = [
            ("401 Unauthorized", AUTH_ERROR),
            ("429 Too Many Requests", RATE_LIMIT),
            ("Request timed out", TIMEOUT),
            ("Connection refused by host", NETWORK_ERROR),
            ("404 model not found", MODEL_NOT_FOUND),
            ("maximum context length exceeded", CONTEXT_LENGTH_EXCEEDED),
            ("503 service unavailable", PROVIDER_UNAVAILABLE),
        ]
        for msg, expected in cases:
            with self.subTest(msg=msg):
                err = classify_error(Exception(msg))
                self.assertEqual(err.code, expected)

    def test_sanitize_error_redacts_secrets(self):
        raw = "Failed with key sk-1234567890abcdefghijklmnop"
        self.assertNotIn("sk-1234567890", sanitize_error(raw))
        self.assertIn("***REDACTED***", sanitize_error(raw))

    def test_chat_stream_retries_transient_error_before_first_token(self):
        def fail_503():
            raise RuntimeError("503 UNAVAILABLE")
            yield  # pragma: no cover

        def ok():
            yield "hello"

        p = _FlakyProvider([fail_503, ok])
        with patch("app.core.providers.base.time.sleep"):
            out = "".join(p.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(out, "hello")
        self.assertEqual(p.calls, 2)

    def test_chat_stream_does_not_retry_fatal_or_after_output(self):
        def fail_401():
            raise RuntimeError("401 Unauthorized")
            yield  # pragma: no cover

        p_fatal = _FlakyProvider([fail_401])
        with self.assertRaises(ProviderError):
            list(p_fatal.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(p_fatal.calls, 1)

        def partial_then_503():
            yield "part"
            raise RuntimeError("503 UNAVAILABLE")

        p_partial = _FlakyProvider([partial_then_503])
        with self.assertRaises(ProviderError):
            list(p_partial.chat_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(p_partial.calls, 1)


if __name__ == "__main__":
    unittest.main()
