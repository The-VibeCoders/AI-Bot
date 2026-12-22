import json
import unittest
from unittest.mock import MagicMock

from app.core.agent import LocalDoremonMaster
from app.utils.image_intent import extract_image_prompt


class TestImageIntent(unittest.TestCase):
    def test_matches_natural_image_prompts(self):
        cases = [
            ("i want to create a image of a persian cat.", "a persian cat"),
            ("hi i wan t you to make image of a persian cat", "a persian cat"),
            ("hi i want you to make image of a persian cat", "a persian cat"),
            ("create an image of a sunset over mountains", "a sunset over mountains"),
            ("Can you generate an image of a cyberpunk city?", "a cyberpunk city"),
            ("please make a picture of a cute golden retriever!", "a cute golden retriever"),
            ("I'd like to paint a portrait of an astronaut", "a portrait of an astronaut"),
            ("draw me a neon lotus", "a neon lotus"),
            ("draw a happy robot", "a happy robot"),
            ("sketch a cozy cabin in the snow", "a cozy cabin in the snow"),
            ("/draw a red sports car", "a red sports car"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(extract_image_prompt(text), expected)

    def test_ignores_non_image_prompts(self):
        cases = [
            "how do i create an image in python?",
            "explain how to generate an image with stable diffusion",
            "write code to draw a circle",
            "what is an image of a cat?",
            "i want to create a python script",
            "can you fix this image upload bug?",
            "hello there",
            "create a function that returns an image",
            "draw a diagram of an api endpoint",
            "",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(extract_image_prompt(text))

    def test_chat_stream_routes_image_prompt_to_draw(self):
        bot = LocalDoremonMaster.__new__(LocalDoremonMaster)
        state = {"active_session": "s1", "model": "llama3.2", "sessions": {"s1": {"messages": [], "attachments": []}}}
        bot._get_user_state = lambda _uid: state
        bot._get_stm = lambda _uid, _sid: state["sessions"]["s1"]["messages"]
        bot.save_session = MagicMock()
        bot.draw = MagicMock(return_value=("Generated!", "gen_123.png"))

        events = [json.loads(e) for e in bot.chat_stream("local_user", "i want to create a image of a persian cat.", "s1")]
        bot.draw.assert_called_once_with("a persian cat")
        self.assertEqual(events[0], {"token": "Generated!"})
        self.assertEqual(events[1], {"type": "image", "filename": "gen_123.png", "prompt": "a persian cat"})
        bot.save_session.assert_called_once_with("local_user", "s1")


if __name__ == "__main__":
    unittest.main()
