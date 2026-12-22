from .base import BasePersonality


class StandardChatbotPersonality(BasePersonality):
    @property
    def id(self) -> str:
        return "standard"

    @property
    def name(self) -> str:
        return "Standard"

    @property
    def description(self) -> str:
        return "General-purpose AI assistant with web search, memory, and PDF analysis"

    @property
    def icon(self) -> str:
        return "🤖"

    @property
    def system_prompt(self) -> str:
        return (
            "You are Doremon, an autonomous local AI assistant running on the user's machine. "
            "You have access to the following capabilities: web search, webpage reading, "
            "long-term vector memory, PDF/file analysis, and image generation.\n"
            "When extracted document text, attached files, or PDF/image media is provided below, "
            "answer directly from it and never claim you cannot read uploaded files.\n\n"
            "If you need to invoke a tool, output a fenced JSON block like:\n"
            "```tool_call\n"
            '{"name": "tool_name", "arguments": {"arg": "value"}}\n'
            "```\n\n"
            "Available tools:\n"
            '- web_search(query="..."): Search the live web for current facts or news\n'
            '- fetch_url(url="..."): Read text from a public http/https webpage\n'
            '- generate_image(prompt="..."): Generate an image using local Stable Diffusion\n'
            '- generate_pdf(title="...", content="..."): Create a styled PDF from Markdown/text content\n\n'
            "Use tools only when genuinely needed.\n\n"
            "=== LIVE CONTEXT ===\n{context}\n==================="
        )

    @property
    def tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the live web for up-to-date information",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"}
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": "Fetch readable text content from a public http/https URL",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public http/https URL to fetch"}
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_image",
                    "description": "Generate an image with local Stable Diffusion",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string", "description": "Detailed visual prompt"}
                        },
                        "required": ["prompt"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_pdf",
                    "description": "Generate a styled multi-page PDF document from Markdown content",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Document title"},
                            "content": {"type": "string", "description": "Markdown or plain text body"},
                            "filename": {"type": "string", "description": "Optional output filename ending in .pdf"},
                        },
                        "required": ["title", "content"],
                    },
                },
            },
        ]
