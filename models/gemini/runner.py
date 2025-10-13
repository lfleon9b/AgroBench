# models/gemini/runner.py
import io
import os
from typing import List
from PIL import Image
from dotenv import load_dotenv

# Use the NEW Google AI Python SDK
# pip install google-genai
from google import genai
from google.genai import types

from common.registry import register, BaseRunner


def _build_mcq_prompt(question: str, options: List[str]) -> str:
    """
    Build a multiple-choice prompt string for the model.
    Each option is labeled A–E, followed by an instruction to answer only with the letter.
    """
    letters = ["A", "B", "C", "D", "E"]
    lines = [question.strip()]
    for i, opt in enumerate(options):
        lines.append(f"{letters[i]}. {opt}")
    lines.append("Answer with the option's letter from the given choices directly.")
    return "\n".join(lines)


@register("gemini")
class GeminiRunner(BaseRunner):
    """
    Runner for Google Gemini using the NEW SDK (google-genai).
    Expects GEMINI_API_KEY in .env (or pass api_key directly).
    """

    def __init__(self, model: str, temperature: float, max_tokens: int):
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")

        # Create the client with an explicit API key
        self.client = genai.Client(api_key=api_key)

        # Model name examples: "gemini-1.5-flash-001", "gemini-1.5-pro-001"
        self.model_name = model

        # Generation settings for the new SDK
        self.generation_config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    def _pil_to_png_bytes(self, img: Image.Image) -> bytes:
        """Convert PIL image to PNG bytes."""
        if img.mode == "RGBA":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def predict(self, question, options, pil_image) -> str:
        prompt = _build_mcq_prompt(question, options)
        img_bytes = self._pil_to_png_bytes(pil_image)
        image_part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")

        try:
            # NEW SDK call signature
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, image_part],  # text + image; order is flexible
                config=self.generation_config,
            )

            # Robust text extraction: prefer resp.text, fallback to parts
            text = ""
            try:
                text = (resp.text or "").strip()
            except Exception:
                pass

            if not text:
                cand = (getattr(resp, "candidates", None) or [None])[0]
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
                text = "\n".join(t.strip() for t in texts if t).strip()

            return text or "[Error] Empty response"

        except Exception as e:
            return f"[Error] {e}"
