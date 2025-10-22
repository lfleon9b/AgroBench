import base64, io, os
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI
from common.registry import register, BaseRunner

# モデル登録名: gpt
@register("gpt")
class GPTRunner(BaseRunner):
    def __init__(self, model: str, temperature: float, max_tokens: int, image_detail: str):
        load_dotenv()
        self.client = OpenAI()  
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.image_detail = image_detail

    def _encode_pil_to_base64png(self, img: Image.Image) -> str:
        if img.mode == "RGBA":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def predict(self, question, options, pil_image) -> str:
        b64 = self._encode_pil_to_base64png(pil_image)

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {
                                "type": "text",
                                "text": "\n".join(
                                    [f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)]
                                    + ["Answer with the option's letter from the given choices directly."]
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}",
                                    "detail": self.image_detail,
                                },
                            },
                        ],
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = resp.choices[0].message.content
            return content if content else "[Error] Empty response"
        except Exception as e:
            return f"[Error] {e}"
