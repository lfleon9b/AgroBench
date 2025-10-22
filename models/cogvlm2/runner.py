import torch
import gc
from typing import List, Optional
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.registry import register, BaseRunner

# Register name: "cogvlm2"
@register("cogvlm2")
class CogVLM2Runner(BaseRunner):
    """
    Inference runner for THUDM/cogvlm2-llama3-chat-19B.
    - Accepts a PIL Image and a MCQ (question + options) as input.
    - Builds conversation inputs using model-provided helper.
    - Returns raw text output; the framework handles letter extraction.
    """

    def __init__(
        self,
        model: str = "THUDM/cogvlm2-llama3-chat-19B",
        max_new_tokens: int = 64,
        pad_token_id: int = 128002,   # llama3 pad token id commonly used
        dtype_auto: bool = True,
    ):
        # Select device & dtype
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype_auto and torch.cuda.is_available():
            major_cc = torch.cuda.get_device_capability()[0]
            self.torch_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        else:
            self.torch_dtype = torch.float16

        # Load tokenizer/model (remote code is required by CogVLM2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model,
            trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=self.torch_dtype,
            trust_remote_code=True,
        ).to(self.device).eval()

        self.max_new_tokens = max_new_tokens
        self.pad_token_id = pad_token_id

    def _build_query(self, question: str, options: List[str]) -> str:
        """
        Build a single-turn MCQ query for the model.
        The evaluation framework already ensures a separate prompt string,
        but CogVLM2 expects a 'query' text; we mirror mcq_prompt here.
        """
        lines = [question.strip()]
        for i, opt in enumerate(options):
            lines.append(f"{chr(65+i)}. {opt}")
        lines.append("Answer with the option's letter from the given choices directly.")
        return "\n".join(lines)

    def predict(self, question: str, options: List[str], pil_image: Image.Image) -> str:
        """
        Perform a single forward pass and decode the response.
        - Inputs:
            question (str), options (List[str]), pil_image (PIL.Image)
        - Returns:
            response (str)
        """
        try:
            query = self._build_query(question, options)

            # Build model inputs (CogVLM2 helper). We always pass an image in our eval loop.
            input_by_model = self.model.build_conversation_input_ids(
                self.tokenizer,
                query=query,
                history=[],
                images=[pil_image],
                template_version="chat"
            )

            inputs = {
                "input_ids":       input_by_model["input_ids"].unsqueeze(0).to(self.device),
                "token_type_ids":  input_by_model["token_type_ids"].unsqueeze(0).to(self.device),
                "attention_mask":  input_by_model["attention_mask"].unsqueeze(0).to(self.device),
                "images":          [[input_by_model["images"][0].to(self.device).to(self.torch_dtype)]],
            }

            gen_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id":   self.pad_token_id,
            }

            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
                # Slice off the prompt tokens
                gen_only = outputs[:, inputs["input_ids"].shape[1]:]
                text = self.tokenizer.decode(gen_only[0], skip_special_tokens=True)

            # Cleanup per-call buffers (defensive)
            del inputs, outputs, input_by_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            # The framework will convert this text -> letter (A–E)
            result = text.strip()
            return result if result else "[Error] Empty response"
        
        except Exception as e:
            return f"[Error] {e}"
