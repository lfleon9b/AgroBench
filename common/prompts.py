from typing import List, Optional
from typing import List, Optional
import re
# Fixed list of option letters for multiple-choice questions
LETTER = ["A", "B", "C", "D", "E"]

def mcq_prompt(question: str, options: List[str]) -> str:
    """
    Build a multiple-choice prompt string for the model.
    Each option is labeled A–E, followed by an instruction
    to answer only with the letter.
    """
    lines = [question.strip()]
    for i, opt in enumerate(options):
        lines.append(f"{LETTER[i]}. {opt}")
    lines.append("Answer with the option's letter from the given choices directly.")
    return "\n".join(lines)


def letter_from_text(choice: str, options: List[str]) -> Optional[str]:
    """
    Extract a single letter (A–E) from the model's response.
    Handles responses like:
      - "A"
      - "A."
      - "A: ..."
      - "Answer: C"
      - "C. Option text"
    """
    letters = ["A", "B", "C", "D", "E"]
    if not choice:
        return None

    text = choice.strip().upper()

    # Normalize patterns like "A.", "A:", "A -", etc.
    match = re.match(r"^\s*([A-E])[\.\:\-\s]*", text)
    if match:
        return match.group(1)

    # Exact single-letter case
    if text in letters[:len(options)]:
        return text

    # Match option text itself
    for i, opt in enumerate(options):
        if opt.lower() in text.lower():
            return letters[i]

    return None

