"""Text preprocessing shared by the classifier and the frozen encoder."""
import re


def clean_text(text):
    text = text.encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9\s\.,!?;:'\"]", " ", text).lower()
    return text if len(text.strip().split(" ")) > 2 else None
