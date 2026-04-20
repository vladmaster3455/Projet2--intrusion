import re
import string


def normalize_log(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+\.\d+\.\d+\.\d+", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text
