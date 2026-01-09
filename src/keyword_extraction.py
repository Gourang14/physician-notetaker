import spacy
from typing import List

class KeywordExtractor:
    """
    Extracts clinically important phrases (Keywords) from text.
    Uses NLP noun chunks and strict filtering to identify key medical concepts.
    """

    def __init__(self, model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError:
            self.nlp = spacy.blank("en")

    def extract_keywords(self, text: str, top_n: int = 5) -> List[str]:
        """
        Extracts keywords based on noun chunks and filtering.
        Strict filtering for noise, possessives, negations, and non-clinical body parts.
        Limits output to max 5 keywords by default.
        """
        doc = self.nlp(text)
        keywords = []

        stopwords = {
            "doctor", "patient", "morning", "visit", "hi", "feeling",
            "lot", "bit", "hear", "sorry", "way", "week", "weeks",
            "hour", "hours", "time", "s", "relieved", "relief",
            "honest", "honestly", "thing"
        }

        ignore_phrases = {
            "quite a bit",
            "a few hours",
            "last week",
            "follow-up",
            "the pain",
            "this pain"
        }

        body_parts = {
            "shoulders", "arms", "legs", "hands", "feet"
        }

        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()

            if len(chunk_text) < 3:
                continue

            if chunk_text.startswith("no ") or chunk_text.startswith("not ") or " no " in chunk_text:
                continue

            for prefix in ["my ", "the ", "a ", "an ", "this ", "that "]:
                if chunk_text.startswith(prefix):
                    chunk_text = chunk_text[len(prefix):].strip()

            if len(chunk_text) < 3:
                continue

            if chunk_text in stopwords:
                continue
            if chunk_text in ignore_phrases:
                continue

            if chunk_text in body_parts:
                continue

            if any(w in chunk_text for w in ["week", "day", "month", "hour", "minute", "year"]) and "history" not in chunk_text:
                continue

            if chunk_text not in text.lower():
                continue

            keywords.append(chunk_text)

        unique_keywords = sorted(
            set(keywords),
            key=lambda x: (len(x), x),
            reverse=True
        )
        
        final_keywords = []
        for k in unique_keywords:
            if not any(k in other and k != other for other in unique_keywords):
                final_keywords.append(k)

        return final_keywords[:top_n]


if __name__ == "__main__":
    extractor = KeywordExtractor()
    text = "I have a whiplash injury and neck pain."
    print(extractor.extract_keywords(text))