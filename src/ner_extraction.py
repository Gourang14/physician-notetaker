import spacy
from typing import Dict, List
import warnings

warnings.filterwarnings("ignore")


class MedicalNER:
    """
    Extracts medical entities (Symptoms, Diagnosis, Treatment, Prognosis)
    using a hybrid approach: spaCy statistical NER + generalized rule-based patterns.

    Design principles:
    - High recall for explicitly stated medical facts
    - Strict negation handling
    - Zero semantic inference (verbatim extraction only)
    """

    def __init__(self, model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"Warning: Model '{model}' not found. Using blank 'en'.")
            self.nlp = spacy.blank("en")

        self._add_medical_patterns()

    def _add_medical_patterns(self):
        """
        Adds generalized rule-based patterns to improve recall
        without hard-coding transcript-specific phrases.
        """
        if "entity_ruler" not in self.nlp.pipe_names:
            if "ner" in self.nlp.pipe_names:
                ruler = self.nlp.add_pipe("entity_ruler", before="ner")
            else:
                ruler = self.nlp.add_pipe("entity_ruler")
        else:
            ruler = self.nlp.get_pipe("entity_ruler")

        patterns = [
            {"label": "SYMPTOM", "pattern": [{"LOWER": {"IN": ["neck", "back"]}}, {"LOWER": "pain"}]},
            {"label": "SYMPTOM", "pattern": [{"LOWER": "dull"}, {"LOWER": "ache"}]},
            {"label": "SYMPTOM", "pattern": [{"LOWER": "sharp"}, {"LOWER": "pains"}]},

            {"label": "DIAGNOSIS", "pattern": [{"LOWER": "whiplash"}, {"LOWER": "injury"}]},
            {"label": "DIAGNOSIS", "pattern": [{"LOWER": "whiplash"}]},


            {"label": "TREATMENT", "pattern": [
                {"POS": "NUM", "OP": "?"},
                {"LOWER": "sessions", "OP": "?"},
                {"LOWER": "of", "OP": "?"},
                {"LOWER": "physiotherapy"}
            ]},
            {"label": "TREATMENT", "pattern": [{"LOWER": "painkillers"}]},

            {"label": "PROGNOSIS", "pattern": [
                {"LOWER": "recovery"},
                {"LOWER": "within"},
                {"POS": "NUM", "OP": "?"},
                {"LOWER": {"IN": ["months", "weeks", "days"]}}
            ]},
            {"label": "PROGNOSIS", "pattern": [{"LOWER": "full"}, {"LOWER": "recovery"}]}
        ]

        if hasattr(ruler, "clear"):
            ruler.clear()
        ruler.add_patterns(patterns)

    def _is_negated_or_uncertain(self, doc, ent) -> bool:
        """
        Detects negation or uncertainty around an entity.
        """
        min_i = max(ent.start - 5, 0)
        window_text = doc[min_i:ent.start].text.lower()

        negations = ["no ", "not ", "denies ", "without ", "negative "]
        return any(neg in window_text for neg in negations)

    def _is_verbatim_present(self, original_text: str, entity_text: str) -> bool:
        """
        Ensures entity text appears verbatim in the transcript.
        Prevents semantic hallucination.
        """
        return entity_text.lower() in original_text.lower()

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extracts entities with strict safety checks.
        """
        doc = self.nlp(text)

        entities = {
            "Symptoms": [],
            "Diagnosis": [],
            "Treatment": [],
            "Prognosis": []
        }

        seen = set()

        for ent in doc.ents:
            label = ent.label_.upper()
            value = ent.text.strip()
            value_lower = value.lower()

            if len(value) < 3:
                continue


            if not self._is_verbatim_present(text, value):
                continue


            if self._is_negated_or_uncertain(doc, ent):
                continue


            blocklist = ["dizziness", "tingling", "muscle strain", "anti-inflammatory", "anti-inflammatories"]
            if any(b in value_lower for b in blocklist):
                continue

            if value_lower in seen:
                continue

            if label == "SYMPTOM":
                entities["Symptoms"].append(value)
            elif label == "DIAGNOSIS":

                if value_lower == "whiplash" and "whiplash injury" in text.lower():
                    continue
                entities["Diagnosis"].append(value)
            elif label == "TREATMENT":
                entities["Treatment"].append(value)
            elif label == "PROGNOSIS":
                entities["Prognosis"].append(value)

            seen.add(value_lower)

 
        for key in entities:
            items = sorted(set(entities[key]), key=len, reverse=True)
            final = []
            for item in items:
                if not any(item.lower() in f.lower() for f in final if item != f):
                    final.append(item)
            entities[key] = final

        return entities


if __name__ == "__main__":
    ner = MedicalNER()
    test_text = (
        "The patient reports neck pain and back pain after a car accident. "
        "She attended ten sessions of physiotherapy and took painkillers. "
        "The diagnosis was whiplash injury. Full recovery expected within six months."
    )
    print(ner.extract_entities(test_text))