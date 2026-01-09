from transformers import pipeline
import warnings
from typing import Dict

warnings.filterwarnings("ignore")

class SentimentIntentAnalyzer:
    """
    Analyzes Patient utterances for Sentiment (Anxious, Neutral, Reassured)
    and Intent (Reporting symptoms, Seeking reassurance, Expressing relief)
    using Transformer-based Zero-Shot Classification.
    """
    
    def __init__(self):
        print("Loading Sentiment/Intent Model... (this may take a moment)")
        self.classifier = pipeline("zero-shot-classification", 
                                   model="valhalla/distilbart-mnli-12-1",
                                   framework="pt") 
        
        self.sentiment_labels = ["Anxious", "Neutral", "Reassured"]
        self.intent_labels = ["Reporting symptoms", "Seeking reassurance", "Expressing relief"]

    def analyze(self, patient_text: str) -> Dict[str, str]:
        """
        Classifies the aggregate patient text.
        
        Args:
            patient_text (str): Concatenated text of patient utterances.
            
        Returns:
            Dict[str, str]: { "Sentiment": "...", "Intent": "..." }
        """
        if not patient_text:
            return {"Sentiment": "Neutral", "Intent": "Unknown"}
        
        sent_result = self.classifier(patient_text, self.sentiment_labels, multi_label=False)
        top_sentiment = sent_result['labels'][0]
        
        intent_result = self.classifier(patient_text, self.intent_labels, multi_label=False)
        top_intent = intent_result['labels'][0]
        
        return {
            "Sentiment": top_sentiment,
            "Intent": top_intent
        }

if __name__ == "__main__":
    analyzer = SentimentIntentAnalyzer()
    text = "I'm worried about this pain, is it going to get better?"
    print(analyzer.analyze(text))
