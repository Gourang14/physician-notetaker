import sys
import os
import json

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from preprocess import TextPreprocessor
from ner_extraction import MedicalNER
from keyword_extraction import KeywordExtractor
from summarizer import MedicalSummarizer
from sentiment_intent import SentimentIntentAnalyzer
from soap_generator import SOAPGenerator

def main():
    print("Starting pipeline verification...")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'transcript.txt')
    output_dir = os.path.join(base_dir, 'outputs')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f"Loading transcript from {data_path}...")
    with open(data_path, 'r') as f:
        transcript = f.read()
    
    print("Running Preprocessor...")
    preprocessor = TextPreprocessor()
    conversation = preprocessor.separate_speakers(transcript)
    patient_text = preprocessor.get_patient_utterances(conversation)
    full_clean_text = preprocessor.get_full_text(conversation)
    
    print("Running NER Extraction...")    #NER
    ner = MedicalNER()
    entities = ner.extract_entities(full_clean_text)
    print("Entities found:", list(entities.keys()))

    for category, items in entities.items():
        for item in items:
            assert item.lower() in full_clean_text.lower(), \
                f"Hallucinated entity detected: {item}"

    print("Running Keyword Extraction...")
    kw_extractor = KeywordExtractor()
    keywords = kw_extractor.extract_keywords(patient_text)
    
    print("Generating Medical Summary...")
    summarizer = MedicalSummarizer()
    medical_summary = summarizer.generate_summary("Janet Jones", entities, keywords)
    
    with open(os.path.join(output_dir, 'medical_summary.json'), 'w') as f:
        json.dump(medical_summary, f, indent=2)
        
    print("Running Sentiment Analysis...")
    sentiment_analyzer = SentimentIntentAnalyzer()
    sentiment_result = sentiment_analyzer.analyze(patient_text)
    
    with open(os.path.join(output_dir, 'sentiment_intent.json'), 'w') as f:
        json.dump(sentiment_result, f, indent=2)
        
    print("Generating SOAP Note...")    #SOAP
    soap_gen = SOAPGenerator()
    soap_note = soap_gen.generate_soap("Janet Jones", entities, medical_summary, sentiment_result, patient_text)
    
    with open(os.path.join(output_dir, 'soap_note.json'), 'w') as f:
        json.dump(soap_note, f, indent=2)
        
    print("Pipeline completed successfully! Outputs saved to /outputs.")

if __name__ == "__main__":
    main()
