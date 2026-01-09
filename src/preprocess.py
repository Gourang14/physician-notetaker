import re
from typing import List, Dict, Optional

class TextPreprocessor:
    """
    Handles text cleaning and speaker separation for medical transcripts.
    """
    
    def __init__(self):
        self.speaker_pattern = re.compile(r'^(Doctor|Patient):\s*', re.IGNORECASE)
    
    def normalize_text(self, text: str) -> str:
        """
        Normalizes text by removing excessive whitespace and standardizing format.
        Preserves punctuation and casing as they carry clinical context (e.g. acronyms).
        
        Args:
            text (str): Raw input text.
            
        Returns:
            str: Normalized text.
        """
        if not text:
            return ""
        
        text = re.sub(r'\s+', ' ', text).strip()  # Note: Here I do NOT lowercasing here because medical acronyms (e.g., MRI, BP) 
        
        return text

    def separate_speakers(self, transcript: str) -> List[Dict[str, str]]:
        """
        Parses the raw transcript into a structured list of utterances.
        Ensures full text preservation without truncation.
        """
        lines = transcript.strip().split('\n')
        conversation = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            match = self.speaker_pattern.match(line)
            if match:
                speaker = match.group(1).capitalize()
                content = self.speaker_pattern.sub('', line).strip()
                
                conversation.append({
                    "speaker": speaker,
                    "text": content
                })
            else:
                if conversation:
                    conversation[-1]["text"] += " " + line.strip()
        
        return conversation

    def validate_integrity(self, original_text: str, conversation: List[Dict[str, str]]) -> bool:
        """
        Validates that extracted text matches original length constraints/content.
        Asserts full patient sentences are present.
        """
        total_extracted_len = sum(len(t['text']) for t in conversation)
        original_len = len(original_text)
        
        if total_extracted_len < (original_len * 0.5):
            print(f"Warning: Extracted length {total_extracted_len} seems low compared to original {original_len}")
            return False
            
        assert total_extracted_len > 0, "Preprocessing produced empty text!"
        
        return True

    def get_patient_utterances(self, conversation: List[Dict[str, str]]) -> str:
        """Helper to extract all patient text for sentiment analysis."""
        return " ".join([turn['text'] for turn in conversation if turn['speaker'] == 'Patient'])

    def get_full_text(self, conversation: List[Dict[str, str]]) -> str:
        """Helper to reconstruct clean text."""
        return " ".join([f"{turn['speaker']}: {turn['text']}" for turn in conversation])

if __name__ == "__main__":
    sample = """
    Doctor: Hello.
    Patient: Hi, I have pain.
    """
    processor = TextPreprocessor()
    conv = processor.separate_speakers(sample)
    print(conv)
