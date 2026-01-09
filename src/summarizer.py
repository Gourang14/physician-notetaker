from typing import Dict, List, Any

class MedicalSummarizer:
    """
    Generates a structured medical summary from extracted entities.
    Prioritizes template-based generation for safety and accuracy in healthcare.
    """
    
    def __init__(self):
        pass

    def generate_summary(self, 
                         patient_name: str, 
                         entities: Dict[str, List[str]], 
                         keywords: List[str]) -> Dict[str, Any]:
        """
        Constructs a structured JSON summary.
        Strictly strictly adheres to extracted entities. No inference.
        """

        diagnosis = entities.get("Diagnosis", [])
        prognosis = entities.get("Prognosis", [])
        treatment = entities.get("Treatment", [])
        

        if "whiplash injury" in [d.lower() for d in diagnosis]:
            diagnosis = ["Whiplash injury (patient-reported)" if d.lower() == "whiplash injury" else d for d in diagnosis]
            
        summary = {
            "Patient_Name": patient_name,
            "Symptoms": entities.get("Symptoms", []),
            "Diagnosis": diagnosis if diagnosis else [], 
            "Treatment": treatment if treatment else [],   #Here I Ensured empty list if empty
            "Current_Status": None,
            "Prognosis": prognosis[0] if prognosis else None
        }

        if "follow-up" in keywords:
            summary["Current_Status"] = "Follow-up"
            
        return summary

if __name__ == "__main__":
    summ_gen = MedicalSummarizer()
    ents = {
        "Symptoms": ["neck pain"],
        "Diagnosis": ["whiplash"],
        "Treatment": ["ibuprofen"],
        "Prognosis": ["recovery takes time"]
    }
    print(summ_gen.generate_summary("Jane Doe", ents, ["whiplash", "neck"]))
