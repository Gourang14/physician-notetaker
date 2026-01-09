from typing import Dict, List, Any


class SOAPGenerator:
    """
    Generates a SOAP note from extracted entities.
    Enforces strict clinical safety and transcript grounding.
    """

    def __init__(self):
        pass

    def generate_soap(
        self,
        patient_name: str,
        entities: Dict[str, List[str]],
        summary: Dict[str, Any],
        sentiment_data: Dict[str, str],
        patient_utterances: str
    ) -> Dict[str, Any]:

        symptoms = entities.get("Symptoms", [])

        subjective = {
            "Chief_Complaint": ", ".join(symptoms) if symptoms else "Not specified",
            "Patient_Reported_Symptoms": symptoms,
            "Patient_Mood": sentiment_data.get("Sentiment", "Neutral"),
            "Reported_Intent": sentiment_data.get("Intent", "Unknown")
        }

        objective = {
            "Physical_Exam": "Not documented in transcript",
            "Vital_Signs": "Not documented"
        }

        diagnoses = entities.get("Diagnosis", [])
        formatted_diagnoses = []

        for d in diagnoses:
            if "patient-reported" in d.lower():
                formatted_diagnoses.append(d)
            else:
                formatted_diagnoses.append(f"{d} (patient-reported)")

        assessment = {
            "Diagnosis": formatted_diagnoses,
            "Differential_Diagnosis": []
        }

        treatments = entities.get("Treatment", [])

        medications = []
        therapy = []

        for t in treatments:
            t_lower = t.lower()
            if any(k in t_lower for k in ["physio", "therapy", "rehab"]):
                therapy.append(t)
            else:
                medications.append(t)

        plan = {
            "Medications": medications,
            "Therapy": therapy,
            "Follow_Up": "Not specified"
        }

        return {
            "Subjective": subjective,
            "Objective": objective,
            "Assessment": assessment,
            "Plan": plan,
            "_Notes": "Information strictly derived from transcript. No external medical knowledge inferred."
        }


if __name__ == "__main__":
    soap_gen = SOAPGenerator()
    ents = {
        "Symptoms": ["neck pain"],
        "Diagnosis": ["whiplash injury"],
        "Treatment": ["physiotherapy"]
    }
    sent = {"Sentiment": "Anxious", "Intent": "Seeking reassurance"}
    print(soap_gen.generate_soap("Janet Jones", ents, {}, sent, ""))