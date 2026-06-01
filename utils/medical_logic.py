def analyze_tumor(label):
    result = {}

    if label == "notumor":
        result["tumor"] = "No Tumor"
        result["cancer"] = "No"
        result["type"] = "None"
        result["precautions"] = "Maintain healthy lifestyle and regular checkups."
    else:
        result["tumor"] = "Tumor Detected"
        result["type"] = label

        if label == "glioma":
            result["cancer"] = "Cancerous"
            result["precautions"] = "Consult oncologist, MRI follow-up, possible surgery/chemotherapy."
        
        elif label == "meningioma":
            result["cancer"] = "Usually Non-Cancerous"
            result["precautions"] = "Monitor growth, surgery if required."
        
        elif label == "pituitary":
            result["cancer"] = "Usually Non-Cancerous"
            result["precautions"] = "Hormone therapy or surgery based on severity."

    return result