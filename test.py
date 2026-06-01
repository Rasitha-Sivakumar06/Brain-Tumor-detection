from utils.predict import predict_image

label, confidence = predict_image("sample.jpg")

print("Prediction:", label)
print("Confidence:", confidence)