from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import BertTokenizer
from model import CNNBERT   # import your CNN+BERT class

app = Flask(__name__)
CORS(app)

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = CNNBERT(num_classes=3)
model.load_state_dict(torch.load("./model/cnn_bert.pt", map_location="cpu"))
model.eval()

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text", "")
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    logits = model(inputs["input_ids"], inputs["attention_mask"])
    probs = torch.nn.functional.softmax(logits, dim=-1)
    pred = torch.argmax(probs, dim=1).item()
    
    labels = ["True", "Fake", "Rumor"]
    return jsonify({"label": labels[pred], "confidence": float(probs[0][pred])})

if __name__ == "__main__":
    app.run(port=5000)