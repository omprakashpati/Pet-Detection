import os
import torch
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, render_template
import requests

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load model and labels
model = models.resnet50(pretrained=True)
model.eval()
labels = requests.get("https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt").text.splitlines()

# Image transform
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No file uploaded", 400

    file = request.files['image']
    if file.filename == '':
        return "No selected file", 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Process image
    img = Image.open(filepath).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)

    top5 = torch.topk(probs, 5)
    results = [(labels[i], float(probs[i])) for i in top5.indices]

    return render_template('result.html', image_path=filepath, results=results)

if __name__ == '__main__':
    app.run(debug=True)
