from inference import load_google_model,load_microsoft_model,load_nvidia_model
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io

app = FastAPI(title="Product-Classification-API")

google_clf=load_google_model()




@app.post("/google-model") 
async def predict_google(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")
    predicted_image = google_clf(img)

    return predicted_image[0]






