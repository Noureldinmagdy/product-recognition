from transformers import AutoModelForImageClassification, AutoImageProcessor, pipeline

def load_google_model(device=0):
    model_name = "model_google"

    model = AutoModelForImageClassification.from_pretrained(model_name)
    processor = AutoImageProcessor.from_pretrained(model_name)

    classifier = pipeline(
        "image-classification",
        model=model,
        image_processor=processor,
        device=device
    )
    return classifier


if __name__== "__main__":
    google_clf=load_google_model()

    from datasets import load_from_disk
    foods = load_from_disk("/home/mohamed/Documents/GitHub/Product-Classification-API/data")
    image = foods[0]["image"]

    print(microsoft_clf(image))