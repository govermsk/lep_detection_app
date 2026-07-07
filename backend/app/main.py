from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from app.model_registry import MODEL_REGISTRY
from app.yolo_service   import predict_image


app = FastAPI(
    title       = "LEP Damage Detection API",
    description = "Backend для детекции повреждений и элементов ЛЭП",
    version     = "1"
)

@app.get("/")
def root():
    return {
        "service" : "LEP Damage Detection API",
        "status"  : "ok",
        "docs"    : "/docs",
        "health"  : "/health",
        "models"  : "/models"
    }


@app.get("/health")
def health_check():
    return { "status": "ok" }


@app.get("/models")
def get_models():
    models = []

    for model_name, model_info in MODEL_REGISTRY.items():
        weights_path = model_info["weights_path"]

        models.append({
            "name"          : model_name,
            "title"         : model_info["title"],
            "description"   : model_info["description"],
            "weights_path"  : str(weights_path),
            "weights_exists": weights_path.exists()
        })

    return { "models": models }


@app.post("/predict")
async def predict(
    file       : UploadFile = File(...),
    model_name : str        = Form("fast"),
    conf       : float      = Form(0.25),
    iou        : float      = Form(0.7)
):
    try:
        image_bytes = await file.read()

        result = predict_image(
            image_bytes = image_bytes,
            model_name  = model_name,
            conf        = conf,
            iou         = iou
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code = 500,
            detail      = str(error)
        )
        
