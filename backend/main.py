from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
from model import Model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = Model()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

iris_names = ["Iris-Setosa", "Iris-Versicolor", "Iris-Virginica"]

@app.get("/predict")
def predict(sepal_length: float, 
            sepal_width: float, 
            petal_length: float, 
            petal_width: float
            ):

    values = torch.tensor([sepal_length, 
                           sepal_width,
                           petal_length,
                           petal_width],
                          dtype=torch.float32,
                          )

    with torch.no_grad():
        out = model(values)

        probs = F.softmax(out, dim=0)
        probs_list = probs.tolist()
        pred_idx = int(torch.argmax(probs).item())

        fc1_weights = model.fc1.weight               
        importance_vec = torch.sum(torch.abs(fc1_weights), dim=0)
        importance_list = importance_vec.tolist()
        total = float(sum(importance_list)) or 1.0
        importance_norm = [float(x / total) for x in importance_list]

    return {
            "prediction": iris_names[pred_idx],
            "probabilities": {
                "setosa": probs_list[0],
                "versicolor": probs_list[1],
                "virginica": probs_list[2]
            },
            "feature_importance": {
                "sepal_length": importance_norm[0],
                "sepal_width": importance_norm[1],
                "petal_length": importance_norm[2],
                "petal_width": importance_norm[3],
            },
        }

@app.get("/")
def home():
    return {"message": "API funcionando correctamente 🚀"}
