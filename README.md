Iris Classifier 

This repo contains both the frontend and backend of my Iris Classifier project.

I originally had them in separate repositories because I deployed them independently (backend on Railway/Render and frontend on Vercel).
Then I merged everything into this repo to keep the project in one place.

Old repos:

Backend: https://github.com/fckyeslol/iris-backend
Frontend: https://github.com/fckyeslol/iris-frontend
Overview

This is a simple AI web app that predicts the species of an Iris flower based on:

Sepal length
Sepal width
Petal length
Petal width

It returns:

The predicted class
The probabilities for each species

Classes:

Iris-setosa
Iris-versicolor
Iris-virginica
Project Structure
backend/    # FastAPI + PyTorch model
frontend/   # HTML, CSS, JS interface
Backend

Built with PyTorch + FastAPI.

Model
4 input features
2 hidden layers (8 → 9 neurons)
3 output classes
Trained with CrossEntropyLoss + Adam

The trained model is loaded from model.pt.

API

Main endpoint:

GET /predict

Example:

/predict?sepal_length=5.1&sepal_width=3.5&petal_length=1.4&petal_width=0.2
How it Works
Receives flower features
Runs the model
Returns prediction as JSON
Run Backend Locally
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
Frontend

Built with HTML, CSS, and JavaScript.

How it Works
User inputs flower features
Sends request to backend API
Displays prediction + probabilities
Deployment
Backend → Railway / Render
Frontend → Vercel
Notes
Everything is now in one repo for simplicity
Frontend and backend are still deployed separately
