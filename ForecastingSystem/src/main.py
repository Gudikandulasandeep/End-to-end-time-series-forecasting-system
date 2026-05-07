from fastapi import FastAPI  # 1. Import the tool
import joblib
import os

app = FastAPI()              # 2. CREATE the 'app' variable HERE (This was missing or too low)

@app.get("/")                # 3. Now you can use it
def home():
    return {"message": "API is working!"}

@app.get("/forecast/{state}")
def get_forecast(state: str):
    return {"state": state, "msg": "Ready to forecast"}
