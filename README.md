# Titanic Survival App

A beginner-friendly Streamlit practice project.

## 1. Add the dataset
Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data).
Place `train.csv` in this project folder, beside `app.py` and `train_model.py`.

## 2. Open in VS Code
Open this folder in VS Code, then choose **Terminal → New Terminal**.

## 3. Create and activate a virtual environment (Windows)
```bash
python -m venv .venv
.venv\Scripts\activate
```

## 4. Install libraries
```bash
pip install -r requirements.txt
```

## 5. Train the model
```bash
python train_model.py
```
This creates `models/titanic.joblib`.

## 6. Run the app
```bash
streamlit run app.py
```
Streamlit will print a local URL, usually http://localhost:8501.

## Files
- `app.py`: EDA metrics, two chart tabs, and prediction form.
- `train_model.py`: trains and evaluates the Random Forest model.
- `requirements.txt`: required Python libraries.
- `models/`: where the trained model is saved.
- `train.csv`: add this from Kaggle; it is not included in this ZIP.
