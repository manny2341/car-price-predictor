# Car Price Predictor

A machine learning web app that predicts the price of a car based on its make, colour, number of doors, and odometer reading.

Built as **Project 2** of a 4-project Machine Learning series using the [Zero to Mastery ML course](https://github.com/mrdbourke/zero-to-mastery-ml) as a learning foundation.

---

## What It Does

- Takes 4 car inputs (make, colour, doors, odometer)
- Handles missing data automatically using a Scikit-Learn Pipeline
- Uses a trained **Random Forest Regressor** to predict the car price
- Displays the estimated price in a clean result banner

---

## Model Performance

| Metric | Score |
|---|---|
| Algorithm | Random Forest Regressor (inside Pipeline) |
| Data | Car sales dataset with missing values |
| R² Score | ~0.80+ |
| Mean Absolute Error | ~$2,500 |

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Scikit-Learn | ML model + Pipeline + Imputer + Encoder |
| Pandas & NumPy | Data handling |
| Flask | Web server |
| HTML & CSS | Frontend UI |
| Joblib | Saving/loading the model |

---

## How to Run

### 1. Install dependencies
```bash
pip install flask scikit-learn pandas numpy joblib
```

### 2. Train the model
```bash
python3 train_model.py
```

### 3. Start the web app
```bash
python3 app.py
```

### 4. Open in browser
```
http://127.0.0.1:5000
```

---

## Project Files

```
car-price-predictor/
├── train_model.py       # Downloads data, trains and saves the model pipeline
├── app.py               # Flask web server
├── model.joblib         # Saved trained pipeline (generated after training)
├── templates/
│   └── index.html       # Web page with input form and result
└── static/
    └── style.css        # Styling
```

---

## Input Features

| Feature | Description |
|---|---|
| Make | Car brand (BMW, Honda, Nissan, Toyota) |
| Colour | Car colour (Black, Blue, Green, Red, White) |
| Doors | Number of doors (3, 4, or 5) |
| Odometer (KM) | How many kilometres the car has driven |

---

## Key ML Concepts Used

- **Pipeline** — combines data preprocessing and model into one object
- **SimpleImputer** — fills missing values automatically
- **OneHotEncoder** — converts text (make, colour) into numbers
- **RandomForestRegressor** — predicts the price (a number, not a category)
- **MAE & R²** — metrics used to evaluate regression models

---

## Data Source

[Car Sales Dataset](https://github.com/mrdbourke/zero-to-mastery-ml/blob/master/data/car-sales-extended-missing-data.csv) from the Zero to Mastery ML course.

---

## Part of ML Projects Series

| Project | Description | Status |
|---|---|---|
| Project 1 | Heart Disease Predictor | [Done](https://github.com/manny2341/heart-disease-predictor) |
| Project 2 | Car Price Predictor | Done |
| Project 3 | House Price Predictor | Coming soon |
| Project 4 | Custom Dataset Predictor | Coming soon |
