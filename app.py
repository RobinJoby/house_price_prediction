from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
numeric_columns = set(artifact["numeric_columns"])
categorical_columns = artifact["categorical_columns"]
categorical_options = artifact["categorical_options"]

feature_schema = [
    {
        "name": col,
        "type": "number" if col in numeric_columns else "category",
        "options": categorical_options.get(col, []),
    }
    for col in feature_columns
]

@app.route("/")
def home():
    return render_template("index.html", feature_schema=feature_schema)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = {}
        for column in feature_columns:
            raw_value = request.form.get(column, "").strip()
            if column in numeric_columns:
                row[column] = float(raw_value)
            else:
                row[column] = raw_value

        final_df = pd.DataFrame([row], columns=feature_columns)
        prediction = model.predict(final_df)[0]

        return render_template("index.html",
                               prediction_text=f"Estimated Price: {prediction:,.2f}",
                               feature_schema=feature_schema)
    except Exception:
        return render_template("index.html",
                               prediction_text="Invalid input!",
                               feature_schema=feature_schema)

if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))