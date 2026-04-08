import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/Housing.csv"
MODEL_PATH = "model.pkl"
TARGET_COLUMN = "price"


def train_and_save_model() -> None:
	df = pd.read_csv(DATA_PATH)

	X = df.drop(columns=[TARGET_COLUMN])
	y = df[TARGET_COLUMN]

	numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
	categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

	preprocessor = ColumnTransformer(
		transformers=[
			("num", StandardScaler(), numeric_cols),
			("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
		]
	)

	model = Pipeline(
		steps=[
			("preprocessor", preprocessor),
			("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
		]
	)

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.2, random_state=42
	)

	model.fit(X_train, y_train)

	y_pred = model.predict(X_test)
	mae = mean_absolute_error(y_test, y_pred)
	rmse = mean_squared_error(y_test, y_pred) ** 0.5
	r2 = r2_score(y_test, y_pred)

	artifact = {
		"model": model,
		"feature_columns": X.columns.tolist(),
		"numeric_columns": numeric_cols,
		"categorical_columns": categorical_cols,
		"categorical_options": {
			col: sorted(df[col].dropna().astype(str).unique().tolist())
			for col in categorical_cols
		},
	}

	with open(MODEL_PATH, "wb") as f:
		pickle.dump(artifact, f)

	print("Model saved to model.pkl")
	print(f"MAE: {mae:,.2f}")
	print(f"RMSE: {rmse:,.2f}")
	print(f"R2 Score: {r2:.4f}")


if __name__ == "__main__":
	train_and_save_model()