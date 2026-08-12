import joblib
import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class PrimePlotPredictionModel:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(base_dir, "ml_model.joblib")
        
        self.numeric_feature_columns = [
            "bank_atm_density",
            "office_density",
            "hotel_count",
            "supermarket_count",
            "healthcare_proximity",
            "school_density",
            "dist_to_city_center",
            "industrial_zone_dist",
            "green_space_area",
            "construction_site_count"
        ]
        
        # 2. CATEGORICAL FEATURE
        self.categorical_feature_columns = ["sub_city"]
        
        self.feature_columns = self.numeric_feature_columns + self.categorical_feature_columns

        # Updated path for the Advanced Dataset
        self.data_path = os.path.join(base_dir, "data", "addis_prime_data_advanced.csv")
        self.model = None

        if not os.path.exists(self.data_path):
            logger.warning(f"Advanced dataset not found at '{self.data_path}'. Use the Colab script to generate it.")

    def _normalize_dataset_columns(self, dataframe):
        """
        Maps CSV headers to internal feature names.
        """
        rename_map = {
            "is_prime_location": "target",
            "sub_city_code": "sub_city"
        }
        return dataframe.rename(columns=rename_map)

    def _normalize_sub_city(self, dataframe):
        """
        Maps numeric sub_city_codes (1-11) to Addis Ababa Sub-City names.
        """
        if "sub_city" not in dataframe.columns:
            return pd.Series(["Unknown"] * len(dataframe), index=dataframe.index)

        sub_city_series = dataframe["sub_city"]

        if pd.api.types.is_numeric_dtype(sub_city_series):
            city_map = {
                1: "Bole", 2: "Arada", 3: "Yeka", 4: "Kirkos", 5: "Lideta",
                6: "Nifas Silk-Lafto", 7: "Kolfe Keranio", 8: "Akaky Kaliti",
                9: "Gullele", 10: "Addis Ketema", 11: "Bole Bulbula"
            }
            numeric_codes = pd.to_numeric(sub_city_series, errors="coerce")
            return numeric_codes.round().astype("Int64").map(city_map).fillna("Unknown")

        return sub_city_series.fillna("Unknown").astype(str).str.strip().str.title()

    def train_model(self):
        """
        Trains the Logistic Regression model using the Advanced Dataset.
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")
            
        df = pd.read_csv(self.data_path)
        df = self._normalize_dataset_columns(df)
        df["sub_city"] = self._normalize_sub_city(df)

        if "target" not in df.columns:
            raise ValueError("Dataset is missing required target column: target")

        for column in self.numeric_feature_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        df["target"] = pd.to_numeric(df["target"], errors="coerce")

        required_columns = self.numeric_feature_columns + ["target"]
        df = df.dropna(subset=required_columns)
        if df.empty:
            raise ValueError("Dataset has no valid rows after cleaning non-finite values.")

        # Ensure all required features are present in the CSV
        missing_cols = [c for c in self.feature_columns if c not in df.columns and c != "sub_city"]
        if missing_cols:
            raise ValueError(f"Dataset is missing required columns: {missing_cols}")

        X = df[self.feature_columns]
        y = df["target"].astype(int)

        if y.nunique() < 2:
            return {"error": "Target column must have at least 2 classes (0 and 1)."}

        # Split and Stratify
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Preprocessing Pipeline
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.numeric_feature_columns),
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_feature_columns),
            ]
        )

        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, solver="lbfgs")),
            ]
        )
        
        self.model.fit(X_train, y_train)

        # Evaluate
        accuracy = accuracy_score(y_test, self.model.predict(X_test))
        
        # Save artifacts
        joblib.dump(self.model, self.model_path)

        return {
            "accuracy": accuracy, 
            "training_size": len(df), 
            "timestamp": datetime.now().isoformat()
        }

    def _ensure_artifacts_loaded(self):
        if self.model is None and os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)

        if self.model is None:
            logger.info("Model artifacts missing. Bootstrapping training.")
            self.train_model()

    def predict(self, 
                bank_atm_density, office_density, hotel_count, 
                supermarket_count, healthcare_proximity, school_density, 
                dist_to_city_center, industrial_zone_dist, green_space_area, 
                construction_site_count, sub_city="Unknown"):
        """
        Receives 10 advanced features and returns an Urban Intelligence prediction.
        """
        self._ensure_artifacts_loaded()

        input_data = pd.DataFrame(
            [[
                bank_atm_density,
                office_density,
                hotel_count,
                supermarket_count,
                healthcare_proximity,
                school_density,
                dist_to_city_center,
                industrial_zone_dist,
                green_space_area,
                construction_site_count,
                str(sub_city).strip().title() if sub_city else "Unknown",
            ]],
            columns=self.feature_columns,
        )

        pred = self.model.predict(input_data)[0]
        proba = self.model.predict_proba(input_data)[0]
        prediction_probability = float(proba[1])

        return {
            "prediction": int(pred),
            "prediction_probability": prediction_probability,
            "class_name": "Prime Commercial Hub" if pred == 1 else "Quiet Residential Zone",
            "result_text": "High Potential Business Plot" if pred == 1 else "Residential/Quiet Zone",
            "probability_prime": prediction_probability,
            "probability_quiet": float(proba[0]),
        }

    def get_model_info(self):
        model_exists = os.path.exists(self.model_path)
        dataset_size = len(pd.read_csv(self.data_path)) if os.path.exists(self.data_path) else 0
        return {"model_trained": model_exists, "dataset_size": dataset_size}

if __name__ == "__main__":
    model = PrimePlotPredictionModel()
    try:
        result = model.train_model()
        print("Training complete:", result)
    except Exception as e:
        print("Training failed:", e)