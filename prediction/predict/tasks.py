import os
import logging
import random
import math
import tempfile
import fcntl
from contextlib import contextmanager
import pandas as pd
from celery import shared_task
from .ml_model import PrimePlotPredictionModel

logger = logging.getLogger(__name__)

AUTONOMOUS_BATCH_SIZE = 10

VALID_SUBCITIES = [
    "Bole",
    "Yeka",
    "Arada",
    "Kirkos",
    "Lideta",
    "Nifas Silk-Lafto",
]

SUBCITY_BOUNDS = {
    "Bole": {"lat_min": 9.000, "lat_max": 9.040, "lon_min": 38.760, "lon_max": 38.820},
    "Yeka": {"lat_min": 9.040, "lat_max": 9.090, "lon_min": 38.730, "lon_max": 38.810},
    "Arada": {"lat_min": 9.020, "lat_max": 9.060, "lon_min": 38.700, "lon_max": 38.760},
    "Kirkos": {"lat_min": 9.000, "lat_max": 9.030, "lon_min": 38.700, "lon_max": 38.760},
    "Lideta": {"lat_min": 8.950, "lat_max": 9.030, "lon_min": 38.650, "lon_max": 38.730},
    "Nifas Silk-Lafto": {"lat_min": 8.950, "lat_max": 9.030, "lon_min": 38.650, "lon_max": 38.720},
}

def _clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def _as_float(value, default=0.0):
    try:
        parsed = float(value)
        if not math.isfinite(parsed):
            return float(default)
        return parsed
    except (TypeError, ValueError):
        return float(default)


def _as_int(value, default=0):
    safe = _as_float(value, default)
    return int(round(safe))


@contextmanager
def _file_lock(lock_path, blocking=True):
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with open(lock_path, "a+") as lock_file:
        flags = fcntl.LOCK_EX
        if not blocking:
            flags |= fcntl.LOCK_NB
        try:
            fcntl.flock(lock_file.fileno(), flags)
            yield True
        except BlockingIOError:
            yield False
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _atomic_write_csv(dataframe, target_path):
    directory = os.path.dirname(target_path)
    os.makedirs(directory, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=directory, suffix=".tmp") as temp_file:
        temp_path = temp_file.name
    try:
        dataframe.to_csv(temp_path, index=False)
        os.replace(temp_path, target_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def _infer_sub_city_from_coordinates(lat, lon):
    if 9.000 <= lat <= 9.040 and 38.760 <= lon <= 38.820:
        return "Bole"
    if 9.040 <= lat <= 9.090 and 38.730 <= lon <= 38.810:
        return "Yeka"
    if 9.020 <= lat <= 9.060 and 38.700 <= lon <= 38.760:
        return "Arada"
    if 9.000 <= lat <= 9.030 and 38.700 <= lon <= 38.760:
        return "Kirkos"
    if 8.950 <= lat <= 9.030 and 38.650 <= lon <= 38.730:
        return "Lideta"
    return "Bole"


def _sanitize_sub_city(value):
    city = str(value).strip() if value is not None else ""
    if not city or city.lower() in {"nan", "none", "null", "unknown"}:
        return random.choice(VALID_SUBCITIES)
    if city in VALID_SUBCITIES:
        return city
    return random.choice(VALID_SUBCITIES)


def _sample_coordinate_in_sub_city(sub_city):
    bounds = SUBCITY_BOUNDS[sub_city]
    lat = random.uniform(bounds["lat_min"], bounds["lat_max"])
    lon = random.uniform(bounds["lon_min"], bounds["lon_max"])
    return lat, lon


def _normalize_sub_city_with_coordinates(value, lat, lon):
    city = _sanitize_sub_city(value)
    if city in VALID_SUBCITIES:
        return city
    return _infer_sub_city_from_coordinates(lat, lon)

@shared_task
def update_addis_csv_task():
    """
    Appends a new observation to the advanced Addis dataset using 'jittering' 
    (taking an existing row and modifying it slightly to keep data realistic).
    """
    try:
        model = PrimePlotPredictionModel()
        data_path = model.data_path
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found at {data_path}")

        data_lock_path = f"{data_path}.lock"
        with _file_lock(data_lock_path, blocking=True):
            dataframe = pd.read_csv(data_path)

            if dataframe.empty:
                raise ValueError("Dataset is empty and cannot be updated")

            # 1. Sample an existing real-world row to use as a base (Seed)
            seed_row = dataframe.sample(n=1).iloc[0].to_dict()

            seed_sub_city = _sanitize_sub_city(seed_row.get("sub_city"))
            sampled_lat, sampled_lon = _sample_coordinate_in_sub_city(seed_sub_city)

            bank_atm_density = _as_int(seed_row.get("bank_atm_density"), 0)
            office_density = _as_int(seed_row.get("office_density"), 0)
            hotel_count = _as_int(seed_row.get("hotel_count"), 0)
            supermarket_count = _as_int(seed_row.get("supermarket_count"), 0)
            school_density = _as_int(seed_row.get("school_density"), 0)
            construction_site_count = _as_int(seed_row.get("construction_site_count"), 0)

            healthcare_proximity = _as_float(seed_row.get("healthcare_proximity"), 1000.0)
            dist_to_city_center = _as_float(seed_row.get("dist_to_city_center"), 10000.0)
            industrial_zone_dist = _as_float(seed_row.get("industrial_zone_dist"), 2500.0)
            green_space_area = _as_float(seed_row.get("green_space_area"), 0.0)

            # 2. Create an updated row by 'jittering' the 10 numeric features
            updated_row = {
                "bank_atm_density": _clamp(bank_atm_density + random.randint(-2, 2), 0, 50),
                "office_density": _clamp(office_density + random.randint(-5, 5), 0, 150),
                "hotel_count": _clamp(hotel_count + random.randint(-1, 1), 0, 30),
                "supermarket_count": _clamp(supermarket_count + random.randint(-1, 1), 0, 20),
                "school_density": _clamp(school_density + random.randint(-1, 1), 0, 25),
                "construction_site_count": _clamp(construction_site_count + random.randint(-1, 1), 0, 15),
                
                # Distance features (Float jitter)
                "healthcare_proximity": _clamp(healthcare_proximity + random.uniform(-200, 200), 50, 10000),
                "dist_to_city_center": _clamp(dist_to_city_center + random.uniform(-500, 500), 0, 20000),
                "industrial_zone_dist": _clamp(industrial_zone_dist + random.uniform(-500, 500), 500, 25000),
                "green_space_area": _clamp(green_space_area + random.uniform(-1000, 1000), 0, 500000),
                
                # Keep generated point inside known Addis sub-city bounds
                "lat": sampled_lat,
                "lon": sampled_lon,
            }

            if "sub_city_code" in dataframe.columns:
                updated_row["sub_city_code"] = _as_int(seed_row.get("sub_city_code"), 1)

            updated_row["sub_city"] = seed_sub_city

            # 3. Apply the 'Prime' labeling logic 
            # (Using the commercial score logic we used in the Colab script)
            commercial_score = (
                updated_row["bank_atm_density"] + 
                updated_row["office_density"] + 
                updated_row["hotel_count"] + 
                updated_row["supermarket_count"]
            )
            
            # We assume a score of 15+ makes it a Prime Hub
            updated_row["is_prime_location"] = 1 if commercial_score >= 15 else 0

            # 4. Append and maintain size limit
            new_row_df = pd.DataFrame([updated_row])
            dataframe = pd.concat([dataframe, new_row_df], ignore_index=True)

            if "sub_city" in dataframe.columns:
                dataframe["sub_city"] = dataframe.apply(
                    lambda row: _normalize_sub_city_with_coordinates(
                        row.get("sub_city"),
                        _as_float(row.get("lat"), 9.03),
                        _as_float(row.get("lon"), 38.75),
                    ),
                    axis=1,
                )

            if len(dataframe) > 10000:  # Keep up to 10k rows
                dataframe = dataframe.tail(10000).reset_index(drop=True)

            _atomic_write_csv(dataframe, data_path)

        logger.info("Advanced dataset updated successfully. Total rows: %s", len(dataframe))
        return {
            "success": True,
            "rows": len(dataframe),
            "new_row_type": "Prime" if updated_row["is_prime_location"] == 1 else "Residential"
        }

    except Exception as e:
        logger.error("Dataset update failed: %s", str(e))
        return {"success": False, "error": str(e)}

@shared_task
def retrain_model_task():
    """
    Scheduled task to retrain the Addis Urban Intelligence model.
    """
    try:
        logger.info("Starting scheduled Urban Intelligence model retraining...")
        
        model = PrimePlotPredictionModel()
        training_result = model.train_model()
        
        if "error" in training_result:
            raise ValueError(training_result["error"])

        logger.info(f"Retraining complete. Accuracy: {training_result['accuracy']:.4f}")
        
        return {
            'success': True,
            'accuracy': training_result['accuracy'],
            'timestamp': training_result['timestamp']
        }
        
    except Exception as e:
        logger.error(f"Scheduled retraining failed: {str(e)}")
        return {'success': False, 'error': str(e)}


@shared_task(name='predict.tasks.autonomous_city_cycle_task')
def autonomous_city_cycle_task(batch_size=AUTONOMOUS_BATCH_SIZE, requeue=True):
    """
    Continuous autonomous cycle:
    1) Generate `batch_size` new points quickly
    2) Retrain model immediately
    3) Requeue itself to continue the cycle
    """
    try:
        model = PrimePlotPredictionModel()
        cycle_lock_path = f"{model.data_path}.cycle.lock"
        with _file_lock(cycle_lock_path, blocking=False) as lock_acquired:
            if not lock_acquired:
                logger.info("Autonomous cycle skipped because another cycle is already running.")
                return {
                    "success": True,
                    "mode": "autonomous-cycle",
                    "skipped": True,
                    "reason": "another-cycle-running",
                }

            update_results = []
            safe_batch_size = max(1, int(batch_size))

            for _ in range(safe_batch_size):
                update_results.append(update_addis_csv_task())

            retrain_result = retrain_model_task()

            if requeue:
                wait_seconds = int(os.getenv("AUTONOMOUS_CYCLE_WAIT_SECONDS", "20"))
                # key fix: delay next cycle
                autonomous_city_cycle_task.apply_async(
                    kwargs={"batch_size": batch_size, "requeue": True},
                    countdown=wait_seconds
                )

            return {
                "success": True,
                "mode": "autonomous-cycle",
                "batch_size": safe_batch_size,
                "updated_success_count": sum(1 for result in update_results if result.get("success")),
                "retrain_result": retrain_result,
            }
    except Exception as error:
        logger.error("Autonomous cycle failed: %s", str(error))
        return {"success": False, "error": str(error), "mode": "autonomous-cycle"}


@shared_task(name='predict.tasks.retrain_diabetes_model')
def retrain_diabetes_model():
    """Backward-compatible alias for legacy Celery beat task name."""
    return retrain_model_task()