from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import pandas as pd

from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from drf_yasg.utils import swagger_auto_schema

import os
import json
import math
import logging
from urllib import parse, request

import pandas as pd

from .ml_model import PrimePlotPredictionModel
from .tasks import update_addis_csv_task, retrain_model_task, autonomous_city_cycle_task
from .serializers import (
    PrimePlotInputSerializer,
    PrimePlotOutputSerializer,
    LocationFeatureFetchSerializer,
    LocationFeatureResponseSerializer,
    ModelInfoSerializer,
    TrainingResultSerializer,
    QueueRetrainSerializer,
    QueueRetrainResponseSerializer,
)
import logging

logger = logging.getLogger(__name__)


def _haversine_m(lat1, lon1, lat2, lon2):
    radius = 6371000
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    value = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(value))


def _infer_sub_city(latitude, longitude):
    if 9.000 <= latitude <= 9.040 and 38.760 <= longitude <= 38.820:
        return "Bole"
    if 9.040 <= latitude <= 9.090 and 38.730 <= longitude <= 38.810:
        return "Yeka"
    if 9.020 <= latitude <= 9.060 and 38.700 <= longitude:
        return "Kirkos"
    if 8.950 <= latitude <= 9.030 and 38.650 <= longitude <= 38.720:
        return "Nifas Silk-Lafto"
    return "Unknown"


def _build_osm_features(latitude, longitude, radius_m):
    overpass_query = f"""
    [out:json];
    (
      node["amenity"~"bank|atm|hospital|clinic|school|university|college"](around:{radius_m},{latitude},{longitude});
      node["office"](around:{radius_m},{latitude},{longitude});
      node["tourism"="hotel"](around:{radius_m},{latitude},{longitude});
      node["shop"~"supermarket|mall"](around:{radius_m},{latitude},{longitude});
      way["landuse"~"industrial|construction|park|grass"](around:{max(1000, radius_m * 2)},{latitude},{longitude});
    );
    out body;
    """

    encoded = parse.urlencode({"data": overpass_query}).encode("utf-8")
    req = request.Request("https://overpass-api.de/api/interpreter", data=encoded, method="POST")

    with request.urlopen(req, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))

    bank_count = 0
    office_count = 0
    hotel_count = 0
    supermarket_count = 0
    school_count = 0
    construction_count = 0
    industrial_present = False
    green_space_count = 0
    healthcare_distance = 12000.0

    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        amenity = tags.get("amenity")
        if amenity in {"bank", "atm"}:
            bank_count += 1
        if tags.get("office"):
            office_count += 1
        if tags.get("tourism") == "hotel":
            hotel_count += 1
        if tags.get("shop") in {"supermarket", "mall"}:
            supermarket_count += 1
        if amenity in {"school", "university", "college"}:
            school_count += 1
        if tags.get("landuse") == "construction":
            construction_count += 1
        if tags.get("landuse") == "industrial":
            industrial_present = True
        if tags.get("landuse") in {"park", "grass"}:
            green_space_count += 1

        node_lat = element.get("lat")
        node_lon = element.get("lon")
        if amenity in {"hospital", "clinic"} and node_lat and node_lon:
            healthcare_distance = min(healthcare_distance, _haversine_m(latitude, longitude, node_lat, node_lon))

    center_lat, center_lon = 9.03, 38.75
    dist_to_city_center = _haversine_m(latitude, longitude, center_lat, center_lon)

    return {
        "latitude": latitude,
        "longitude": longitude,
        "radius_m": radius_m,
        "sub_city": _infer_sub_city(latitude, longitude),
        "bank_atm_density": bank_count,
        "office_density": office_count,
        "hotel_count": hotel_count,
        "supermarket_count": supermarket_count,
        "healthcare_proximity": round(healthcare_distance if healthcare_distance < 12000 else 8000, 2),
        "school_density": school_count,
        "dist_to_city_center": round(dist_to_city_center, 2),
        "industrial_zone_dist": 1800.0 if industrial_present else 8500.0,
        "green_space_area": float(green_space_count * 1200),
        "construction_site_count": construction_count,
    }


def _build_fallback_features(latitude, longitude, radius_m):
    """Deterministic fallback feature estimation when OSM is unreachable."""
    city_center_distance = _haversine_m(latitude, longitude, 9.03, 38.75)
    urban_score = max(0.0, 1.0 - (city_center_distance / 12000.0))

    bank_atm_density = int(max(0, round(12 * urban_score + 1)))
    office_density = int(max(0, round(25 * urban_score + 2)))
    hotel_count = int(max(0, round(8 * urban_score)))
    supermarket_count = int(max(0, round(6 * urban_score)))
    school_density = int(max(0, round(10 * urban_score + 1)))
    construction_site_count = int(max(0, round(5 * urban_score)))

    return {
        "latitude": latitude,
        "longitude": longitude,
        "radius_m": radius_m,
        "sub_city": _infer_sub_city(latitude, longitude),
        "bank_atm_density": bank_atm_density,
        "office_density": office_density,
        "hotel_count": hotel_count,
        "supermarket_count": supermarket_count,
        "healthcare_proximity": float(max(300.0, 1800.0 - (urban_score * 900.0))),
        "school_density": school_density,
        "dist_to_city_center": round(city_center_distance, 2),
        "industrial_zone_dist": float(max(1500.0, 9000.0 - (urban_score * 3500.0))),
        "green_space_area": float(max(200.0, 2400.0 * (1.0 - urban_score) + 700.0)),
        "construction_site_count": construction_site_count,
    }

def predict_prime_plot_view(request):
    """
    Web form view for prime plot prediction.
    Updated to handle the 10 advanced urban features.
    """
    prediction_result = None
    error_message = None
    
    if request.method == 'POST':
        try:
            # Extracting all 10 numeric features + sub_city from the POST request
            input_data = {
                'bank_atm_density': int(request.POST.get('bank_atm_density', 0)),
                'office_density': int(request.POST.get('office_density', 0)),
                'hotel_count': int(request.POST.get('hotel_count', 0)),
                'supermarket_count': int(request.POST.get('supermarket_count', 0)),
                'healthcare_proximity': float(request.POST.get('healthcare_proximity', 0)),
                'school_density': int(request.POST.get('school_density', 0)),
                'dist_to_city_center': float(request.POST.get('dist_to_city_center', 0)),
                'industrial_zone_dist': float(request.POST.get('industrial_zone_dist', 0)),
                'green_space_area': float(request.POST.get('green_space_area', 0)),
                'construction_site_count': int(request.POST.get('construction_site_count', 0)),
                'sub_city': request.POST.get('sub_city', 'Unknown')
            }
            
            predictor = PrimePlotPredictionModel()
            prediction_result = predictor.predict(**input_data)
            
        except (ValueError, TypeError) as e:
            error_message = "Invalid input. Please check your numerical values."
            logger.error(f"Form validation error: {str(e)}")
        except Exception as e:
            error_message = "Prediction failed. Please try again."
            logger.error(f"Prediction error: {str(e)}")
    
    try:
        predictor = PrimePlotPredictionModel()
        model_info = predictor.get_model_info()
    except Exception as e:
        model_info = {'model_trained': False, 'dataset_size': 0}
        logger.error(f"Error getting model info: {str(e)}")

    return render(request, 'prime_plot.html', {
        'prediction_result': prediction_result,
        'error_message': error_message,
        'model_info': model_info
    })

class PrimePlotAPI(APIView):
    """
    API endpoint for Addis Urban Intelligence prediction
    """
    
    @swagger_auto_schema(
        operation_description="Predict if a location in Addis is a Prime Commercial Hub using 10 advanced urban features",
        request_body=PrimePlotInputSerializer,
        responses={
            200: PrimePlotOutputSerializer,
            400: "Invalid input data",
            500: "Prediction failed"
        },
        tags=['Prime Plot Prediction']
    )
    def post(self, request):
        serializer = PrimePlotInputSerializer(data=request.data)
        
        if serializer.is_valid():
            try:
                # Unpack all 11 validated features into the model's predict method
                predictor = PrimePlotPredictionModel()
                result = predictor.predict(**serializer.validated_data)
                
                return Response(result, status=status.HTTP_200_OK)
                
            except Exception as e:
                logger.error(f"API prediction error: {str(e)}")
                return Response(
                    {'error': f'Prediction failed: {str(e)}'},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )
        else:
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


class FetchLocationFeaturesAPI(APIView):
    """
    API endpoint to fetch OSM-derived features for a map-selected coordinate.
    """

    @swagger_auto_schema(
        operation_description="Fetch OSM features for one coordinate and return model-ready urban columns.",
        request_body=LocationFeatureFetchSerializer,
        responses={200: LocationFeatureResponseSerializer, 400: "Invalid coordinate", 500: "Feature fetch failed"},
        tags=['Location Intelligence']
    )
    def post(self, request):
        serializer = LocationFeatureFetchSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        try:
            payload = serializer.validated_data
            features = _build_osm_features(
                latitude=payload["latitude"],
                longitude=payload["longitude"],
                radius_m=payload["radius_m"],
            )
            return Response(features, status=status.HTTP_200_OK)
        except Exception as error:
            payload = serializer.validated_data
            logger.warning("OSM feature fetch failed, using fallback: %s", str(error))
            fallback = _build_fallback_features(
                latitude=payload["latitude"],
                longitude=payload["longitude"],
                radius_m=payload["radius_m"],
            )
            fallback["source"] = "fallback"
            return Response(fallback, status=status.HTTP_200_OK)

class ModelInfoAPI(APIView):
    """
    API endpoint to get the status of the Addis Urban model
    """
    @swagger_auto_schema(
        operation_description="Get information about the current Addis Prime-Plot model",
        responses={200: ModelInfoSerializer},
        tags=['Model Management']
    )
    def get(self, request):
        model = PrimePlotPredictionModel()
        dataset_size = 0
        try:
            if os.path.exists(model.data_path):
                dataset_size = len(pd.read_csv(model.data_path))
        except Exception:
            dataset_size = 0

        return Response(
            {
                "model_trained": os.path.exists(model.model_path),
                "dataset_size": dataset_size,
            },
            status=status.HTTP_200_OK,
        )

class TrainModelAPI(APIView):
    """
    API endpoint to manually trigger retraining on the advanced dataset
    """
    @swagger_auto_schema(
        operation_description="Retrain the model using the latest 'addis_prime_data_advanced.csv'",
        responses={200: TrainingResultSerializer},
        tags=['Model Management']
    )
    def post(self, request):
        try:
            predictor = PrimePlotPredictionModel()
            result = predictor.train_model()
            
            if "error" in result:
                return Response({'success': False, 'message': result['error']}, status=status.HTTP_400_BAD_REQUEST)

            return Response({
                'success': True,
                'message': 'Model trained successfully on advanced dataset',
                'accuracy': result['accuracy'],
                'training_size': result['training_size'],
                'timestamp': result['timestamp']
            }, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response({'success': False, 'message': str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class QueueRetrainAPI(APIView):
    """
    Queue repeated synthetic location updates and schedule retraining after queued updates.
    """

    @swagger_auto_schema(
        operation_description="Queue N location update tasks at a fixed interval, then queue model retraining.",
        request_body=QueueRetrainSerializer,
        responses={200: QueueRetrainResponseSerializer, 400: "Invalid queue request"},
        tags=['Model Management']
    )
    def post(self, request):
        try:
            autonomous_city_cycle_task.delay()
            return Response(
                {
                    "success": True,
                    "message": "Autonomous cycle started: fetch 10 points, retrain, repeat.",
                    "sample_points": 10,
                    "interval_seconds": 0,
                    "retrain_eta_seconds": 0,
                    "mode": "autonomous-cycle",
                },
                status=status.HTTP_200_OK,
            )
        except Exception as queue_error:
            logger.error("Autonomous cycle start failed: %s", str(queue_error))
            return Response(
                {
                    "success": False,
                    "message": "Failed to start autonomous cycle. Ensure Redis + Celery worker are running.",
                    "error": str(queue_error),
                    "mode": "autonomous-cycle-failed",
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )