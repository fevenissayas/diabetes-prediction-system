from rest_framework import serializers


class PrimePlotInputSerializer(serializers.Serializer):
    """
    Input data for the Addis Urban Intelligence ML model.
    Matches the 10 advanced features + sub_city context.
    """
    bank_atm_density = serializers.IntegerField(
        min_value=0, 
        help_text="Number of banks/ATMs within a 500m radius"
    )
    office_density = serializers.IntegerField(
        min_value=0, 
        help_text="Number of office buildings/NGOs within a 500m radius"
    )
    hotel_count = serializers.IntegerField(
        min_value=0, 
        help_text="Number of hotels/guesthouses within a 500m radius"
    )
    supermarket_count = serializers.IntegerField(
        min_value=0, 
        help_text="Number of supermarkets/malls within a 500m radius"
    )
    healthcare_proximity = serializers.FloatField(
        min_value=0, 
        help_text="Distance in meters to the nearest hospital/clinic"
    )
    school_density = serializers.IntegerField(
        min_value=0, 
        help_text="Number of schools/universities within a 500m radius"
    )
    dist_to_city_center = serializers.FloatField(
        min_value=0, 
        help_text="Distance in meters to Meskel Square/Piazza"
    )
    industrial_zone_dist = serializers.FloatField(
        min_value=0, 
        help_text="Distance in meters to the nearest industrial zone (e.g., Akaki)"
    )
    green_space_area = serializers.FloatField(
        min_value=0, 
        help_text="Total square meters of green space/parks within 1km"
    )
    construction_site_count = serializers.IntegerField(
        min_value=0, 
        help_text="Number of active construction sites within a 500m radius"
    )
    sub_city = serializers.ChoiceField(
        choices=[
            "Bole", "Arada", "Yeka", "Kirkos", "Lideta", 
            "Nifas Silk-Lafto", "Kolfe Keranio", "Akaky Kaliti", 
            "Gullele", "Addis Ketema", "Bole Bulbula", "Unknown"
        ],
        default="Unknown",
        help_text="Addis Ababa sub-city context"
    )


class LocationFeatureFetchSerializer(serializers.Serializer):
    latitude = serializers.FloatField(min_value=8.5, max_value=9.3, help_text="Latitude in Addis Ababa bounds")
    longitude = serializers.FloatField(min_value=38.5, max_value=39.1, help_text="Longitude in Addis Ababa bounds")
    radius_m = serializers.IntegerField(min_value=100, max_value=1500, required=False, default=500)


class LocationFeatureResponseSerializer(serializers.Serializer):
    latitude = serializers.FloatField()
    longitude = serializers.FloatField()
    radius_m = serializers.IntegerField()
    sub_city = serializers.CharField()
    bank_atm_density = serializers.IntegerField()
    office_density = serializers.IntegerField()
    hotel_count = serializers.IntegerField()
    supermarket_count = serializers.IntegerField()
    healthcare_proximity = serializers.FloatField()
    school_density = serializers.IntegerField()
    dist_to_city_center = serializers.FloatField()
    industrial_zone_dist = serializers.FloatField()
    green_space_area = serializers.FloatField()
    construction_site_count = serializers.IntegerField()


class PrimePlotOutputSerializer(serializers.Serializer):
    """
    Standardized output for the ML prediction.
    """
    prediction = serializers.IntegerField(
        help_text="0: Quiet Residential Zone, 1: Prime Commercial Hub"
    )
    prediction_probability = serializers.FloatField(
        help_text="Confidence score (0.0 to 1.0) of being a Prime Hub"
    )
    class_name = serializers.CharField(
        help_text="Human-readable classification label"
    )
    result_text = serializers.CharField(
        help_text="Detailed zone interpretation"
    )
    probability_prime = serializers.FloatField(
        help_text="Raw probability for Prime Hub status"
    )
    probability_quiet = serializers.FloatField(
        help_text="Raw probability for Residential status"
    )

class ModelInfoSerializer(serializers.Serializer):
    model_trained = serializers.BooleanField(help_text="Whether the model is trained")
    dataset_size = serializers.IntegerField(help_text="Current dataset size")


class TrainingResultSerializer(serializers.Serializer):
    success = serializers.BooleanField(help_text="Whether training was successful")
    message = serializers.CharField(help_text="Training result message")
    accuracy = serializers.FloatField(help_text="Model accuracy (0.0 - 1.0)")
    training_size = serializers.IntegerField(help_text="Number of records used in training")
    timestamp = serializers.CharField(help_text="ISO formatted training time")


class QueueRetrainSerializer(serializers.Serializer):
    sample_points = serializers.IntegerField(min_value=1, max_value=100, required=False, default=10)
    interval_seconds = serializers.IntegerField(min_value=1, max_value=3600, required=False, default=60)


class QueueRetrainResponseSerializer(serializers.Serializer):
    success = serializers.BooleanField()
    message = serializers.CharField()
    sample_points = serializers.IntegerField()
    interval_seconds = serializers.IntegerField()
    retrain_eta_seconds = serializers.IntegerField()