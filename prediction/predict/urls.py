from django.urls import path
from . import views
from .views import ModelInfoAPI

urlpatterns = [
    # Web Interface (The Map Dashboard)
    path('', views.predict_prime_plot_view, name='predict_prime_plot'),
    
    # API Endpoints (Version 1)
    path('api/v1/predict/', views.PrimePlotAPI.as_view(), name='api_predict'),
    path('api/v1/fetch-location/', views.FetchLocationFeaturesAPI.as_view(), name='api_fetch_location'),
    path('api/v1/model/info/', ModelInfoAPI.as_view(), name='model-info'),
    path('api/v1/train/', views.TrainModelAPI.as_view(), name='api_train_model'),
    path('api/v1/train/queue/', views.QueueRetrainAPI.as_view(), name='api_train_queue'),
]