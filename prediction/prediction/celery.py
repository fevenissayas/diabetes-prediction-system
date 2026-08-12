import os
from celery import Celery
from celery.schedules import crontab
from datetime import timedelta

# Set the default Django settings module for the 'celery' program.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'prediction.settings')

app = Celery('prediction')

# Configuration
app.config_from_object('django.conf:settings', namespace='CELERY')

# Load task modules from all registered Django apps.
app.autodiscover_tasks()

# Celery Beat Schedule
app.conf.beat_schedule = {
    'update-addis-urban-grid': {
        'task': 'predict.tasks.update_addis_csv_task',
        'schedule': timedelta(minutes=5), 
    },
    
    'retrain-urban-intelligence-model': {
        'task': 'predict.tasks.retrain_model_task',
        'schedule': crontab(hour=2, minute=0), 
    },
}

app.conf.timezone = 'Africa/Addis_Ababa'

@app.task(bind=True)
def debug_task(self):
    print(f'Request: {self.request!r}')
    