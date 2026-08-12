from django.apps import AppConfig
import os
import sys
from django.core.cache import cache


class PredictConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'predict'

    def ready(self):
        if 'runserver' not in sys.argv:
            return
        if os.environ.get('RUN_MAIN') != 'true':
            return
        if os.environ.get('AUTONOMOUS_CYCLE_DISABLE') == '1':
            return

        # Prevent spam: only allow one enqueue every 5 minutes
        lock_key = "predict:autonomous_city_cycle:lock"
        cooldown_seconds = 20

        try:
            if cache.add(lock_key, "1", timeout=cooldown_seconds):
                from .tasks import autonomous_city_cycle_task
                autonomous_city_cycle_task.delay()
        except Exception:
            pass
