import os
from django.core.asgi import get_asgi_application

# Expose the Django application to compatible servers.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'hiragana_web.settings')
application = get_asgi_application()
