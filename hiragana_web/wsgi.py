import os
from django.core.wsgi import get_wsgi_application

# Expose the Django application to compatible servers
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'hiragana_web.settings')
application = get_wsgi_application()
