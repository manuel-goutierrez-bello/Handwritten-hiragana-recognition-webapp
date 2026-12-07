from django.urls import include, path

# Delegate all application routes to the recognition app.
urlpatterns = [path('', include('recognition.urls'))]
