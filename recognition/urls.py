from django.urls import path
from . import views

# Serve the drawing page and the prediction endpoint
urlpatterns = [path('', views.index, name='index'), path('predict/', views.predict, name='predict')]
