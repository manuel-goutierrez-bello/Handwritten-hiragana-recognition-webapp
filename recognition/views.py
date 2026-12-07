########################################################################################################################
########################################################################################################################
# django views for the drawing interface and prediction requests
########################################################################################################################
########################################################################################################################

import logging
from PIL import Image, UnidentifiedImageError
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

# create a logger to record unexpected server errors
logger = logging.getLogger(__name__)

########################################################################################################################
########################################################################################################################
# display the drawing page
# only accept get requests
@require_GET
def index(request):
    # render the html template with csrf protection
    return render(request, 'recognition/index.html')
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
# process the drawing and return predictions
# only accept post requests containing the drawing
@require_POST
def predict(request):
    # retrieve the uploaded image and reject missing files or files larger than 1 mb
    upload = request.FILES.get('image')
    if upload is None or upload.size > 1024 * 1024:
        return JsonResponse({'error': 'Upload a PNG smaller than 1 MB.'}, status=400)
    try:
        # check the png format and limit both image dimensions to 1024 pixels
        with Image.open(upload) as source:
            if source.format != 'PNG' or max(source.size) > 1024:
                raise ValueError('Expected a PNG no larger than 1024 pixels per side.')
            # convert the image to three color channels
            image = source.convert('RGB')
        # import the prediction function only when needed
        from predict import predict_top5
        # preprocess the canvas drawing and compute the five most likely characters
        results = predict_top5(image, settings.HIRAGANA_TEMPERATURE, drawing=True)
        # send the predictions to the javascript interface as json
        return JsonResponse({'predictions': results})
    # return status 400 for invalid images or prediction inputs
    except (ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    # return status 503 if the required model file is missing
    except FileNotFoundError:
        return JsonResponse({'error': 'Model weights not found.'}, status=503)
    # log unexpected errors and return status 500
    except Exception:
        logger.exception('Prediction failed')
        return JsonResponse({'error': 'Prediction failed.'}, status=500)
########################################################################################################################
########################################################################################################################