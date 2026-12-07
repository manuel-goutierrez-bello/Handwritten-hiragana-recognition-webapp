########################################################################################################################
########################################################################################################################
# this module preprocesses images and performs inference using a trained hiragana cnn
# django imports its prediction function; this module does not start the web server
########################################################################################################################
########################################################################################################################

import os
import math
from pathlib import Path
from functools import lru_cache
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps
from labels import hiragana_labels
from model import HiraganaCNN

########################################################################################################################
########################################################################################################################
# resolves paths relative to this file, not the current working directory
# resolve the absolute directory containing this python file
BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = BASE_DIR / 'hiragana_cnn.pth'
DATA_DIR = BASE_DIR / 'data/hiraganani-master/training_images'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# same preprocessing as used during training (see dataset.py)
# convert to one grayscale channel, resize to 64 x 64, then convert pixel values from [0, 255] to [0, 1]
# the resulting tensor has shape (1, 64, 64): channels, height, width
# no random data augmentation is applied during inference
transform = transforms.Compose([
    transforms.Grayscale(), transforms.Resize((64, 64)), transforms.ToTensor()
])
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
#loads the model weights (previously computed using the main() function in main.py)
# keep the result of this argument-free function in memory after its first successful call
@lru_cache(maxsize=1)
def get_model():
    model = HiraganaCNN(num_classes=46).to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model.eval()
    # return the initialized model; subsequent calls reuse the cached instance
    return model
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
# keep the result of this argument-free function in memory after its first successful call
# this function infers the background color (black or white) of the training set images, so we can use it in several datasets
@lru_cache(maxsize=1)
def drawing_format():
    # read an optional manual background setting none means automatic detection
    override = os.getenv('HIRAGANA_BACKGROUND')
    if override not in (None, 'black', 'white'):
        raise ValueError('HIRAGANA_BACKGROUND must be black or white.')

    # find png files and sort them to make sampling reproducible
    files = sorted(DATA_DIR.glob('*.png'))
    # if no training images are available, use the manual setting or white, and an assumed size ratio of 80%
    if not files:
        return override or 'white', 0.80

    # select at most 32 images at regular intervals through the sorted list
    samples = files[::max(1, len(files)//32)][:32]
    backgrounds, ratios = [], []

    # inspect a small subset instead of opening the entire training dataset
    for path in samples:
        with Image.open(path) as source:
            # convert to grayscale: 0 is black and 255 is white
            im = source.convert('L')
        w, h = im.size
        # estimate background color using the four corner pixels, assumed to be background
        # a sum of at least 510 means their average intensity is at least 127.5
        white = sum(im.getpixel(p) for p in [(0,0),(w-1,0),(0,h-1),(w-1,h-1)]) >= 510

        backgrounds.append(white)

        # represent the character as bright strokes on a dark background
        ink = ImageOps.invert(im) if white else im

        # create a temporary binary mask: intensities above 40 become white, others black
        #gets the most little box to contain the hiragana
        box = ink.point(lambda p: 255 if p > 40 else 0).getbbox()
        # ignore empty masks because they have no measurable character size
        if box:
            ratios.append(max((box[2]-box[0])/w, (box[3]-box[1])/h))

    # choose the majority background color
    background = 'white' if sum(backgrounds) >= len(backgrounds)/2 else 'black'

    # use the middle sorted ratio (upper median for an even count), or 0.80 if none were measured
    ratio = sorted(ratios)[len(ratios)//2] if ratios else 0.80

    # a manual background setting takes priority clamp the size ratio to [0.45, 0.95]
    # to avoid excessively small characters or characters touching the image edges
    return override or background, min(0.95, max(0.45, ratio))
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
# centers black canvas strokes and match the training image polarity
def prepare_drawing(image):
    ink = ImageOps.invert(image.convert('L'))
    # applies a binary mask (black or white) on the scale of grey to find the most little box containing the hiragana
    box = ink.point(lambda p: 255 if p > 30 else 0).getbbox()

    if box is None:
        raise ValueError('Draw a hiragana before requesting a prediction.')

    # gets the expected training background and typical character size from the training set
    background, ratio = drawing_format()

    # remove the original margins by cropping to the bounding rectangle
    glyph = ink.crop(box)

    # set the target longest side in a temporary 128 x 128 image
    size = round(128 * ratio)

    # uses the lanczos resampling filter
    glyph.thumbnail((size, size), Image.Resampling.LANCZOS)

    # computes a common scale factor for both dimensions so the longest side reaches the target size
    scale = size / max(glyph.size)

    # rounds to integer pixel dimensions
    glyph = glyph.resize(tuple(max(1, round(d * scale)) for d in glyph.size), Image.Resampling.LANCZOS)

    # creates a grayscale 128 x 128 image filled with black (intensity 0)
    centered = Image.new('L', (128, 128), 0)
    # centers the character
    centered.paste(glyph, ((128-glyph.width)//2, (128-glyph.height)//2))

    return ImageOps.invert(centered) if background == 'white' else centered
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
# given an image, returns the five most probable hiragana, according to the model, and their respective probabilities (using the softmax function)
# the temperature parameter is used to regulate the results of the softmax function (for example, to avoid having too big differences between the five probabilites)
def predict_top5(image_path, temperature=1.0, *, drawing=False):

    # softmax temperature must be strictly positive and finite to avoid invalid division
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive and finite.')

    # accept either an existing pillow image or a filesystem path
    if isinstance(image_path, Image.Image):
        # normalize the input image mode to rgb before further processing
        image = image_path.convert('RGB')
    else:
        # open a file path and close the underlying file automatically after conversion
        with Image.open(image_path) as source:
            image = source.convert('RGB')
    # only recenter and resize canvas drawings dataset images already have their original margins
    if drawing:
        image = prepare_drawing(image)
    # apply the shared preprocessing to obtain shape (1, 64, 64)
    # unsqueeze(0) adds the batch dimension: (1, 1, 64, 64)
    # move the input to the same device as the CNN
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        # retrieve the cached model and call its forward pass on the input tensor
        outputs = get_model()(tensor)

        # computes the probabilities
        probabilities = torch.softmax(outputs.double() / temperature, dim=1)
        # select the five largest probabilities and their class indices in descending order
        values, indices = torch.topk(probabilities, k=5, dim=1)
    # remove the batch dimension, convert tensors to python lists and pair each class index with its probability
    # map indices to hiragana and multiply probabilities by 100 to return percentages
    return [{'hiragana': hiragana_labels[i], 'probability': p * 100}
            for i, p in zip(indices[0].tolist(), values[0].tolist())]
########################################################################################################################
########################################################################################################################