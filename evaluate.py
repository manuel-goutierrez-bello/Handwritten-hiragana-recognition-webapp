########################################################################################################################
########################################################################################################################
# evaluate the saved cnn on the independent test set without training it again
########################################################################################################################
########################################################################################################################

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import HiraganaDataset
from model import HiraganaCNN

########################################################################################################################
########################################################################################################################
# configuration
########################################################################################################################
########################################################################################################################

# resolve paths relative to this script rather than the working directory
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / 'data' / 'hiraganani-master' / 'test_images'
WEIGHTS_PATH = BASE_DIR / 'hiragana_cnn.pth'
BATCH_SIZE = 64


def main():
    ####################################################################################################################
    ####################################################################################################################
    # load the test images and the previously trained model
    ####################################################################################################################
    ####################################################################################################################

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f'Model weights not found: {WEIGHTS_PATH}')
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f'Test directory not found: {TEST_DIR}')

    # use the same preprocessing as during training but without random augmentation
    test_dataset = HiraganaDataset(str(TEST_DIR), augment=False)
    if len(test_dataset) == 0:
        raise ValueError('The test dataset contains no images')

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # recreate the cnn architecture and replace its initial weights with the saved weights
    model = HiraganaCNN(num_classes=46).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))

    # disable dropout and use the batch normalization statistics learned during training
    model.eval()

    # sum the losses over individual images to account for the final smaller batch
    criterion = torch.nn.CrossEntropyLoss(reduction='sum')
    loss_sum = 0.0
    top1_correct = top5_correct = total = 0

    ####################################################################################################################
    ####################################################################################################################
    # evaluate each batch without computing gradients or updating the model
    ####################################################################################################################
    ####################################################################################################################

    with torch.inference_mode():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # the cnn returns 46 logits for each image
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item()

            # count images for which the highest scoring class is correct
            top1_correct += (outputs.argmax(dim=1) == labels).sum().item()

            # check whether the true class appears among the five highest scoring classes
            # softmax is unnecessary because it preserves the ranking of logits
            top5_indices = outputs.topk(5, dim=1).indices
            top5_correct += (top5_indices == labels.unsqueeze(1)).any(dim=1).sum().item()
            total += labels.size(0)

    ####################################################################################################################
    ####################################################################################################################
    # calculate the final metrics and print a markdown table for the readme
    ####################################################################################################################
    ####################################################################################################################

    test_loss = loss_sum / total
    top1_accuracy = 100 * top1_correct / total
    top5_accuracy = 100 * top5_correct / total

    print('\n--- TEST RESULTS (copy this table into README.md) ---\n')
    print('| Metric | Result |')
    print('| --- | ---: |')
    print(f'| Number of test images | {total} |')
    print(f'| Test loss (cross-entropy) | {test_loss:.4f} |')
    print(f'| Top-1 accuracy | {top1_accuracy:.2f}% |')
    print(f'| Top-5 accuracy | {top5_accuracy:.2f}% |')
    print(f'| Correct top-1 predictions | {top1_correct}/{total} |')
    print(f'| Correct top-5 predictions | {top5_correct}/{total} |')


# run evaluation only when this script is executed directly
if __name__ == '__main__':
    main()
