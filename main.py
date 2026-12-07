########################################################################################################################
########################################################################################################################
#The goal of this project is to make a little web-app that allows the user to write a hiragana (using their computer's mouse/trackpad)
#and to automatically detect the hiragana
#This file trains the model (defined in the model.py file) using the training_images directory as a training set and tests it on the test_images directory
#then it saves its weights in a .pth file
#only run this file directly to train the model, once it is trained you can just run the django application
########################################################################################################################
########################################################################################################################

from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from model import HiraganaCNN
from labels import hiragana_labels
from dataset import HiraganaDataset

########################################################################################################################
########################################################################################################################
# Configure paths and training hyperparameters
BASE_DIR = Path(__file__).resolve().parent
#the directory where both training_images and test_images directories should be found
DATA_DIR = BASE_DIR / 'data' / 'hiraganani-master'
#the address of the file to save the CNN model weights
WEIGHTS_PATH = BASE_DIR / 'hiragana_cnn.pth'
#number of iterations through the whole training set
NUM_EPOCHS = 30
# number of images in a single batch
BATCH_SIZE = 64
# this is the initial value of the learning rate, which is then deacreased at every epoch
LEARNING_RATE = 0.001
# Random seed: controls the randomness used to separate the training set from the validation set
SEED = 42
########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
#trains the CNN model (model.py) and tests it
def main():
    ########################################################################################################################
    ########################################################################################################################
    # Sets the random seed and select the computation device
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Loads two versions of the training images with different transforms
    # We only perform data augmentation on the data that will be used to train the model
    train_data = HiraganaDataset(str(DATA_DIR / 'training_images'), augment=True, fill=0)
    val_data = HiraganaDataset(str(DATA_DIR / 'training_images'), augment=False)

    # Ensures that both versions use the same filename ordering
    if train_data.images != val_data.images:
        raise ValueError('Training and validation image ordering differs.')

    # Splits the original training images into training and validation subsets (80/20)
    train_size = int(0.8 * len(train_data))
    indices = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(SEED)).tolist()
    train_dataset = Subset(train_data, indices[:train_size])
    val_dataset = Subset(val_data, indices[train_size:])

    # Keeps the independent test images untouched until final evaluation (no augmentation)
    test_dataset = HiraganaDataset(str(DATA_DIR / 'test_images'), augment=False)

    # Creates one data loader for each subset (they implement batchs)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f'Training images: {len(train_dataset)}')
    print(f'Validation images: {len(val_dataset)}')
    print(f'Test images: {len(test_dataset)}')
    ########################################################################################################################
    ########################################################################################################################

    ########################################################################################################################
    ########################################################################################################################
    # Initializes the CNN, loss function and optimizer
    model = HiraganaCNN(num_classes=46).to(device)
    # This loss calculates the logarithm of the softmax function. It has very high values for errors given with a high probability (softmax) of success
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    ########################################################################################################################
    ########################################################################################################################

    ########################################################################################################################
    ########################################################################################################################
    # Reduces the learning rate when validation loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )
    ########################################################################################################################
    ########################################################################################################################

    ########################################################################################################################
    ########################################################################################################################
    # Stores training and validation metrics for plotting
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    best_val_accuracy = -1.0
    ########################################################################################################################
    ########################################################################################################################

    ########################################################################################################################
    ########################################################################################################################
    #Training loop
    for epoch in range(NUM_EPOCHS):
        # Enables training mode and reset epoch statistics
        model.train()
        train_loss_sum = train_correct = train_total = 0

        #Loops through the batch
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Computes predictions and update model weights
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Accumulates sample-weighted loss and correct predictions
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        #Calculates accuracy on the training test batch
        epoch_train_loss = train_loss_sum / train_total
        epoch_train_accuracy = 100 * train_correct / train_total
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_accuracy)


        # Evaluates on validation images without updating model weights
        model.eval()
        val_loss_sum = val_correct = val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_loss_sum / val_total
        epoch_val_accuracy = 100 * val_correct / val_total
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_accuracy)

        # Update the learning rate based on validation performance
        scheduler.step(epoch_val_loss)

        # prints the results on this batch
        print(f'Epoch [{epoch + 1}/{NUM_EPOCHS}] '
              f'Train Loss: {epoch_train_loss:.4f} | Train Accuracy: {epoch_train_accuracy:.2f}% | '
              f'Val Loss: {epoch_val_loss:.4f} | Val Accuracy: {epoch_val_accuracy:.2f}%')

        # saves the model with the highest validation accuracy
        if epoch_val_accuracy > best_val_accuracy:
            best_val_accuracy = epoch_val_accuracy
            torch.save(model.state_dict(), WEIGHTS_PATH)
    ########################################################################################################################
    ########################################################################################################################

    ########################################################################################################################
    ########################################################################################################################
    # restores the selected model before evaluating the independent test set
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()
    test_loss_sum = test_top1_correct = test_top5_correct = test_total = 0

    #test loop (throughout the test dataset batches)
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            test_loss_sum += criterion(outputs, labels).item() * labels.size(0)

            # Measures whether the true class is first or among the top five in order to compute top-5 accuracy
            test_top1_correct += (outputs.argmax(dim=1) == labels).sum().item()
            top5_indices = outputs.topk(5, dim=1).indices
            test_top5_correct += (top5_indices == labels.unsqueeze(1)).any(dim=1).sum().item()
            test_total += labels.size(0)

    #prints test results
    print('\n--- FINAL TEST RESULTS ---')
    print(f'Best validation accuracy: {best_val_accuracy:.2f}%')
    print(f'Test loss: {test_loss_sum / test_total:.4f}')
    print(f'Test Top-1 accuracy: {100 * test_top1_correct / test_total:.2f}%')
    print(f'Test Top-5 accuracy: {100 * test_top5_correct / test_total:.2f}%')
    print(f'Model saved to: {WEIGHTS_PATH}')

    #plots training and validation learning curves
    #loss curve
    epochs = range(1, NUM_EPOCHS + 1)
    plt.figure(figsize=(9, 4))
    plt.plot(epochs, train_losses, label='Training')
    plt.plot(epochs, val_losses, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.tight_layout()

    #accuracy curve
    plt.figure(figsize=(9, 4))
    plt.plot(epochs, train_accuracies, label='Training')
    plt.plot(epochs, val_accuracies, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    ########################################################################################################################
    ########################################################################################################################

########################################################################################################################
########################################################################################################################

########################################################################################################################
########################################################################################################################
# Runs training only when this file is executed directly
if __name__ == '__main__':
    main()
########################################################################################################################
########################################################################################################################
