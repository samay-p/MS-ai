import torch
import random
import torch.nn as nn
from torch import optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import precision_score, recall_score, f1_score
from CNN import CNN


# Set a fixed seed for reproducibility
seed_value = 42
random.seed(seed_value)
np.random.seed(seed_value)
torch.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define Hyper-Parameters
batch_size = 32
learning_rate = 0.0001
num_epochs = 20
num_classes = 2

# Define a transform for training with augmentation and for validation/test without augmentation
train_transform = transforms.Compose([
    transforms.Resize((256, 256)), 
    transforms.RandomHorizontalFlip(),  
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.RandomRotation(degrees=60),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((256, 256)), 
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((256, 256)), 
    transforms.ToTensor(),
])

# Set the path to the dataset being used
Combined_dataset_path = r"C:\Users\samay\PycharmProjects\MultipleSclerosisCNN\venv\Refined_Datasets"

# Create datasets using ImageFolder for Control/MS MRI scans with appropriate transforms
combined_dataset = ImageFolder(root=Combined_dataset_path)

# Split dataset into training, validation, and test
train_size = int(0.8 * len(combined_dataset))
val_size = int(0.1 * len(combined_dataset))
test_size = len(combined_dataset) - train_size - val_size
train_data, val_data, test_data = torch.utils.data.random_split(combined_dataset, [train_size, val_size, test_size])

# Apply test_transform to validation and test datasets
train_data.dataset.transform = train_transform
val_data.dataset.transform = val_transform
test_data.dataset.transform = test_transform

# Define DataLoader for training, validation, and testing
train_dataloader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(dataset=val_data, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False)


# Initialize the model
model = CNN(num_classes).to(device)

# Define loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

# Initialize scheduler for learning rate
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5, verbose=True)

# Initialize lists for storing accuracies
train_accuracies = []
val_accuracies = []
test_accuracies = []

# Initialize lists to collect all true labels and predictions
all_test_labels = []
all_test_preds = []

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    trn_corr = 0
    for batch, (images, labels) in enumerate(train_dataloader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        predicted = torch.argmax(outputs, dim=1)
        batch_corr = (predicted == labels).sum().item()
        trn_corr += batch_corr

        loss = criterion(outputs, labels)
        loss.backward()

        optimizer.step()
        running_loss += loss.item()

    # Store training accuracy
    train_accuracy = trn_corr / len(train_data)
    train_accuracies.append(train_accuracy)

    # Validation
    model.eval()
    val_corr = 0
    val_loss = 0.0
    all_val_labels = []
    all_val_preds = []
    with torch.no_grad():
        for val_images, val_labels in val_dataloader:
            val_images, val_labels = val_images.to(device), val_labels.to(device)

            val_outputs = model(val_images)
            val_loss += criterion(val_outputs, val_labels).item()

            val_predicted = torch.argmax(val_outputs, dim=1)
            val_corr += (val_predicted == val_labels).sum().item()

    val_accuracy = val_corr / len(val_data)
    val_accuracies.append(val_accuracy)

    val_loss /= len(val_dataloader.dataset)
    scheduler.step(val_loss)

    # Test
    model.eval()
    test_corr = 0
    with torch.no_grad():
        for test_images, test_labels in test_dataloader:
            test_images, test_labels = test_images.to(device), test_labels.to(device)
            test_outputs = model(test_images)
            test_predicted = torch.argmax(test_outputs, dim=1)

            # Collect predictions and true labels for later use
            all_test_labels.extend(test_labels.cpu().numpy())
            all_test_preds.extend(test_predicted.cpu().numpy())

            test_corr += (test_predicted == test_labels).sum().item()

    test_accuracy = test_corr / len(test_data)
    test_accuracies.append(test_accuracy)

    # Print epoch and accuracies
    print(f"Epoch [{epoch + 1}/{num_epochs}], "
          f"Training Accuracy: {train_accuracy:.4f}, "
          f"Validation Accuracy: {val_accuracy:.4f}, "
          f"Testing Accuracy: {test_accuracy:.4f}")

# After testing, calculate precision, recall, and F1 score for the test set
test_precision = precision_score(all_test_labels, all_test_preds, average='binary')
test_recall = recall_score(all_test_labels, all_test_preds, average='binary')
test_f1 = f1_score(all_test_labels, all_test_preds, average='binary')

print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1 Score: {test_f1:.4f}")

# Plot Training, Validation, and Testing Accuracy
plt.figure(figsize=(14, 8))
plt.plot(range(num_epochs), train_accuracies, label='Training Accuracy', color='orange')
plt.plot(range(num_epochs), val_accuracies, label='Validation Accuracy', color='green')
plt.plot(range(num_epochs), test_accuracies, label='Test Accuracy', color='blue')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training, Validation, and Testing Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Save the complete model (architecture + weights)
torch.save(model, 'simplecnn_complete_model.pth')
print(f"Model saved at: simplecnn_complete_model.pth")
