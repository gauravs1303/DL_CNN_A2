import torch
import torch.nn as nn
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import PIL.Image as Image
import os
import argparse
import glob

#1. Custom image dataset function, will used in DtaLoader to load the data in batches and apply transformations
class CustomImageDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        image = self.df.iloc[idx]["image_name"]
        label = self.df.iloc[idx]["label"]
        image = Image.open(os.path.join(self.img_dir, image)).convert("RGB")

        if self.transform:
            image = self.transform(image)
        return image, label

#2 Image augmentation
def augmentation(mode):
    # Define data augmentation techniques for testing and training modes
    if mode == "val":
        transform = v2.Compose([
            v2.Resize(size=(224, 224), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = v2.Compose([
            v2.RandomResizedCrop(size=(224, 224), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(10),
            v2.RandomCrop(size=(200, 200)),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            v2.ToTensor(),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    return transform


#4. Data loading
def data_loading(df, img_dir, batch_size, mode):
    # Create a DataLoader for the given data and batch size
    dataset = CustomImageDataset(df=df, img_dir=img_dir, transform=augmentation(mode))
    dataloader = DataLoader(dataset,
                            batch_size=batch_size,
                            shuffle=True if mode == "train" else False,
                            num_workers=4,
                            pin_memory=True,
                            persistent_workers=True)
    return dataloader

#5. Model Architecture
class Block(nn.Module):
    """Block class, will be used to build the model architecture,
    it contains convolutional layers, batch normalization,
    ReLU activation, and skip connections for better gradient flow."""
    def __init__(self, in_channels, out_channels, stride, kernal_size=3):
        super(Block, self).__init__()
        # Layers
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernal_size, stride=stride, padding=(kernal_size-1)//2, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernal_size, stride=1, padding=(kernal_size-1)//2, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Skip connection
        self.skip = None
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        if self.skip is not None:
            identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # out = self.bn3(self.conv3(out))
        out += identity
        out = self.relu(out)
        # out = self.maxpool(out)
        return out

class BirdClassifier(nn.Module):
    """BirdClassifier class, defines the architecture of the model,
    it consists of stem, multiple Deep Block Layers and a final fully connected layer for classification."""
    def __init__(self, num_classes=15):
        super(BirdClassifier, self).__init__()
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Deep Block Layers
        def _make_layer(in_channels, out_channels, blocks, stride):
            layers = []
            layers.append(Block(in_channels, out_channels, stride))
            for _ in range(1, blocks):
                layers.append(Block(out_channels, out_channels, stride=1))
            return nn.Sequential(*layers)
        
        self.layer1 = _make_layer(32, 64, blocks=2,stride=1)
        self.layer2 = _make_layer(64, 128, blocks=2,stride=2)
        self.layer3 = _make_layer(128, 256, blocks=2,stride=2)
        self.layer4 = _make_layer(256, 384, blocks=2,stride=2)

        # Pooling and Fully Connected Layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layer for classification
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x

#6. Early Stopping Class
class EarlyStopping:

    def __init__(self, patience=5):
        self.patience = patience
        self.counter = 0
        self.best_score = None

    def step(self, score):

        if self.best_score is None:
            self.best_score = score
            return False

        if score < self.best_score:
            self.counter += 1

            if self.counter >= self.patience:
                return True
        else:
            self.best_score = score
            self.counter = 0

        return False

#7. Training function
def train(df, img_dir, model, criterion, optimizer, device, epochs, batch_size, model_path, lr):
    #1. Split the data into training and validation sets
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label'],random_state=42)

    #2. Create DataLoaders for training and validation sets
    train_loader = data_loading(train_df, img_dir, batch_size=batch_size, mode="train")
    val_loader = data_loading(val_df, img_dir, batch_size=batch_size, mode="val")

    #3. Observation/Visualization using TensorBoard
    writer = SummaryWriter(log_dir=f"logs/Model_1_Layer_3_ep_{epochs}_LR_{lr}_BS_{batch_size}")

    best_val_acc = 0.0
    best_f1_score = 0.0
    early_stopping = EarlyStopping(patience=5)

    #4. Learning rate scheduler(Cosine Annealing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    #5. Training loop
    for epoch in range(epochs):
        # ----- Training Step -----
        model.train()
        train_loss, train_correct = 0.0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            #a. Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            #b. Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #c. Track Metrics
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()

        # ----- Validation Step -----
        model.eval()
        val_loss, val_correct = 0.0, 0
        all_labels, all_preds = [], []
        #a. To disable the gradient tracking
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                #b. Forward pass
                outputs = model(images)
                loss = criterion(outputs, labels)

                #c. Track Metrics
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        
        #d. Step the learning rate scheduler
        scheduler.step()

            
        # ----- Epoch Summary -----
        train_loss /= len(train_loader.dataset)
        train_acc = train_correct / len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)
        macro_val_f1 = f1_score(all_labels, all_preds, average="macro")
        micro_val_f1 = f1_score(all_labels, all_preds, average="micro")

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1 (Macro): {macro_val_f1:.4f}, Val F1 (Micro): {micro_val_f1:.4f}")

        # Check for early stopping
        if early_stopping.step(val_acc):
            print("Early stopping triggered. Stopping training.")
            break

        #e. Save the best model based on validation accuracy
        if val_acc > best_val_acc or (val_acc == best_val_acc and macro_val_f1 > best_f1_score):
            best_val_acc = val_acc
            best_f1_score = macro_val_f1
            # In-case the directory doesn't exist
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(model.state_dict(), model_path)

        #f. Saving the logs using TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("Macro_F1_Score/Val", macro_val_f1, epoch)
        writer.add_scalar("Micro_F1_Score/Val", micro_val_f1, epoch)
    writer.close()

# 5. Testing function
def test(model, img_dir, device, test_output_path):
    #a. eval mode
    model.eval()

    all_preds = []
    #b. Test loop
    image_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    with torch.no_grad():
        for images in image_paths:
            #c. Load and preprocess the image
            image = Image.open(images).convert("RGB")
            transform = augmentation("val")
            images = transform(image).unsqueeze(0).to(device)

            #d. Forward pass
            outputs = model(images)

            #e. Track predictions
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())

    #f. Save the test predictions to a file
    image_names = [os.path.basename(p) for p in glob.glob(os.path.join(img_dir, "*.jpg"))]
    results_df = pd.DataFrame({
        "id": image_names,
        "label": all_preds
    })
    results_df.to_csv(test_output_path, index=False)

#6. Main function to handle training and testing based on command-line arguments
def main(mode, epochs, dataset_path, batch_size, model_save_path, model_path, test_output_path=None, lr=1e-3):
    #a. Initialize the device, model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdClassifier(num_classes=15)
    model.to(device)

    #b. Training
    if mode == "train":
        #1. Loading the training
        train_csv_path = os.path.join(dataset_path, "train.csv")
        df = pd.read_csv(train_csv_path)

        #2. Class imbalance
        class_counts = df["label"].value_counts().sort_index()
        class_weights = 1.0 / torch.tensor(class_counts.values, dtype=torch.float32)  # inverse of class frequencies
        class_weights = class_weights / class_weights.sum()  # normalize

        #3. Define the loss function criterian with class weights
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
        #4. Define the optimizer
        optimizer = torch.optim.Adam(model.parameters(), weight_decay=1e-4, lr=lr)
        #5. Start training
        train_img_dir = os.path.join(dataset_path, "train")
        train(df, train_img_dir, model, criterion, optimizer, device, epochs, batch_size, model_save_path, lr)

    elif mode == "inference":
        model.load_state_dict(torch.load(model_path, map_location=device))
        if os.path.exists(os.path.join(dataset_path, "test")):
            test_img_dir = os.path.join(dataset_path, "test")
        else:
            test_img_dir = dataset_path
        test(model, test_img_dir, device, test_output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bird Classification Training and Testing")
    parser.add_argument("--mode", choices=["train", "inference"], required=True, help="Mode: train or test")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the root directory of dataset")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training/testing")
    parser.add_argument("--model_save_path", type=str, default="best_model.pth", help="Path to save/load the model")
    parser.add_argument("--model_path", type=str, default="best_model.pth", help="Path of the model to test")
    parser.add_argument("--output_path", type=str, default="train.csv", help="Path to save the test model (only for test mode)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Maximum Learning rate for training")

    args = parser.parse_args()
    main(args.mode, args.epochs, args.dataset_path, args.batch_size, args.model_save_path, args.model_path, args.output_path, args.lr)