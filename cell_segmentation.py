from csv import writer

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.model_selection import train_test_split
import os
import random
import numpy as np
import argparse
from torch.utils.tensorboard import SummaryWriter


#1. Defining a custom dataset for loading cell images and their corresponding masks
class CellDataset(Dataset):
    def __init__(self, image_paths, mask_paths, mode, image_transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.mode = mode
        self.image_transform = image_transform
        self.color_map = {
            (0, 0, 0): 0,       # Background
            (255, 255, 0): 1,   # Cell type 1
            (255, 0, 0): 2,     # Cell type 2
            (0, 255, 0): 3,     # Cell type 3
            (0, 0, 255): 4      # Cell type 4
        }
    
    # a.Convert RGB mask to class labels
    def rgb_to_class(self, mask):
        mask = np.array(mask)  # (H, W, 3)

        #a.1 Reshape to (H*W, 3) for vectorized comparison
        flat_mask = mask.reshape(-1, 3)
        class_mask_flat = np.zeros(flat_mask.shape[0], dtype=np.int64)

        #a.3 Vectorized mapping
        for color, label in self.color_map.items():
            matches = np.all(flat_mask == color, axis=1)
            class_mask_flat[matches] = label

        #a.4 Reshape back to (H, W)
        class_mask = class_mask_flat.reshape(mask.shape[:2])
        return torch.from_numpy(class_mask).long()
    
    #b. Implementing the __len__
    def __len__(self):
        return len(self.image_paths)

    #c. Implementing the __getitem__ to load and transform images and masks
    def __getitem__(self, idx):
        #c.1 Load image and mask
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx]).convert('RGB')

        #c.3 Apply joint transformations
        image, mask = joint_train_transform(image, mask, self.mode)
        
        #c.3 Convert mask to class labels
        mask = self.rgb_to_class(mask)

        #c.4 Apply image-only transformations
        if self.image_transform:
            image = self.image_transform(image)
        
        return image, mask

#2. Joint transformation function for both images and masks
def joint_train_transform(image, mask, mode):
    if mode == 'train':
        # 1. Resize
        image = TF.resize(image, (256,256))
        mask = TF.resize(mask, (256,256), interpolation=Image.NEAREST)

        # 2. Random Horizontal Flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 3. Random Vertical Flip
        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        # 4. Random Rotation
        angle = random.choice([0, 90, 180, 270])
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle, interpolation=Image.NEAREST)
    elif mode == 'val':
        image = TF.resize(image, (256,256))
        mask = TF.resize(mask, (256,256), interpolation=Image.NEAREST)

    return image, mask

#3. Convert class labels back to RGB mask
def class_to_rgb(class_mask):
    color_map = {
            0: (0, 0, 0),       # Background
            1: (255, 255, 0),   # Cell type 1
            2: (255, 0, 0),     # Cell type 2
            3: (0, 255, 0),     # Cell type 3
            4: (0, 0, 255)      # Cell type 4
        }
    class_mask = class_mask.cpu().numpy()  # (H, W)
    
    #2.1 Reshape to (H*W) for vectorized mapping
    flat_class_mask = class_mask.flatten()
    rgb_mask_flat = np.zeros((flat_class_mask.shape[0], 3), dtype=np.uint8)

    #2.2 Vectorized mapping
    for label, color in color_map.items():
        rgb_mask_flat[flat_class_mask == label] = color
    return rgb_mask_flat.reshape((class_mask.shape[0], class_mask.shape[1], 3))

#4. Function to load data and create DataLoader
def load_data(image_dir, mask_dir, batch_size=16, test_size=0.2):
    #a. Get sorted lists of image and mask paths
    image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir)])
    mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])

    #b. Split into training and validation sets
    train_images, val_images, train_masks, val_masks = train_test_split(
        image_paths, mask_paths, test_size=test_size, random_state=42
    )

    #c. Image only transformation
    image_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    #d. Create datasets and dataloaders
    train_dataset = CellDataset(train_images, train_masks, mode="train", image_transform=image_transforms)
    val_dataset = CellDataset(val_images, val_masks, mode="val", image_transform=image_transforms)

    #e. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return train_loader, val_loader

#5. Define the DoubleConv block used in the UNet-like architecture
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
    
#6. Define the UNet like architecture for cell segmentation
class UNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNet, self).__init__()

        # Encoder
        self.down1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(128, 64)
        
        # Final Convolution
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        # Bottleneck
        b = self.bottleneck(p2)

        # Decoder with skip connections
        u1 = self.up1(b)
        c1 = self.up_conv1(torch.cat([u1, d2], dim=1))
        u2 = self.up2(c1)
        c2 = self.up_conv2(torch.cat([u2, d1], dim=1))

        return self.final_conv(c2)

#7. Criterian
##A. iou loss
def compute_iou(pred, target, n_classes=5):
    ious = []
    for cls in range(1, n_classes):  # Skip background
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection = (pred_cls & target_cls).float().sum()
        union = (pred_cls | target_cls).float().sum()

        if union>0:
            ious.append(intersection / union)
    return torch.mean(torch.stack(ious)) if len(ious) > 0 else torch.tensor(0.0, device=pred.device)

##B. Dice loss
def compute_dice(pred, target, n_classes=5):
    dices = []
    for cls in range(1, n_classes):  # Skip background
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection = (pred_cls & target_cls).float().sum()
        dice_score = (2 * intersection) / (pred_cls.float().sum() + target_cls.float().sum() + 1e-6)
        dices.append(dice_score)
    return torch.mean(torch.stack(dices)) if len(dices) > 0 else torch.tensor(0.0, device=pred.device)

##C. Accuracy
def compute_pixel_accuracy(pred, target):
    correct = (pred == target).float().sum()
    total = torch.numel(target)
    return correct / total

#8. Early stopping implementation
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

#9. Main function to train the UNet model
def train_model(image_dir, mask_dir, device, model,model_path, epochs=40, batch_size=8, learning_rate=1e-4):
    #a. Initialize criterion, and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    #b. Load data
    train_loader, val_loader = load_data(image_dir, mask_dir, batch_size)

    #c. Early stopping
    early_stopping = EarlyStopping(patience=7)
    best_score = -1

    #c. Training and validation loop
    writer = SummaryWriter(log_dir=f"logs/EXP_M_1_ep_{epochs}_BS_{batch_size}_LR_{learning_rate}")
    for epoch in range(epochs):
        # ------ Training ------
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            #1. Forward pass
            outputs = model(images)
            #2. Compute CrossEntropy loss
            loss = criterion(outputs, masks)
            #3. Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #4 Track metrics
            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)
        # ------ Validation ------
        model.eval()
        val_loss = 0.0
        val_iou = torch.tensor(0.0, device=device)
        val_dice = torch.tensor(0.0, device=device)
        val_accuracy = torch.tensor(0.0, device=device)
        n_batches = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                #1`. Forward pass
                outputs = model(images)
                #2. Compute CrossEntropy loss
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                #3. Compute IoU and Dice
                preds = torch.argmax(outputs, 1)
                val_iou += compute_iou(preds, masks)
                val_dice += compute_dice(preds, masks)
                val_accuracy += compute_pixel_accuracy(preds, masks)
                n_batches += 1

        #4. Average metrics
        val_loss /= len(val_loader.dataset)
        mean_iou = (val_iou / n_batches).item()
        mean_dice = (val_dice / n_batches).item()
        mean_accuracy = (val_accuracy / n_batches).item()
        score = (mean_iou + mean_dice) / 2

        #5. Print metrics
        print(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Train Loss: {train_loss:.4f} "
                f"Val Loss: {val_loss:.4f} "
                f"Accuracy: {mean_accuracy:.4f} "
                f"IoU: {mean_iou:.4f} "
                f"Dice: {mean_dice:.4f} "
                f"Score: {score}"
            )
             
        #6. Save best model
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), model_path)
            print(f"New best model saved")

        #7. Check for early stopping
        if early_stopping.step(score):
            print("Early stopping triggered")
            print("Best Score is {best_score}")
            break

        #7. Saving the logs
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Val", mean_accuracy, epoch)
        writer.add_scalar("iou/Val", mean_iou, epoch)
        writer.add_scalar("dice/Val", mean_dice, epoch)
        writer.add_scalar("Score/Val", score, epoch)
    writer.close()
    
    return model

#10. Test the model on a sample image
def test_model(dataset_path, model_path, output_path, device, model):  
    #a. Load the trained model
    model.load_state_dict(torch.load(model_path, map_location=device))

    model.eval()
    # Augmentation
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    with torch.no_grad():
        os.makedirs(output_path, exist_ok=True)
        for img_name in os.listdir(dataset_path):
            if not img_name.endswith(('.png','.jpg','.jpeg','.tif')):
                continue
            #c. Load and preprocess the image
            image = Image.open(os.path.join(dataset_path, img_name)).convert("RGB")
            input_image = transform(image).unsqueeze(0).to(device)
            output = model(input_image)
            pred_mask = torch.argmax(output, 1)
            pred_mask = pred_mask.squeeze(0).cpu()
            rgb_mask = class_to_rgb(pred_mask)
            result_image = Image.fromarray(rgb_mask)
            result_image.save(os.path.join(output_path, img_name))
    

#11. Main function to run the training and testing
def main(mode, dataset_path, model_save_path, model_path, output_path):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    model = UNet(in_channels=3, out_channels=5).to(device)
    
    if mode == 'train':
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        image_dir = os.path.join(dataset_path, 'train_images')
        mask_dir = os.path.join(dataset_path, 'train_masks')
        model = train_model(image_dir, mask_dir, device, model, model_save_path)
    elif mode == 'inference':
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if os.path.exists(os.path.join(dataset_path, "test_images")):
            test_img_dir = os.path.join(dataset_path, "test_images")
        else:
            test_img_dir = dataset_path
        test_model(image_dir, test_img_dir, output_path, device, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a UNet model for cell segmentation')
    parser.add_argument("--mode", type=str, choices=['train', 'inference'], required=True, help="Mode: train or test")
    parser.add_argument("--dataset_path", type=str, help="Path to the root directory of dataset ")
    parser.add_argument("--model_save_path", type=str, help="Path to save the model")
    parser.add_argument("--model_path", type=str, help="Path to load the trained model for testing")
    parser.add_argument("--output_path", type=str, help="Path to save the output segmentation mask")

    args = parser.parse_args()

    main(args.mode, args.dataset_path, args.model_save_path, args.model_path, args.output_path)