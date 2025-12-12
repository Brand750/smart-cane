from ultralytics import YOLO
import torch

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Training on: {device}")

# Load base model
model = YOLO('yolo11n.pt')

# Train with Roboflow dataset
results = model.train(
    data='data/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,  # Increase to 32 or 64 if GPU memory allows
    device=device,
    project='runs/train',
    name='smart_cane_roboflow',
    
    # Hyperparameters
    patience=15,
    save=True,
    save_period=10,  # Save checkpoint every 10 epochs
    
    # Augmentation - DON'T disable these!
    mosaic=1.0,     # Keep mosaic augmentation
    mixup=0.15,     # Enable mixup
    degrees=10.0,   # Rotation augmentation
    translate=0.1,  # Translation augmentation
    scale=0.5,      # Scale augmentation
    flipud=0.0,     # No vertical flip (not useful for this use case)
    fliplr=0.5,     # Horizontal flip
    
    # Optimization
    optimizer='AdamW',
    lr0=0.001,      # Initial learning rate
    lrf=0.01,       # Final learning rate (lr0 * lrf)
    warmup_epochs=3.0,
    
    # Validation
    val=True,
    plots=True,     # Generate training plots
)

print("Training complete!")
print(f"Best model: runs/train/smart_cane_roboflow/weights/best.pt")

# Validate the best model
print("\n=== Validating Best Model ===")
best_model = YOLO('runs/train/smart_cane_roboflow/weights/best.pt')
metrics = best_model.val()

print(f"\nValidation Metrics:")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP75: {metrics.box.map75:.4f}")

# Compare with base model
print("\n=== Comparing with Base Model ===")
base_model = YOLO('yolo11n.pt')
base_metrics = base_model.val(data='data/data.yaml')

print(f"\nBase Model mAP50: {base_metrics.box.map50:.4f}")
print(f"Fine-tuned Model mAP50: {metrics.box.map50:.4f}")
print(f"Improvement: {(metrics.box.map50 - base_metrics.box.map50):.4f}")

# Test on a sample image if available
import os
if os.path.exists('data/test/images'):
    print("\n=== Testing on sample images ===")
    test_results = best_model.predict(
        source='data/test/images',
        save=True,
        project='runs/test',
        name='best_model_test',
        conf=0.5
    )