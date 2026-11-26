import torch
import torch.nn as nn
from prefetch_generator import BackgroundGenerator
from torchmetrics.classification import MulticlassJaccardIndex
import gc

# progress bar
from tqdm import tqdm

def train_and_validate(model, lr, train_loader, val_loader, num_epochs=3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)

    best_val_miou = 0.0

    # Training loop
    for epoch in range(1, num_epochs + 1):
        model.train()

        # progress bar
        pbar = tqdm(BackgroundGenerator(train_loader), desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        for train_images, train_annotations, _ in pbar:
            train_images = train_images.to(device, dtype=torch.float32)
            train_annotations = train_annotations.to(device, dtype=torch.float32)
            
            if train_annotations.dim() == 4: train_annotations = train_annotations.squeeze(1)
            train_annotations = (train_annotations > 0.5).long()

            pred = model(train_images)
            # Use log_softmax or sigmoid depending on your model output
            pred_prob = torch.sigmoid(pred).squeeze(1)
            loss = loss_fn(pred_prob, train_annotations.float())
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # progress bar
            pbar.set_postfix({'loss': loss.item()})

        # Validation Loop
        model.eval()
        val_miou_sum, val_batches = 0, 0
        miou_metric = MulticlassJaccardIndex(num_classes=2).to(device)
        with torch.no_grad():
            for test_images, test_annotations, _ in BackgroundGenerator(val_loader):
                test_images = test_images.to(device, dtype=torch.float32)
                test_annotations = test_annotations.to(device, dtype=torch.float32)
                
                # Shape normalization
                if test_annotations.dim() == 4: test_annotations = test_annotations.squeeze(1)
                test_annotations = (test_annotations > 0.5).long()

                pred = model(test_images)
                pred_prob = torch.sigmoid(pred).squeeze(1)
                pred_class = (pred_prob > 0.5).long()
                
                val_miou_sum += miou_metric(pred_class, test_annotations).item()
                val_batches += 1

        val_miou = val_miou_sum / val_batches if val_batches > 0 else 0.0
        scheduler.step(val_miou)
        best_val_miou = max(best_val_miou, val_miou)

    # 5. Clean up Memory
    # This is CRITICAL for DE to avoid OOM errors across population members
    del model, optimizer, scheduler, miou_metric
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return best_val_miou