import torch
from engine.evaluate import evaluate
from tqdm.rich import trange

def train(model, 
          dataloader, 
          epochs, 
          optimizer, 
          loss_fn = torch.nn.CrossEntropyLoss(), 
          device = 'cpu',
          visualizer=()
          ):

    train_loader, val_loader, test_loader, = dataloader
    logger, writer = visualizer

    for epoch in trange(epochs):

        model.train()
        epoch_train_loss = 0

        for X, y in train_loader:
            
            X = X.to(device)
            y = y.to(device)

            preds = model(X)
            loss = loss_fn(preds, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()
        
        epoch_train_loss /= len(train_loader)
        

        # ------

        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, loss_fn, device)

        # ------

        log_train = f"Epoch {epoch+1} | Train Loss: {epoch_train_loss:.4f} "
        log_val = f"Epoch {epoch+1} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f} "

        if writer:
            writer.add_scalar("Loss/train", epoch_train_loss, epoch+1)
            writer.add_scalar("Loss/val", epoch_val_loss, epoch+1)
            writer.add_scalar("Acc/val", epoch_val_acc, epoch+1)

        if (epochs%(epochs//25))==0 : 
            logger.info(log_train)
            logger.info(log_val)

    # ------

    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
    logger.info(f"TEST | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")