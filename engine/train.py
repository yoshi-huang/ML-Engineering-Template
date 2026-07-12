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

        if writer:
            writer.add_scalar("Loss/train", epoch_train_loss, epoch+1)
            writer.add_scalar("Loss/val", epoch_val_loss, epoch+1)
            writer.add_scalar("Acc/val", epoch_val_acc, epoch+1)
            
 
        logger.debug("Epoch %d | Train Loss: %.4f", epoch+1, epoch_train_loss)
        logger.debug("Epoch %d | Val Loss: %.4f | Val Acc: %.4f", epoch+1, epoch_val_loss, epoch_val_acc)

    # ------

    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)

    batch = next(iter(test_loader))
    if writer: writer.add_graph(model, batch[0].to(device))
    writer.close()

    logger.info(
        "TEST | Test Loss: %.4f | Test Acc: %.4f",
        test_loss, test_acc
        )