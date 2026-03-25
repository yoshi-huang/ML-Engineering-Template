import torch
from tqdm.rich import trange

def train(model, 
          dataloader, 
          epochs, 
          optimizer, 
          loss_fn = torch.nn.CrossEntropyLoss(), 
          device = 'cpu',
          visualizer=()
          ):

    train_loader,test_loader = dataloader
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
        writer.add_scalar("Loss/train", epoch_train_loss, epoch+1)

        # ------

        model.eval()
        epoch_test_loss = 0

        with torch.no_grad():
            for X_val, y_val in test_loader:
                preds = model(X_val)
                loss = loss_fn(preds, y_val)
                epoch_test_loss += loss.item()

        epoch_test_loss /= len(test_loader)
        writer.add_scalar("Loss/test", epoch_test_loss, epoch+1)

        # ------

        log = f"Epoch {epoch+1} | Train Loss: {epoch_train_loss:.4f} | Test Loss: {epoch_test_loss:.4f}"
        
        if (epoch%(epochs//25))==0 : logger.info(log)
        else : logger.debug(log)