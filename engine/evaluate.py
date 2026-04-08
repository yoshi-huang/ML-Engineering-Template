import torch

def evaluate(model, 
          dataloader, 
          loss_fn = torch.nn.CrossEntropyLoss(), 
          device = 'cpu'
          ):
    
    model.eval()

    epoch_eval_loss = 0
    epoch_eval_acc = 0
    total = 0

    with torch.no_grad():
        for X_eval, y_eval in dataloader:
            
            X_eval = X_eval.to(device)
            y_eval = y_eval.to(device)

            preds = model(X_eval)
            loss = loss_fn(preds, y_eval)
            epoch_eval_loss += loss.item()

            _, predicted = preds.max(1)
            epoch_eval_acc += (predicted == y_eval).sum().item()
            total += y_eval.size(0)

    epoch_eval_loss /= len(dataloader)
    epoch_eval_acc /= total

    return epoch_eval_loss, epoch_eval_acc