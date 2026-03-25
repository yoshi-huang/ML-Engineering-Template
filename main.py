import time

from utils.config import load_config
from utils.logger import get_logger 
from torch.utils.tensorboard import SummaryWriter

from torch.utils.data import DataLoader
from data.dataset import CSV_loader

import torch
import torch.nn as nn
from models.model import MLP

from engine.train import train
from utils.metrics import accuracy


def main():

    exp_name = f"exp_{int(time.time())}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    writer = SummaryWriter(f"runs/{exp_name}")
    logger = get_logger(log_dir=f"logs/{exp_name}")

    # ------

    config = load_config("configs/config.yaml")

    batch_size = config["train"]["batch_size"]
    lr = config["train"]["lr"]
    epochs = config["train"]["epochs"]

    data_path = config["data"]["path"]

    # ------

    categorical_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]

    train_dataset, test_dataset = CSV_loader(data_path, categorical_cols=categorical_cols)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    dataloader = (train_loader, test_loader)

    # ------

    model = MLP(input_dim=config["model"]["input_dim"])
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr
    )

    # ------

    train(model, dataloader, epochs, optimizer, loss_fn, 
                                      device, visualizer=(logger, writer))

    # ------

    torch.save(model.state_dict(), "models/model.pth")

    model.eval() 
    for X, y in test_loader:
        outputs = model(X)
        labels = y
    
    logger.info("Train complete")
    logger.info(f"accuracy : {100*accuracy(outputs, labels):.4f} %")

if __name__ == "__main__":
    main()