import time
from pprint import pformat

from utils.config import parse_args
from utils.logger import get_logger 
from torch.utils.tensorboard import SummaryWriter

from torch.utils.data import DataLoader
from data.dataset import CSV_loader

import torch
import torch.nn as nn
from models.model import MLP

from engine.train import train


def count_parameters(model):
    return sum(param.numel() for param in model.parameters())


def count_trainable_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def log_experiment_info(logger, exp_name, cfg, device, model, optimizer, loss_fn, dataloader, categorical_cols):
    train_loader, vaild_loader, test_loader = dataloader

    logger.info(
    """
    Experiment: %s
    Device: %s
    Config:
    %s
    Categorical columns: %s
    Dataset sizes | train: %d | valid: %d | test: %d
    DataLoader | batch_size: %d | train_shuffle: True | valid_shuffle: True | test_shuffle: False
    Model architecture: %s
    Model parameters | total: %d | trainable: %d
    Loss function: %s
    Optimizer: %s
    Optimizer settings: 
    %s
    """,
        exp_name,
        device,
        pformat(cfg, sort_dicts=False),
        categorical_cols,
        len(train_loader.dataset),
        len(vaild_loader.dataset),
        len(test_loader.dataset),
        train_loader.batch_size,
        model,
        count_parameters(model),
        count_trainable_parameters(model),
        loss_fn.__class__.__name__,
        optimizer.__class__.__name__,
        pformat(optimizer.defaults, sort_dicts=False),
    )

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = f"exp_{int(time.time())}"
    
    writer = SummaryWriter(f"runs/{exp_name}")
    logger = get_logger(log_dir=f"logs/{exp_name}")

    # ------

    cfg = parse_args()

    batch_size = cfg["train"]["batch_size"]
    lr = cfg["train"]["lr"]
    epochs = cfg["train"]["epochs"]

    data_path = cfg["data"]["path"]

    # ------
    logger.info("Loading dataset...")

    categorical_cols = []

    train_dataset, vaild_dataset, test_dataset = CSV_loader(data_path, categorical_cols=categorical_cols, logger=logger)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    vaild_loader = DataLoader(vaild_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    dataloader = (train_loader, vaild_loader, test_loader)

    # ------
    logger.info("Building experiment...")

    model = MLP(input_dim=cfg["model"]["input_dim"], num_classes=cfg["model"]["num_classes"])
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )

    # ------

    log_experiment_info(
        logger,
        exp_name,
        cfg,
        device,
        model,
        optimizer,
        loss_fn,
        dataloader,
        categorical_cols,
    )

    # ------

    logger.info("Start training...")
    train(
        model, 
        dataloader, 
        epochs, 
        optimizer, 
        loss_fn, 
        device, 
        visualizer=(logger, writer)
    )

    # ------

    torch.save(model.state_dict(), "models/model.pth")

if __name__ == "__main__":
    main()
