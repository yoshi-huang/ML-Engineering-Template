import logging
import os

def get_logger(log_dir="logs/", name="train"):

    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False


    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"{name}.log")
    )

    latest_handler = logging.FileHandler(
        os.path.join("logs", "latest.log"), mode = "w"
    )

    for handler in [
        file_handler,
        latest_handler
    ]:
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


    return logger
