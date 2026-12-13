import argparse
import time
import torch.nn as nn
from log_utils import TrainLog
from datasets import get_dataloaders, ds_dict
from models import model_class_dict, get_model
import logging
from utils import (
    get_device,
    test,
    get_opt,
    get_sch,
    train_epoch,
    save_model,
    exp_path_base,
    setup,
)

JOB_NAME = "train"

def train(args):
  device = get_device()

  # === Setup ===
  exp_path = f"{exp_path_base}/{args.ds}/{args.model}/"
  logger = setup(exp_path = exp_path, log_file = "train.log")
  logger.info(f"\nTraining {args.model} model on {args.ds} dataset for {args.epochs} epochs")
  device = get_device()

  # === Data ===
  dl_train, dl_test = get_dataloaders(args.ds, batch_size = args.batch_size)

  # === Model ===
  model = get_model(model_name = args.model, ds = args.ds, h_dim = args.h_dim)
  model = model.to(device)

  # === Opt, Sch, Criterion ===
  opt = get_opt(model.parameters(), args.opt, args.lr, weight_decay = args.weight_decay, momentum = args.momentum)
  sch = get_sch(args.sch, opt, args.epochs)
  criterion = nn.CrossEntropyLoss()

  # === TrainLog ===
  train_log = TrainLog(
    metrics = ["epoch", "train_loss", "test_loss", "train_acc", "test_acc"],
    pkl_file = exp_path + "/train.pickle",
    args = args,
    wandb_tags = [args.ds, args.model, "train"],
    project = args.project,
    dry_run = args.dry_run
  )

  # === Training ===
  for epoch in range(args.epochs):
    start = time.time()
    train_loss, train_acc = train_epoch(model, dl_train, opt, criterion, disable_pbar = args.disable_pbar)

    if sch:
      sch.step()

    test_loss, test_acc = test(model, dl_test, criterion)
    end = time.time()

    logger.info(
      f"Epoch: {epoch} train_loss: {train_loss:.3f} test_loss:"
      f" {test_loss:.3f} train_acc: {train_acc*100:.2f}% test_acc:"
      f" {test_acc*100:.2f}% time: {end-start:.1f}"
    )
    train_log.append([epoch, train_loss, test_loss, train_acc, test_acc])

    train_log.save_to_disk()
    save_model(model, exp_path + "model.pt")

if __name__ == "__main__":
  logger = logging.getLogger()
  start = time.time()
  parser = argparse.ArgumentParser(description="Train")
  parser.add_argument(
    "--model",
    type = str,
    required=True,
    help="Model name",
    choices = model_class_dict.keys()
  )
  parser.add_argument(
    "--ds",
    type=str,
    required=True,
    help="dataset",
    choices=ds_dict.keys(),
  )

  parser.add_argument(
    "--opt",
    type=str,
    required=True,
    choices=["sgd", "adam"],
    help="optimizer",
  )
  parser.add_argument(
    "--sch",
    type=str,
    required=True,
    choices=["none", "cosine"],
    help="scheduler",
  )
  parser.add_argument("--batch_size", type=int, required=True, help="batch size")
  parser.add_argument("--epochs", type=int, required=True, help="epochs")
  parser.add_argument(
    "--h_dim",
    type=int,
    required=True,
    help="hidden dimension",
  )
  parser.add_argument("--lr", type=float, required=True, help="learning rate")
  parser.add_argument("--weight_decay", type=float, required=True, help="weight decay")
  parser.add_argument("--momentum", type=float, required=True, help="momentum")

  parser.add_argument(
    "--project",
    type=str,
    default="ssure",
    help="Weights & Biases project name",
  )
  parser.add_argument("--disable_pbar", action="store_true", help="disable pbar")
  parser.add_argument("--dry_run", action="store_true", help="disables wandb logging")

  args = parser.parse_args()
  # Train locally
  train(args)
  end = time.time()
  runtime = end - start
  logger.info("\nRuntime: {:.2f} s".format(runtime))
