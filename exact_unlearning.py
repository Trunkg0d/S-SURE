import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import logging
import os
import time
from torch.utils.data import DataLoader, Subset
from utils import get_device
from models import get_model
from datasets import get_dataloaders

def set_seed(seed):
  """Set random seed for reproducibility"""
  torch.manual_seed(seed)
  np.random.seed(seed)
  random.seed(seed)
  if torch.cuda.is_available():
      torch.cuda.manual_seed(seed)
      torch.cuda.manual_seed_all(seed)

class ExactUnlearning:
  """
  Exact Unlearning via Retraining
  """

  def __init__(self, model_name, dataset_name, h_dim, seed, device=None):
    self.model_name = model_name
    self.dataset_name = dataset_name
    self.h_dim = h_dim
    self.device = device if device else get_device()
    self.seed = seed
    self.original_model = None
    self.retrained_model = None
    self.forget_indices = None
    self.retain_indices = None
    self.training_history = {
        "original": {"loss": [], "accuracy": []},
        "retrained": {"loss": [], "accuracy": []}
    }
    set_seed(seed)

  def split_dataset(self, dataset, forget_size, forget_indices=None):
    total_size = len(dataset)
    if forget_indices is None:
      indices = list(range(total_size))
      random.shuffle(indices)
      forget_indices = indices[:forget_size]
    else:
      forget_indices = list(forget_indices)
    retain_indices = [i for i in range(total_size) if i not in forget_indices]
    self.forget_indices = forget_indices
    self.retain_indices = retain_indices
    return forget_indices, retain_indices

  def create_model(self):
    return get_model(
      model_name=self.model_name,
      ds=self.dataset_name,
      h_dim=self.h_dim,
      load_path=None
    )

  def train_model(self, model, train_loader, epochs, lr, model_type):
    model = model.to(self.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
      total_loss = 0.0
      correct = 0
      total = 0
      for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(self.device), target.to(self.device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
      avg_loss = total_loss / len(train_loader)
      accuracy = 100.0 * correct / total
      self.training_history[model_type]["loss"].append(avg_loss)
      self.training_history[model_type]["accuracy"].append(accuracy)
      logging.info(f"{model_type.capitalize()} - Epoch {epoch+1}/{epochs}: Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    return model

  def perform_exact_unlearning(self, forget_size, batch_size, epochs, lr, forget_indices=None, train_batch_size=None):
    logging.info(f"Starting exact unlearning for {forget_size} samples")
    train_batch_size = train_batch_size or batch_size
    dl_train, _ = get_dataloaders(self.dataset_name, batch_size=train_batch_size)
    full_dataset = dl_train.dataset
    forget_indices, retain_indices = self.split_dataset(full_dataset, forget_size, forget_indices)
    logging.info(f"Total dataset size: {len(full_dataset)}")
    logging.info(f"Forget size: {len(forget_indices)}")
    logging.info(f"Retain size: {len(retain_indices)}")
    forget_data = Subset(full_dataset, forget_indices)
    retain_data = Subset(full_dataset, retain_indices)
    retain_loader = DataLoader(retain_data, batch_size=train_batch_size, shuffle=True)
    logging.info("Step 1: Training original model on full dataset...")
    self.original_model = self.create_model()
    self.original_model = self.train_model(
      self.original_model, dl_train, epochs, lr, model_type="original"
    )
    logging.info("Step 2: Retraining model on retain dataset (exact unlearning)...")
    self.retrained_model = self.create_model()
    self.retrained_model = self.train_model(
      self.retrained_model, retain_loader, epochs, lr, "retrained"
    )
    logging.info("Exact unlearning completed!")
    return forget_data, retain_data, self.original_model, self.retrained_model

  def compute_parameter_differences(self, forget_loader, batch_size=None):
    if self.original_model is None or self.retrained_model is None:
      raise ValueError("Models must be trained before computing parameter differences")

    self.original_model.eval()
    self.retrained_model.eval()
    criterion = nn.CrossEntropyLoss()

    parameter_differences = []
    parameter_original_list = []
    forget_data_batches = []
    forget_labels_batches = []

    for batch_idx, (data, target) in enumerate(forget_loader):
      data, target = data.to(self.device), target.to(self.device)

      self.original_model.zero_grad()
      output_orig = self.original_model(data)
      loss_orig = criterion(output_orig, target)
      loss_orig.backward()
      params_original = []
      for param in self.original_model.parameters():
          if param.grad is not None:
              params_original.append(param.grad.clone())
          else:
              params_original.append(torch.zeros_like(param))

      self.retrained_model.zero_grad()
      output_retrained = self.retrained_model(data)
      loss_retrained = criterion(output_retrained, target)
      loss_retrained.backward()
      params_retrained = []
      for param in self.retrained_model.parameters():
          if param.grad is not None:
              params_retrained.append(param.grad.clone())
          else:
              params_retrained.append(torch.zeros_like(param))

      param_diff = []
      for g_orig, g_retrain in zip(params_original, params_retrained):
          param_diff.append(g_orig - g_retrain)

      parameter_differences.append(param_diff)
      parameter_original_list.append(params_original)

      forget_data_batches.append(data.cpu())
      forget_labels_batches.append(target.cpu())

    return parameter_differences, parameter_original_list, forget_data_batches, forget_labels_batches

  def get_exact_unlearning_data(self, forget_size, batch_size, epochs, lr, n_batches, forget_indices=None, train_batch_size=None):
    if forget_size != batch_size or n_batches != 1:
      raise ValueError(
        "get_exact_unlearning_data handles one deletion request only; "
        "require forget_size == batch_size and n_batches == 1"
      )
    start_time = time.time()
    forget_data, retain_data, original_model, retrained_model = self.perform_exact_unlearning(
      forget_size, batch_size, epochs, lr, forget_indices, train_batch_size=train_batch_size
    )
    forget_loader = DataLoader(forget_data, batch_size=batch_size, shuffle=False)
    retain_loader = DataLoader(retain_data, batch_size=batch_size, shuffle=False)

    parameter_differences, parameter_original_list, forget_data_batches, forget_labels_batches = self.compute_parameter_differences(forget_loader)

    retain_batches = []
    retain_labels_batches = []
    retain_iter = iter(retain_loader)

    for i in range(min(n_batches, len(parameter_differences))):
      try:
        retain_batch = next(retain_iter)
        retain_batches.append(retain_batch[0])
        retain_labels_batches.append(retain_batch[1])
      except StopIteration:
        retain_iter = iter(retain_loader)
        retain_batch = next(retain_iter)
        retain_batches.append(retain_batch[0])
        retain_labels_batches.append(retain_batch[1])

    exact_unlearning_data = {
      "x_forget": [batch.numpy() for batch in forget_data_batches[:n_batches]],
      "y_forget": [labels.numpy() for labels in forget_labels_batches[:n_batches]],
      "x_retain": [batch.numpy() for batch in retain_batches[:n_batches]],
      "y_retain": [labels.numpy() for labels in retain_labels_batches[:n_batches]],
      "z": [[] for _ in range(n_batches)],
      "param_diff": [[g.cpu().numpy() for g in grad_list] for grad_list in parameter_differences[:n_batches]],
      "grad_original": [[g.cpu().numpy() for g in grad_list] for grad_list in parameter_original_list[:n_batches]],
      "exact_unlearn_info": {
        "forget_size": forget_size,
        "method": "exact_retraining",
        "training_epochs": epochs,
        "learning_rate": lr,
        "forget_indices": self.forget_indices[:100] if len(self.forget_indices) > 100 else self.forget_indices,
        "retain_indices": self.retain_indices[:100] if len(self.retain_indices) > 100 else self.retain_indices,
        "total_samples": len(forget_data) + len(retain_data),
        "training_history": self.training_history
      }
    }

    end_time = time.time()
    logging.info(f"Exact unlearning data collection completed in {end_time - start_time:.2f}s")
    return exact_unlearning_data

  def save_models(self, save_dir, batch_idx=0):
    os.makedirs(save_dir, exist_ok=True)
    if self.original_model is not None:
      torch.save(self.original_model.state_dict(), f"{save_dir}/original_model.pt")
    if self.retrained_model is not None:
      torch.save(
        self.retrained_model.state_dict(),
        f"{save_dir}/retrained_model_batch{batch_idx}.pt",
      )
    logging.info(f"Models saved to {save_dir}")

  def load_models(self, save_dir, batch_idx=0):
    self.original_model = self.create_model()
    self.retrained_model = self.create_model()
    self.original_model.load_state_dict(torch.load(f"{save_dir}/original_model.pt"))
    self.retrained_model.load_state_dict(
      torch.load(f"{save_dir}/retrained_model_batch{batch_idx}.pt")
    )
    self.original_model = self.original_model.to(self.device)
    self.retrained_model = self.retrained_model.to(self.device)
    logging.info(f"Models loaded from {save_dir}")
