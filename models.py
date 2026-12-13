import torch
import torch.nn as nn
import logging
from utils import MyDataParallel
from torchvision.models import resnet18
from datasets import xshape_dict, nclasses_dict
import numpy as np

act_dict = {"relu": nn.ReLU(), "leaky_relu": nn.LeakyReLU(0.2)}

supported_ds = {
    "fc2": ["cifar10", "cifar100", "stl10"],
    "resnet18": ["cifar10", "cifar100", "stl10"],
    "convnet": ["cifar10", "cifar100", "stl10"]
}

model_type_dict = {"fc2": "fc", "resnet18": "conv", "convnet": "conv"}


def unwrap_model(model):
  return model.module if hasattr(model, "module") else model


def resolve_parameter_index(model, param_index):
  actual_model = unwrap_model(model)
  named_params = list(actual_model.named_parameters())
  idx = param_index if param_index >= 0 else len(named_params) + param_index
  if idx < 0 or idx >= len(named_params):
    raise IndexError(f"Parameter index {param_index} resolved to {idx}, out of range [0, {len(named_params)})")
  return idx


def get_parameter_name(model, param_index):
  actual_model = unwrap_model(model)
  idx = resolve_parameter_index(actual_model, param_index)
  return list(actual_model.named_parameters())[idx][0]


def get_attack_layer_input(model, x, attack_index):
  """
  Return logits and the activation fed into the attacked parameter layer.

  For Linear weight attacks, CPA separates the input to that Linear layer.
  This helper captures exactly that tensor, which is needed for deeper FC layers.
  """
  actual_model = unwrap_model(model)
  param_name = get_parameter_name(actual_model, attack_index)
  module_name = param_name.rsplit(".", 1)[0]
  target_module = dict(actual_model.named_modules()).get(module_name)

  if target_module is None:
    raise ValueError(f"Could not resolve module for parameter '{param_name}'")

  captured = {}

  def hook_fn(module, inputs, output):
    captured["layer_input"] = inputs[0]

  handle = target_module.register_forward_hook(hook_fn)
  try:
    logits = model(x)
  finally:
    handle.remove()

  if "layer_input" not in captured:
    raise RuntimeError(f"Failed to capture input for attacked layer '{module_name}'")

  return logits, captured["layer_input"]

def get_model(model_name, ds, h_dim, dataparallel=True, load_path=None):
  logger = logging.getLogger()
  if ds not in supported_ds[model_name]:
    raise ValueError(f"{model_name} does not support {ds}")

  model = model_class_dict[model_name](ds = ds, h_dim = h_dim)
  pretrained = model.pretrained

  if pretrained:
    logger.info(f"\nUsing Pretrained model for {model_name}")
  elif load_path is not None and pretrained == False:
    logger.info(f"\nLoading model from {load_path}")
    state_dict = torch.load(load_path, map_location="cpu")
    model.load_state_dict(state_dict)

  if dataparallel:
    device_list = [i for i in range(torch.cuda.device_count())]
    model = MyDataParallel(model, device_ids=device_list)

  return model

class FC2(nn.Module):
  def __init__(self, ds = "cifar10", act = "relu", h_dim = 256, **kwargs):
    super().__init__()
    act_fn = act_dict[act]

    x_dim = np.prod(xshape_dict[ds])
    n_classes = nclasses_dict[ds]

    self.net = nn.Sequential(
      nn.Linear(x_dim, h_dim),
      act_fn
    )

    self.final = nn.Linear(h_dim, n_classes)
    self.cpa_attack_layer_index = 0
    self.model_type = "fc"
    self.attack_index = 0
    self.pretrained = False

  def forward(self, x, return_z=False, **kwargs):
    x = torch.flatten(x, start_dim=1, end_dim=-1)
    z = self.net(x)
    logits = self.final(z)

    if return_z:
      return logits, z
    return logits


class ConvNet(nn.Module):
  def __init__(self, ds = "stl10", act = "relu", h_dim = 256, fc_dim = 128, **kwargs):
    super().__init__()
    act_fn = act_dict[act]

    n_classes = nclasses_dict[ds]
    input_channels = 3

    self.conv_layer = nn.Sequential(
      # Layer 1
      nn.Conv2d(input_channels, 64, kernel_size = 3, stride = 1, padding = 1),
      act_fn,
      nn.MaxPool2d(kernel_size = 2, stride = 2)
    )

    if ds == "cifar10" or ds == "cifar100":
      conv_output_dim = 64 * 16 * 16
    elif ds == "stl10":
      conv_output_dim = 64 * 48 * 48
    else:
      conv_output_dim = 64 * 16 * 16

    self.fc_layer = nn.Sequential(
      nn.Linear(conv_output_dim, h_dim),
      act_fn,
      nn.Linear(h_dim, fc_dim),
      act_fn
    )

    self.final = nn.Linear(fc_dim, n_classes)

    self.model_type = "conv"
    self.attack_index = 2
    self.pretrained = False

  def forward(self, x, return_z=False, **kwargs):
    x = self.conv_layer(x)
    z = torch.flatten(x, start_dim = 1, end_dim = -1)
    features = self.fc_layer(z)
    logits = self.final(features)

    if return_z:
      return logits, z
    return logits

class ResNet18(nn.Module):
  def __init__(self, ds = "cifar10", h_dim = 512, **kwargs):
    super().__init__()
    n_classes = nclasses_dict[ds]

    self.model = resnet18(weights=None)

    self.model.avgpool = nn.Flatten()

    if ds == "cifar10":
      in_features = 512 * 4 * 4
      self.model.conv1 = nn.Conv2d(3, 64, kernel_size = 3, stride = 1, padding = 1, bias = False)
      self.model.maxpool = nn.Identity()
    elif ds == "cifar100":
      in_features = 512 * 4 * 4
      self.model.conv1 = nn.Conv2d(3, 64, kernel_size = 3, stride = 1, padding = 1, bias = False)
      self.model.maxpool = nn.Identity()
    elif ds == "stl10":
      in_features = 512 * 3 * 3
    else:
        raise ValueError(f"Dataset {ds} not configured for ResNet18")

    self.model.fc = nn.Sequential(
      nn.Linear(in_features, h_dim),
      nn.ReLU(),
      nn.Linear(h_dim, n_classes)
    )

    self.model_type = "conv"
    self.attack_index = -4
    self.pretrained = False

  def forward(self, x, return_z=False, **kwargs):
    features = self.model.conv1(x)
    features = self.model.bn1(features)
    features = self.model.relu(features)
    features = self.model.maxpool(features)

    features = self.model.layer1(features)
    features = self.model.layer2(features)
    features = self.model.layer3(features)
    features = self.model.layer4(features)

    z = self.model.avgpool(features)
    logits = self.model.fc(z)

    if return_z:
      return logits, z
    return logits

model_class_dict = {"fc2": FC2, "resnet18": ResNet18, "convnet": ConvNet}
