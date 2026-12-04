# MNIST Digit Classification with PyTorch CNN

A beginner-friendly PyTorch project that trains a Convolutional Neural Network (CNN) to classify handwritten digits from the MNIST dataset.

The notebook automatically selects the best available compute device in this order:

1. **CUDA** — NVIDIA GPU (`cuda:0`)
2. **XPU** — Intel GPU (`xpu:0`)
3. **CPU** — fallback (`cpu`)

## Features

- Downloads the MNIST training and test datasets using `torchvision`.
- Converts images to tensors and normalizes pixel values.
- Calculates the mean and standard deviation from the training images.
- Loads the data in batches using `DataLoader`.
- Builds a CNN using `nn.Conv2d`, `nn.ReLU`, `nn.MaxPool2d`, and `nn.Linear`.
- Trains the network using backpropagation and the Adam optimizer.
- Evaluates test loss and classification accuracy.
- Displays a test image with its actual label, predicted label, and confidence.

## Requirements

- Python 3.10 or newer (use a Python version supported by your installed PyTorch build).
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- A Jupyter environment (Jupyter Notebook or JupyterLab)

Install the general dependencies:

```bash
python -m pip install torch torchvision numpy pandas matplotlib jupyter
```

For GPU acceleration, install a PyTorch build compatible with your hardware and drivers. Follow the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

Intel XPU support requires a PyTorch build with XPU support and compatible Intel GPU drivers/runtime. NVIDIA CUDA support requires a compatible CUDA-enabled PyTorch build and NVIDIA driver.

## Device selection

The notebook uses this device-selection function:

```python
import torch

def get_device():
    # 1. NVIDIA GPU
    if torch.cuda.is_available():
        return torch.device("cuda:0")

    # 2. Intel GPU
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu:0")

    # 3. CPU fallback
    return torch.device("cpu")


DEVICE = get_device()
print("Selected device:", DEVICE)
```

Only one device is selected. CUDA takes priority over XPU, and XPU takes priority over CPU.

The notebook deliberately does not call `torch.set_default_device(DEVICE)`. Dataset loading and `DataLoader` batches can remain on the CPU; each batch is explicitly transferred to the selected device inside the training and evaluation loops:

```python
images = images.to(DEVICE)
labels = labels.to(DEVICE)
```

The model is moved to the same device with:

```python
model = MNISTModel(numChannels=1, classes=10).to(DEVICE)
```

## Dataset and preprocessing

MNIST contains grayscale handwritten digit images. Each image is 28 × 28 pixels and belongs to one of 10 classes (`0` through `9`).

`transforms.ToTensor()` converts a PIL image into a tensor with shape:

```text
[channels, height, width] = [1, 28, 28]
```

It also scales the original pixel values from `[0, 255]` to `[0.0, 1.0]`.

The notebook calculates the mean and standard deviation of the training pixels and applies:

```python
transforms.Normalize(mean=(mean,), std=(std,))
```

This normalizes each pixel using:

```text
normalized_pixel = (pixel - mean) / std
```

## CNN architecture

The model accepts a batch of grayscale images with shape:

```text
[batch_size, 1, 28, 28]
```

Its layers are:

| Layer | Configuration | Output shape (per image) |
|---|---|---|
| Input | Grayscale image | `1 × 28 × 28` |
| Conv2d | 1 → 32 channels, kernel 3 × 3 | `32 × 26 × 26` |
| ReLU | Activation | `32 × 26 × 26` |
| MaxPool2d | Kernel 2 × 2, stride 2 | `32 × 13 × 13` |
| Conv2d | 32 → 64 channels, kernel 3 × 3 | `64 × 11 × 11` |
| ReLU | Activation | `64 × 11 × 11` |
| MaxPool2d | Kernel 2 × 2, stride 2 | `64 × 5 × 5` |
| Flatten | `64 × 5 × 5` → `1600` | `1600` |
| Linear | 1600 → 128 | `128` |
| ReLU | Activation | `128` |
| Linear | 128 → 10 | `10` |
| LogSoftmax | `dim=1` | `10` log-probabilities |

The final 10 values correspond to the 10 digit classes.

## Training

The notebook uses:

- **Loss:** `nn.NLLLoss()`
- **Optimizer:** `torch.optim.Adam`
- **Learning rate:** `0.001`
- **Batch size:** `256`
- **Training mode:** `model.train()`

The model returns log-probabilities through `nn.LogSoftmax(dim=1)`, so `nn.NLLLoss()` is the matching loss function.

Each training batch follows these steps:

1. Move images and labels to the selected device.
2. Run the forward pass.
3. Calculate the loss.
4. Clear old gradients with `optimizer.zero_grad()`.
5. Calculate gradients with `loss.backward()`.
6. Update parameters with `optimizer.step()`.

## Evaluation

The model is switched to evaluation mode with `model.eval()`.

Evaluation runs inside `torch.no_grad()` to avoid calculating gradients. The notebook calculates:

- Average test loss.
- Number of correct predictions.
- Number of incorrect predictions.
- Test accuracy.

Accuracy is calculated as:

```text
accuracy = (correct_predictions / total_samples) * 100
```

## Visualizing a prediction

The notebook selects one test image, predicts its digit, and calculates confidence from the model's log-probabilities:

```python
probabilities = prediction.exp()
confidence = probabilities.max(dim=1).values.item() * 100
```

The image tensor is moved to the CPU before passing it to Matplotlib:

```python
image_to_display = first_image.squeeze().cpu().numpy()
```

The resulting plot displays the image, actual label, predicted label, and confidence.

## Running the project

1. Install the dependencies and a compatible PyTorch build.
2. Open the notebook in Jupyter.
3. Run the cells from top to bottom.
4. Check the printed `Selected device` to confirm which device PyTorch chose.
5. Review the test metrics and the final prediction visualization.

The MNIST dataset is downloaded automatically into the `./datasets` directory the first time the notebook runs.

## Notes

- The notebook's CNN architecture is designed for 28 × 28 MNIST images.
- `shuffle=True` is used for the training DataLoader; the test DataLoader uses `shuffle=False`.
- CPU execution works as a fallback, although training may be slower.
- GPU availability depends on the installed PyTorch build and the relevant drivers/runtime.
