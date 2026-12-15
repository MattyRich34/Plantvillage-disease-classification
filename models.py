import torch.nn as nn



# The demo CNN 
class PlantCNN(nn.Module):
    """Same layers as the lecture's demo CNN, with 3 input channels
    and 38 outputs. Shapes for one batch of B images, written C x H x W:

      Input                        B x   3 x 64 x 64
      Conv 7x7, 64, padding 3      B x  64 x 64 x 64   
      MaxPool2d(2)                 B x  64 x 32 x 32  
      Conv 3x3, 128 (x2)           B x 128 x 32 x 32   
      MaxPool2d(2)                 B x 128 x 16 x 16
      Conv 3x3, 256 (x2)           B x 256 x 16 x 16   
      MaxPool2d(2)                 B x 256 x  8 x  8
      Flatten                      B x 16384           
      Linear 128 -> 64 -> 38       B x 38              
                                                       
    Output size check, conv layers: (n + 2p - f) / s + 1
      7x7 conv, pad 3: (64 + 6 - 7) / 1 + 1 = 64
      3x3 conv, pad 1: (32 + 2 - 3) / 1 + 1 = 32
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2: two 3x3 convs
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3: two 3x3 convs
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Fully connected layers at the end, like the slide:
        # Flatten -> Linear 128 -> Linear 64 -> Linear num_classes,
        # with Dropout 0.5 between them (randomly drops neurons during
        # training to reduce overfitting; turned off by model.eval()).
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int):
    if name == "cnn":
        return PlantCNN(num_classes)
    raise ValueError(f"unknown model '{name}' (only 'cnn' is available)")


def count_params(net) -> int:
    """Total learnable numbers (weights + biases), like counting in lecture."""
    return sum(p.numel() for p in net.parameters())
