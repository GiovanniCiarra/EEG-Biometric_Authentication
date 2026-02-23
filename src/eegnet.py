# EEGNet con testa di embedding + classificatore

import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        input_samples: int,
        F1: int = 8,
        D: int = 2,
        kernel_length: int = 64,   # conv temporale
        dropout: float = 0.5,
        emb_dim: int = 64,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.input_samples = input_samples
        self.F1 = F1
        self.D = D
        self.emb_dim = emb_dim

        # 1) Temporal Convolution (temporale)
        self.conv_temporal = nn.Conv2d(
            in_channels=1, out_channels=F1, kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2), bias=False
        )
        self.bn1 = nn.BatchNorm2d(F1)

        # 2) Depthwise Convolution (spaziale)
        self.conv_depth = nn.Conv2d(
            in_channels=F1, out_channels=F1*D,
            kernel_size=(n_channels, 1),
            groups=F1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        self.drop1 = nn.Dropout(p=dropout)

        # 3) Separable Convolution
        self.conv_sep_depth = nn.Conv2d(
            in_channels=F1*D, out_channels=F1*D,
            kernel_size=(1, 16), padding=(0, 8),
            groups=F1*D, bias=False
        )
        self.conv_sep_point = nn.Conv2d(
            in_channels=F1*D, out_channels=F1*D,
            kernel_size=(1, 1), bias=False
        )
        self.bn3 = nn.BatchNorm2d(F1*D)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8))
        self.drop2 = nn.Dropout(p=dropout)


        # Proietta alla dimensione di embedding
        # Calcoliamo la feature-size passando un dummy
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_samples)
            f = self._features(dummy)
            flat_dim = f.shape[1]
        self.fc_embed = nn.Linear(flat_dim, emb_dim)
        #self.bn_emb = nn.BatchNorm1d(emb_dim)
        self.bn_emb = nn.LayerNorm(emb_dim)
        self.head = nn.Linear(emb_dim, n_classes)


    def _features(self, x):
        # x: (B, 1, C, T)
        x = self.conv_temporal(x)   # Convoluzione temporale
        x = self.bn1(x)             # Batch Normalization
        x = F.elu(x)                # Activation Function (ELU)

        x = self.conv_depth(x)      # Convoluzione spaziale
        x = self.bn2(x)             # Batch Normalization
        x = F.elu(x)                # Activation Function (ELU)
        x = self.pool1(x)           # Average Pooling
        x = self.drop1(x)           # Dropout

        x = self.conv_sep_depth(x)  # Convoluzione separabile (depthwise)
        x = self.conv_sep_point(x)  # Convoluzione separabile (pointwise)
        x = self.bn3(x)             # Batch Normalization
        x = F.elu(x)                # Activation Function (ELU)
        x = self.pool2(x)           # Average Pooling
        x = self.drop2(x)           # Dropout

        x = torch.flatten(x, start_dim=1) # Flatten
        return x

    def forward(self, x, return_embedding=False, l2_normalize=False):
        # x: (B, 1, C, T)

        f = self._features(x)                   # estrae features 2D e poi flatten 128
        emb = self.fc_embed(f)                  # da 128 crea embedding 64
        emb = self.bn_emb(emb)                  # Batch Normalization
        emb = F.elu(emb)                        # ELU
        if l2_normalize:                        
            emb = F.normalize(emb, p=2, dim=1)  # normalizzazione per vettori unitari (più facili da confrontare)    
        if return_embedding:
            return emb                          # ritorno l'embedding
        logits = self.head(emb)
        return logits                           # altrimenti ritorno i logits per classificazione 


