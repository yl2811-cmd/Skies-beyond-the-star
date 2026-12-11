"""SPOCK transfer model. Preserve the released 45→30→3 classifier, extend its hidden layer with physical context."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from spock import CollisionMergerClassifier


class ArcheonSPOCK(nn.Module):
    def __init__(self):
        super().__init__()
        released = CollisionMergerClassifier().class_model
        self.input = released.input
        self.predict = released.predict
        self.register_buffer("base_mean", torch.tensor(np.r_[released.mass_means, released.orb_means, np.zeros(21)], dtype=torch.float32))
        self.register_buffer("base_scale", torch.tensor(np.r_[released.mass_stds, released.orb_stds, released.orb_stds], dtype=torch.float32))
        self.register_buffer("extra_mean",torch.zeros(24))
        self.register_buffer("extra_scale",torch.ones(24))
        self.context = nn.Linear(24,30,bias=False)
        nn.init.zeros_(self.context.weight)
        self.clock = nn.Linear(30,2)    # location and scale of log10(T/P1)
        self.passage = nn.Linear(30,3)  # Roche vs surface, log(q/R), log(v_inf/v_K)
        nn.init.zeros_(self.clock.weight)
        with torch.no_grad():
            self.clock.bias[:] = torch.tensor([3.,0.])

    def forward(self,x):
        z=(x[:,:45]-self.base_mean)/self.base_scale
        c=(x[:,45:]-self.extra_mean)/self.extra_scale
        h=torch.relu(self.input(z)+self.context(c))
        t=self.clock(h)
        return self.predict(h),t[:,0],.12+torch.nn.functional.softplus(t[:,1]),self.passage(h)


def load(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["schema"]!="kx218b-spock-transfer-1":raise ValueError("unknown checkpoint")
    model=ArcheonSPOCK()
    model.load_state_dict(data["model"],strict=True)
    return model.eval()
