
import numpy as np
import torch


def scale(
        data: torch.Tensor | np.ndarray,
        in_range: tuple[int, int] | tuple[float, float]=(0, 10000), 
        out_range: tuple[int, int] | tuple[float, float]=(-1.0, 1.0)
) -> torch.Tensor:
        
    # scale to 0-1
    data = (data - in_range[0]) / (in_range[1] - in_range[0])
    
    # scale to out_range
    data = data * (out_range[1] - out_range[0]) + out_range[0]
    
    # if torch tensor, clamp values
    if isinstance(data, torch.Tensor):
        data = data.clamp(min=out_range[0], max=out_range[1])
    elif isinstance(data, np.ndarray):
        data = np.clip(data, out_range[0], out_range[1])
    else:
        raise TypeError("data must be a torch.Tensor or numpy.ndarray")
    return data
