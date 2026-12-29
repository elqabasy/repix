import numpy as np


def _pad_horizontal(channel):
    return np.pad(channel, ((0, 0), (1, 1)), mode="edge")


def _pad_vertical(channel):
    return np.pad(channel, ((1, 1), (0, 0)), mode="edge")


def isotropic(channel, mask, iterations=50, dt=0.05):
    channel = channel.copy()
    for _ in range(iterations):
        horizontal = _pad_horizontal(channel)
        vertical = _pad_vertical(channel)
        laplacian = horizontal[:, 2:] - 2 * channel + horizontal[:, :-2]
        laplacian += vertical[2:, :] - 2 * channel + vertical[:-2, :]
        channel[mask] += dt * laplacian[mask]
        channel = np.clip(channel, 0, 1)
    return channel


def anisotropic(channel, mask, iterations=50, dt=0.1, k=0.2):
    channel = channel.copy()
    for _ in range(iterations):
        uy, ux = np.gradient(channel)
        magnitude = np.sqrt(ux**2 + uy**2)
        coefficient = np.exp(-(magnitude / k) ** 2)
        divergence = np.zeros_like(channel)
        divergence[1:-1, 1:-1] = (
            coefficient[1:-1, 2:] * ux[1:-1, 2:]
            - coefficient[1:-1, :-2] * ux[1:-1, :-2]
            + coefficient[2:, 1:-1] * uy[2:, 1:-1]
            - coefficient[:-2, 1:-1] * uy[:-2, 1:-1]
        )
        channel[mask] += dt * divergence[mask]
        channel = np.clip(channel, 0, 1)
    return channel


def tv(channel, mask, iterations=200, dt=0.02, epsilon=1e-4):
    channel = channel.copy()
    channel[mask] = channel[~mask].mean() if np.any(~mask) else 0.5
    for _ in range(iterations):
        uy, ux = np.gradient(channel)
        magnitude = np.sqrt(ux**2 + uy**2 + epsilon**2)
        divergence = np.zeros_like(channel)
        divergence[1:-1, 1:-1] = (
            ux[1:-1, 2:] / magnitude[1:-1, 2:]
            - ux[1:-1, :-2] / magnitude[1:-1, :-2]
            + uy[2:, 1:-1] / magnitude[2:, 1:-1]
            - uy[:-2, 1:-1] / magnitude[:-2, 1:-1]
        )
        channel[mask] += dt * divergence[mask]
        channel = np.clip(channel, 0, 1)
    return channel


def inpaint(source, mask, method):
    result = source.copy()
    for channel_index in range(3):
        channel = result[..., channel_index]
        if method == "isotropic":
            channel = isotropic(channel, mask)
        elif method == "anisotropic":
            channel = anisotropic(channel, mask)
        else:
            channel = tv(channel, mask)
        result[..., channel_index] = channel
    return result
