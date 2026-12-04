
import time
import torch
import torch.nn as nn

from src.autoencoder import Autoencoder


def train_autoencoder(latent_dim, denoising,
                      train_loader, val_loader,
                      device, epochs, lr, noise_std):

    # Initialize a new model
    torch.manual_seed(42)
    train_loader.generator.manual_seed(42)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    model = Autoencoder(latent_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_history = []
    val_history = []

    start_time = time.time()

    for epoch in range(epochs):

        # Training
        model.train()
        train_loss = 0.0

        for images, _ in train_loader:

            images = images.to(device)
            inputs = images

            # Add noise for Run 4 only
            if denoising:
                noise = torch.randn_like(images) * noise_std
                inputs = torch.clamp(images + noise, 0, 1)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, images)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for images, _ in val_loader:

                images = images.to(device)
                outputs = model(images)

                loss = criterion(outputs, images)

                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_loader.dataset)

        train_history.append(train_loss)
        val_history.append(val_loss)

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

    # Training time and GPU memory
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    training_time = time.time() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda" else None
    )

    return model, {
        "train_history": train_history,
        "val_history": val_history,
        "val_error": val_history[-1],
        "training_time": training_time,
        "peak_gpu_memory": peak_memory
    }
