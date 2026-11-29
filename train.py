import torch
import data


def train(model, train_data, device, steps, T, B, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(steps):
        x, y = data.get_batch(train_data, T, B)                    # a random batch
        x, y = x.to(device), y.to(device)

        _, loss = model(x, y)                   # forward

        optimizer.zero_grad()
        loss.backward()                           # compute gradients
        optimizer.step()                            # update the model

        if step % 500 == 0:
            print(f"step {step}: loss {loss.item():.3f}")