import torch
import data

@torch.no_grad()
def estimate_loss(model, split_data, device, T, B, eval_batches=200): 
    losses = []
    for _ in range(eval_batches):
        x, y = data.get_batch(split_data, T, B)
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())    # .item() gives a plain number
    return sum(losses) / len(losses)                      # the average

def train(model, train_data, val_data, device, steps, T, B, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(steps):
        x, y = data.get_batch(train_data, T, B)                    # a random batch
        x, y = x.to(device), y.to(device)

        _, train_loss = model(x, y)                   # forward

        optimizer.zero_grad()
        train_loss.backward()                           # compute gradients
        optimizer.step()                            # update the model

        if step % 500 == 0:
          train_avg = estimate_loss(model, train_data, device, T, B)
          val_avg = estimate_loss(model, val_data, device, T, B)
          print(f"step {step}: train {train_avg:.3f} | eval {val_avg:.3f}")
            