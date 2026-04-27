import torch
import torch.nn.functional as F


def compute_gae(rewards, values, last_value=0.0, gamma=0.99, lam=0.95):
    """
    rewards: list of floats
    values:  list of scalar tensors (detached)
    last_value: float, bootstrap value for truncated episodes (0 if terminal)
    """
    returns = []
    gae = 0
    next_value = last_value

    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_value - values[step].item()
        gae = delta + gamma * lam * gae
        next_value = values[step].item()
        returns.insert(0, gae + values[step].item())

    return returns


def ppo_update(
    model,
    optimizer,
    states,         # [T, input_dim]
    actions,        # [T]  — scalar tensors stacked
    old_log_probs,  # [T]  — scalar tensors stacked
    returns,        # [T]
    advantages,     # [T]
    init_hidden,    # tuple (h, c) or None
    clip_eps=0.2,
    ppo_epochs=4,
    seq_len=8,
):
    for _ in range(ppo_epochs):
        if seq_len is None:
            logits, values, _ = model(states.unsqueeze(0))
            logits = logits.squeeze(0)
            values = values.squeeze(-1).reshape(-1)
        else:
            logits_list = []
            values_list = []
            T = states.size(0)

            # Always re-start from the stored initial hidden state
            if init_hidden is not None:
                hidden = (init_hidden[0].clone(), init_hidden[1].clone())
            else:
                hidden = None

            for start in range(0, T, seq_len):
                chunk = states[start:start + seq_len].unsqueeze(0)  # [1, chunk_len, input_dim]
                logits_chunk, values_chunk, hidden = model(chunk, hidden)

                # logits_chunk: [1, chunk_len, 4] → [chunk_len, 4]
                # values_chunk: [1, chunk_len, 1] → [chunk_len]
                logits_list.append(logits_chunk.squeeze(0))   # [chunk_len, 4]
                values_list.append(values_chunk.squeeze())    # [chunk_len] or scalar if len=1

                hidden = (hidden[0].detach(), hidden[1].detach())

            logits = torch.cat(logits_list, dim=0)              # [T, 4]
            values = torch.cat([v.view(-1) for v in values_list], dim=0)  # [T]

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)   # [T]
        entropy = dist.entropy().mean()

        # Both [T] — ratio is [T], no broadcasting issues
        ratio = torch.exp(log_probs - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages

        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = F.mse_loss(values, returns)
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()