import torch
import torch.nn.functional as F


def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    returns = []
    gae = 0
    next_value = 0

    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_value - values[step]
        gae = delta + gamma * lam * gae
        next_value = values[step]
        returns.insert(0, gae + values[step])

    return returns


def ppo_update(
    model,
    optimizer,
    states,
    actions,
    old_log_probs,
    returns,
    advantages,
    clip_eps=0.2,
    ppo_epochs=10,
    seq_len=None,
):
    #print("states:", states.shape)
    #print("actions:", actions.shape)
    #print("returns:", returns.shape)
    for _ in range(ppo_epochs):

        if seq_len is None:
            logits, values, _ = model(states.unsqueeze(0))
            logits = logits.squeeze(0)
            values = values.squeeze(0)

        else:
            logits_list = []
            values_list = []

            hidden = None
            T = states.size(0)

            for start in range(0, T, seq_len):
                end = start + seq_len
                chunk = states[start:end]  # [seq_len, input_dim]

                chunk = chunk.unsqueeze(0)  # [1, seq_len, input_dim]

                logits_chunk, values_chunk, hidden = model(chunk, hidden)

                logits_list.append(logits_chunk.squeeze(0))
                values_list.append(values_chunk.squeeze(0))

                hidden = (hidden[0].detach(), hidden[1].detach())

            logits = torch.cat(logits_list, dim=0)
            values = torch.cat(values_list, dim=0)

        values = values.view(-1)
        returns = returns.view(-1)
        advantages = advantages.view(-1)

        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        ratio = torch.exp(log_probs - old_log_probs)

        surr1 = ratio * advantages
        surr2 = torch.clamp(
            ratio, 1 - clip_eps, 1 + clip_eps
        ) * advantages

        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = F.mse_loss(values, returns)

        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()