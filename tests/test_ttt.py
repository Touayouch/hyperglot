"""Le TTT d'entraînement doit calculer EXACTEMENT ce que fait l'inférence (validée contre vLLM)."""

import torch

from hyperglot.model.eagle3_head import Eagle3Config, Eagle3Head


def make_head() -> Eagle3Head:
    torch.manual_seed(0)
    head = Eagle3Head(Eagle3Config(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                                   vocab_size=50, draft_vocab_size=20, rope_theta=10000.0))
    head.set_vocab_mapping(torch.arange(0, 40, 2))
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0, 0.3)
    return head.double().eval()


def inference_logits(head, tok_emb, aux, i: int, steps: int) -> list[torch.Tensor]:
    """Simule Eagle3Drafter : contexte = paires 0..i, puis on ajoute des positions avec les VRAIS tokens."""
    emb = tok_emb[0, 1 : i + 2]
    hidden = head.fuse(aux[0, : i + 1])
    out = []
    for r in range(steps):
        logits, h_out = head.step(emb[None], hidden[None], torch.arange(hidden.shape[0]))
        out.append(logits[0, -1])
        if r + 1 < steps:
            emb = torch.cat([emb, tok_emb[0, i + 2 + r : i + 3 + r]])
            hidden = torch.cat([hidden, h_out[0, -1:]])
    return out


def test_ttt_matches_sequential_inference():
    head = make_head()
    t, steps = 12, 3
    torch.manual_seed(1)
    tok_emb = torch.randn(1, t, 32, dtype=torch.float64)
    aux = torch.randn(1, t, 96, dtype=torch.float64)
    with torch.no_grad():
        ttt = head.ttt_forward(tok_emb, aux, steps)
        for i in range(t):
            n_valid = min(steps, t - 1 - i)  # le token d'entrée x_{i+1+s} doit exister
            if n_valid <= 0:
                continue
            ref = inference_logits(head, tok_emb, aux, i, n_valid)
            for s in range(n_valid):
                assert torch.allclose(ttt[s][0, i], ref[s], atol=1e-9), f"écart chaîne {i}, pas {s}"


def test_ttt_gradients_flow():
    head = make_head().float().train()
    tok_emb = torch.randn(1, 8, 32)
    aux = torch.randn(1, 8, 96)
    loss = sum(l.logsumexp(-1).mean() for l in head.ttt_forward(tok_emb, aux, 3))
    loss.backward()
    assert head.fc.weight.grad is not None and head.midlayer.self_attn.q_proj.weight.grad.abs().sum() > 0


def test_ttt_chunks_match_full_attention(monkeypatch):
    """Le calcul par blocs donne les mêmes logits et les mêmes gradients qu'en un seul bloc."""
    from hyperglot.model import eagle3_head

    head = make_head()
    torch.manual_seed(2)
    tok_emb = torch.randn(1, 13, 32, dtype=torch.float64)
    aux = torch.randn(1, 13, 96, dtype=torch.float64)
    results = []
    for chunk in (512, 5):
        monkeypatch.setattr(eagle3_head, "TTT_CHUNK", chunk)
        head.zero_grad()
        logits = head.ttt_forward(tok_emb, aux, 3)
        sum(l.logsumexp(-1).mean() for l in logits).backward()
        results.append((torch.stack(logits).detach(), head.fc.weight.grad.clone(), head.midlayer.self_attn.q_proj.weight.grad.clone()))
    for full, chunked in zip(*results):
        assert torch.allclose(full, chunked, atol=1e-9)
