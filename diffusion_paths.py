import torch, math, numpy as np, argparse
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader as TorchDataLoader
from tqdm import tqdm, trange
import wandb, matplotlib.pyplot as plt, seaborn as sns

from intelligraphs import DataLoader
from intelligraphs.data_loaders import load_data_as_list
from intelligraphs.baseline_models.knowledge_graph_embedding_model import KGEModel
from intelligraphs.baseline_models import compute_entity_frequency
from intelligraphs.evaluators import SemanticEvaluator, post_process_data
from intelligraphs.verifier.wikidata import WDArticlesVerifier, WDMoviesVerifier

try:
    from diffusers.models.unets.unet_1d import UNet1DModel
except ModuleNotFoundError:
    try:
        from diffusers.models.unet_1d import UNet1DModel
    except ModuleNotFoundError:
        from diffusers import UNet1DModel
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

torch.set_printoptions(threshold=10_000)

total_epochs = 300
emb_dim = rel_dim = 512
num_entities, num_relations = 49, 3
latent_dim = 128

d_model, nhead, num_layers = 512, 4, 3
encoder_entity_token_count, encoder_relation_token_count = 6, 3
decoder_token_count, decoder_embedding_dim = 6, 512

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loader = DataLoader("syn-paths")
train_loader, val_loader, test_loader = loader.load_torch(batch_size=256, padding=True)
train_loader = TorchDataLoader(
    ConcatDataset([train_loader.dataset, val_loader.dataset]),
    batch_size=256,
    shuffle=True,
)


wandb.login(key="99beceef58d5ff4a6084bb26c63dc1565b14aac3")
wandb.init(project="FGVAE", name="syn-paths-LDM", tags=["ldm", "rescal"])


class RawTripleMLP(nn.Module):
    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, out_dim)
        )

    def forward(self, x):
        return self.net(x.float())


class StructuredPositionalEncoding(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.ent_pos = nn.Embedding(encoder_entity_token_count, emb_dim)
        self.rel_pos = nn.Embedding(encoder_relation_token_count, emb_dim)
        self.trip_tag = nn.Embedding(3, emb_dim)

    def forward(self, B):
        ent_idx = torch.arange(encoder_entity_token_count, device=device).repeat(B, 1)
        rel_idx = torch.arange(encoder_relation_token_count, device=device).repeat(B, 1)
        pos = torch.cat([self.ent_pos(ent_idx), self.rel_pos(rel_idx)], 1)
        pattern = [0, 2] * (encoder_entity_token_count // 2) + [1] * encoder_relation_token_count
        tag_idx = torch.tensor(pattern, device=device).unsqueeze(0).repeat(B, 1)
        return pos + self.trip_tag(tag_idx)



class GraphEncoder(nn.Module):
    """
    Encoder that returns z, the list of entity ids per graph (`full`),
    and latent statistics (mu, logv) so we can compute a proper KL term.
    """
    def __init__(self, ent_emb):
        super().__init__()
        self.ent_emb = ent_emb

        # === same as before ===
        self.mlp = RawTripleMLP(num_relations, 32, rel_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.tr  = nn.TransformerEncoder(enc_layer, num_layers)
        self.pos = StructuredPositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)

        self.to_mu   = nn.Linear(d_model, latent_dim)
        self.to_logv = nn.Linear(d_model, latent_dim)
        nn.init.constant_(self.to_logv.bias, -5.0)

    def forward(self, batch):
        ent_ids, full = [], []
        for triples in batch:
            ids = sum(triples[:, [0, 2]].tolist(), [])  
            ent_ids.append(ids)
            full.append(ids)

        ent = self.ent_emb(torch.tensor(ent_ids, device=device))
        rel = self.mlp(batch.to(device))
        x   = self.norm(torch.cat([ent, rel], dim=1)) \
              + self.pos(batch.size(0))

        h   = self.tr(x).mean(1)                       

        mu   = self.to_mu(h)                           
        logv = self.to_logv(h)                         
        eps  = torch.randn_like(mu)
        z    = mu + eps * torch.exp(0.5 * logv)

        return z, full, mu, logv



class GraphDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(latent_dim, decoder_embedding_dim)
        self.pos = nn.Embedding(decoder_token_count, decoder_embedding_dim)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embedding_dim, nhead=nhead, batch_first=True
        )
        self.tr = nn.TransformerEncoder(dec_layer, num_layers)
        self.id_proj = nn.Linear(decoder_embedding_dim, num_entities)
        self.norm = nn.LayerNorm(decoder_embedding_dim)

    def forward(self, z):
        B = z.size(0)
        seq = self.proj(z.unsqueeze(1).repeat(1, decoder_token_count, 1))
        seq = self.norm(
            seq + self.pos(torch.arange(decoder_token_count, device=z.device).unsqueeze(0).repeat(B, 1))
        )
        seq = self.tr(seq)
        logits = self.id_proj(seq)
        return logits, torch.softmax(logits, -1), seq


class RescalDecoder(nn.Module):
    def __init__(self, temp=1.0):
        super().__init__()
        self.R = nn.Parameter(torch.randn(num_relations, emb_dim, emb_dim) * 0.5)
        self.temp = temp

    def forward(self, emb):
        B, T, d = emb.shape
        p1, p2 = emb.view(B, T // 2, 2, d)[:, :, 0, :], emb.view(B, T // 2, 2, d)[:, :, 1, :]
        out = [((p1 @ r) * p2).sum(-1).unsqueeze(1) / self.temp for r in self.R]
        return torch.stack(out, 1)

class LatentDiffusion(nn.Module):
    def __init__(self, L: int, C: int = 128):
        super().__init__()
        self.L, self.C = L, C
        self.unet = UNet1DModel(
            sample_size=L,
            in_channels=C,
            out_channels=C,
            layers_per_block=2,
            block_out_channels=(C, C * 2, C * 2),
            down_block_types=("DownBlock1D",) * 3,
            up_block_types=("UpBlock1D",) * 3,
        )
        self.scheduler = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")

    def forward(self, z0):
        B = z0.size(0)
        z0 = z0.unsqueeze(1).repeat(1, self.C, 1)
        t = torch.randint(0, self.scheduler.config.num_train_timesteps, (B,), device=z0.device).long()
        noise = torch.randn_like(z0)
        noisy = self.scheduler.add_noise(z0, noise, t)
        return F.mse_loss(self.unet(noisy, t).sample, noise)

    @torch.no_grad()
    def sample(self, n: int, device):
        num_steps = 50
        self.scheduler.set_timesteps(num_steps, device=device)

        z = torch.randn(n, self.C, self.L, device=device)
        for t in self.scheduler.timesteps:
            ts = torch.full((n,), t, device=device, dtype=torch.long)  
            z = self.scheduler.step(self.unet(z, ts).sample, t, z).prev_sample  
        return z.mean(1)


class Pipeline(nn.Module):
    """
    Full model:
      encoder ➜ latent-diffusion ➜ decoder ➜ Rescal
    Now returns (mu, logv) so compression_bits_vae works unchanged.
    """
    def __init__(self):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, emb_dim)
        self.encoder = GraphEncoder(self.ent_emb)
        self.ldm     = LatentDiffusion(latent_dim)
        self.decoder = GraphDecoder()
        self.rescal  = RescalDecoder()

    def forward(self, batch):
        z, full, mu, logv = self.encoder(batch)

        diff_loss = self.ldm(z)
        ent_logits, ent_probs, ent_emb = self.decoder(z)
        struct_logits = self.rescal(ent_emb)

        return (
            ent_logits,      
            ent_probs,       
            struct_logits,   
            full,            
            mu,              
            logv,            
            diff_loss,       
        )


model = Pipeline().to(device)

optim = torch.optim.Adam(
    [
        {"params": model.encoder.parameters(), "lr": 1e-4},
        {"params": model.decoder.parameters(), "lr": 1e-4},
        {"params": model.rescal.parameters(), "lr": 1e-2},
        {"params": model.ldm.parameters(), "lr": 5e-4},
    ],
    weight_decay=1e-5,
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_epochs, eta_min=1e-6)

def build_local_adjacency(batch, full):
    B = len(batch)
    adj = torch.zeros((B, num_relations, 1, decoder_token_count // 2), device=batch.device)
    for i, triples in enumerate(batch):
        local = {e: idx for idx, e in enumerate(full[i])}
        for h, r, t in triples:
            if h.item() in local and t.item() in local:
                hi = local[h.item()]
                if hi % 2 == 0 and hi + 1 < decoder_token_count:
                    adj[i, r, 0, hi // 2] = 1.0
    return adj

def kl_beta_linear(epoch: int,
                   beta_max: float = 1.0,
                   warmup_epochs: int = 100) -> float:
    """
    Linearly increases β from 0 → beta_max over `warmup_epochs`.
    Stays at beta_max afterwards.
    """
    if warmup_epochs <= 0:
        return beta_max
    return beta_max * min(1.0, epoch / warmup_epochs)


for epoch in range(total_epochs):
    model.train()
    kl_beta = kl_beta_linear(epoch, beta_max=1.0, warmup_epochs=100)

    for batch in train_loader:
        optim.zero_grad()

        ent_logits, ent_probs, struct_logits, \
        full, mu, logv, diff_loss = model(batch)
        tgt = torch.tensor(full, device=device)
        loss_ent = F.cross_entropy(ent_logits.view(-1, num_entities), tgt.view(-1))

        target_adj   = build_local_adjacency(batch, full).to(struct_logits.device)
        loss_struct  = F.binary_cross_entropy_with_logits(struct_logits, target_adj)
        p            = torch.sigmoid(struct_logits)
        loss_struct += 0.9 * (-(p * torch.log(p + 1e-9) +
                                (1 - p) * torch.log(1 - p + 1e-9))).mean()

        kl_loss = (-0.5 * (1 + logv - mu**2 - logv.exp()).sum(1)).mean()
        loss = loss_ent + loss_struct + diff_loss + kl_beta * kl_loss


        loss.backward()
        optim.step()


    scheduler.step()
    print(
        f"Epoch {epoch+1}/{total_epochs} | ent {loss_ent:.4f} | struct {loss_struct:.4f} | diff {diff_loss:.4f} | total {loss:.4f}"
    )

    if (epoch + 1) % 20 == 0 or epoch >= total_epochs - 2:
        model.eval()
        with torch.no_grad():
            z = model.ldm.sample(4, device)
            logits, probs, emb = model.decoder(z)
            struct_pred = model.rescal(emb)
            ids = torch.argmax(probs, -1)

            _, _, _, (_, idx2ent), (_, idx2rel), _, _ = load_data_as_list("syn-paths")
            pairs = [(i, i + 1) for i in range(0, decoder_token_count, 2)]

            sample = []
            for j, (a, b) in enumerate(pairs):
                rel = torch.argmax(struct_pred[0, :, 0, j]).item()
                sample.append(
                    (
                        idx2ent[ids[0, a].item()],
                        idx2rel[rel],
                        idx2ent[ids[0, b].item()],
                    )
                )
            print("Example:", sample)
        model.train()

    torch.save(model.state_dict(), "model_syn_paths_ldm.pth")



model.eval()
(train_list, val_list, test_list,
 (entity_to_index, index_to_entity),
 (relation_to_index, index_to_relation),
 (min_edges, max_edges), (min_nodes, max_nodes)) = load_data_as_list('syn-paths')
num_graphs_to_generate = 1000
generated_graphs: list[list[tuple[str, str, str]]] = []
all_generated_triples = []

relation_pairs = [(i, i + 1) for i in range(0, decoder_token_count, 2)]
print("Using relation pairs:", relation_pairs)

with torch.no_grad():
    for batch in test_loader:
        (
            entity_logits,
            entity_probs,
            predicted_adj,
            full_entities,
            mu,
            logv,
            _diff_loss,
        ) = model(batch)

        predicted_entity_ids = torch.argmax(entity_probs, dim=-1)           
        predicted_adj_squeezed = predicted_adj.squeeze(2)                   

        for i in range(predicted_entity_ids.size(0)):
            if len(generated_graphs) >= num_graphs_to_generate:
                break

            sample_entities = predicted_entity_ids[i].tolist()
            sample_triples = []

            for j, (src, tgt) in enumerate(relation_pairs):
                scores = predicted_adj_squeezed[i, :, j]                   
                pred_rel = torch.argmax(scores).item()

                triple = (
                    index_to_entity[sample_entities[src]],
                    index_to_relation[pred_rel],
                    index_to_entity[sample_entities[tgt]],
                )
                sample_triples.append(triple)
                all_generated_triples.append(triple)

            generated_graphs.append(sample_triples)

        if len(generated_graphs) >= num_graphs_to_generate:
            break

print("\nExample Generated Graph from Test Set:")
print(generated_graphs[0])

from intelligraphs.data_loaders import load_data_as_list
from intelligraphs.evaluators import post_process_data, SemanticEvaluator
from intelligraphs.verifier.synthetic import SynPathsVerifier

(
    train_list,
    val_list,
    test_list,
    (entity_to_index, index_to_entity),
    (relation_to_index, index_to_relation),
    (min_edges, max_edges),
    (min_nodes, max_nodes),
) = load_data_as_list("syn-paths")

training_data_processed = post_process_data(
    train_list,
    entity_id_to_label=index_to_entity,
    relation_id_to_label=index_to_relation,
)

verifier_instance = SynPathsVerifier()

evaluator = SemanticEvaluator(
    predicted_graphs=generated_graphs,
    ground_truth_graphs=training_data_processed,
    rule_checker=verifier_instance.check_rules_for_graph,
    entity_labels=index_to_entity,
    relation_labels=index_to_relation,
)

results = evaluator.evaluate_graphs()

print("\nSemantic Evaluation Results on Test Set:")
evaluator.print_results()





model.eval()

num_samples = 1024
relation_pairs = [(i, i + 1) for i in range(0, decoder_token_count, 2)]
print("Using relation pairs:", relation_pairs)

with torch.no_grad():
    z_sample = torch.randn(num_samples, latent_dim, device=device)
    ent_logits, ent_probs, ent_emb = model.decoder(z_sample)
    struct_logits = model.rescal(ent_emb)              
    struct_logits = struct_logits.squeeze(2)           
    ent_ids = torch.argmax(ent_probs, dim=-1)

    latent_graphs, all_generated_triples = [], []
    for i in range(num_samples):
        triples = []
        for j, (src, tgt) in enumerate(relation_pairs):
            rel = torch.argmax(struct_logits[i, :, j]).item()
            triples.append(
                (
                    index_to_entity[ent_ids[i, src].item()],
                    index_to_relation[rel],
                    index_to_entity[ent_ids[i, tgt].item()],
                )
            )
            all_generated_triples.append(triples[-1])
        latent_graphs.append(triples)

print("Example Generated Graph:")
print(latent_graphs[0])


(
    train_list,
    _,
    _,
    (entity_to_index, index_to_entity),
    (relation_to_index, index_to_relation),
    _,
    _,
) = load_data_as_list("syn-paths")

training_data_processed = post_process_data(
    train_list,
    entity_id_to_label=index_to_entity,
    relation_id_to_label=index_to_relation,
)

verifier_instance = SynPathsVerifier()

evaluator = SemanticEvaluator(
    predicted_graphs=latent_graphs,
    ground_truth_graphs=training_data_processed,
    rule_checker=verifier_instance.check_rules_for_graph,
    entity_labels=index_to_entity,
    relation_labels=index_to_relation,
)

results = evaluator.evaluate_graphs()

print("\nSemantic Evaluation Results:")
evaluator.print_results()


from math import log
import torch.nn.functional as F

LN2 = log(2)

@torch.no_grad()
def compression_bits_vae(model, loader, device):
    model.eval()
    tot_kl = tot_e = tot_s = n = 0

    for batch in loader:
        logits_e, _, logits_s, full_e, mu, logv, _ = model(batch)
        kl_bits = (-0.5 * (1 + logv - mu**2 - logv.exp()).sum(dim=1)) / LN2

        tgt   = torch.tensor(full_e, device=device)
        nll_e = (-F.log_softmax(logits_e, -1)
                 .gather(-1, tgt.unsqueeze(-1))
                 .squeeze(-1).sum(1)) / LN2

        gt_adj = build_local_adjacency(batch, full_e).to(device)
        pos, neg = gt_adj.bool(), ~gt_adj.bool()
        log_p_s = F.logsigmoid(logits_s[pos]).sum() + \
                  F.logsigmoid(-logits_s[neg]).sum()
        nll_s   = -log_p_s / LN2 / batch.size(0)

        tot_kl += kl_bits.sum().item()
        tot_e  += nll_e.sum().item()
        tot_s  += nll_s * batch.size(0)
        n      += batch.size(0)

    return {
        "kl_bits_per_graph"       : tot_kl / n,
        "entity_bits_per_graph"   : tot_e  / n,
        "structure_bits_per_graph": tot_s  / n,
        "total_bits_per_graph"    : (tot_kl + tot_e + tot_s) / n,
    }


metrics = compression_bits_vae(model, test_loader, device)
print("\nNon-autoregressive compression:")
for k, v in metrics.items():
    print(f"{k:28s}: {v:8.2f} bits")