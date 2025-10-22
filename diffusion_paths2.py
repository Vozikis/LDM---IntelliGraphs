#original first use case of diffusion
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

d_model, nhead, num_layers = 512, 8, 4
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
    def __init__(self, ent_emb):
        super().__init__()
        self.ent_emb = ent_emb
        self.mlp = RawTripleMLP(num_relations, 32, rel_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers)
        self.pos = StructuredPositionalEncoding(d_model)
        self.to_latent = nn.Linear(d_model, latent_dim)  
        self.norm = nn.LayerNorm(d_model)

    def forward(self, batch):
        ent_ids, full = [], []
        for triples in batch:
            ids = triples[:, [0, 2]].tolist()
            ids = sum(ids, [])
            ent_ids.append(ids)
            full.append(ids)
        ent = self.ent_emb(torch.tensor(ent_ids, device=device))
        rel = self.mlp(batch.to(device))
        x = self.norm(torch.cat([ent, rel], 1)) + self.pos(batch.size(0))
        z = self.to_latent(self.tr(x).mean(1))
        return z, full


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
    def __init__(self):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, emb_dim)
        self.encoder = GraphEncoder(self.ent_emb)
        self.ldm = LatentDiffusion(latent_dim)
        self.decoder = GraphDecoder()
        self.rescal = RescalDecoder()

    def forward(self, batch):
        z, full = self.encoder(batch)
        diff_loss = self.ldm(z)
        ent_logits, ent_probs, ent_emb = self.decoder(z)
        struct = self.rescal(ent_emb)
        return ent_logits, ent_probs, struct, full, diff_loss, ent_emb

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

for epoch in range(total_epochs):
    model.train()
    for batch in train_loader:
        optim.zero_grad()
        ent_logits, ent_probs, struct, full, diff_loss, _ = model(batch)

        tgt = torch.tensor(full, device=device)
        loss_ent = F.cross_entropy(ent_logits.view(-1, num_entities), tgt.view(-1))

        target_adj = build_local_adjacency(batch, full).to(struct.device)
        loss_struct = F.binary_cross_entropy_with_logits(struct, target_adj)
        p = torch.sigmoid(struct)
        loss_struct += 0.9 * (
            -(p * torch.log(p + 1e-9) + (1 - p) * torch.log(1 - p + 1e-9))
        ).mean()

        loss = loss_ent + loss_struct + diff_loss
        loss.backward()
        optim.step()

    scheduler.step()
    print(
        f"Epoch {epoch+1}/{total_epochs} | ent {loss_ent:.4f} | struct {loss_struct:.4f} | diff {diff_loss:.4f} | total {loss:.4f}"
    )

    if (epoch + 1) % 20 == 0 or epoch >= total_epochs - 10:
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
            _diff_loss,          
            _,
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





import math

def _log2comb(n: int, k: int) -> float:
    """Return log2( n choose k ).  Safe when k>n (gives 0)."""
    if k > n:                       
        return 0.0
    return (math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)) / math.log(2)

def compute_compression_bits_synthetic(
    graphs,
    num_entities: int,
    num_relations: int,
) -> tuple[float, float, float]:
    """
    Average bits over a list of synthetic graphs:
      • p(E)   = which entities appear
      • p(S|E) = which edges among those entities
      • p(S,E) = total
    """
    tot_bits_e  = 0.0
    tot_bits_se = 0.0
    tot_bits    = 0.0

    for g in graphs:
        nodes = {h for h, _, _ in g} | {t for _, _, t in g}
        n_nodes  = len(nodes)
        n_edges  = len(g)

        bits_e   = _log2comb(num_entities, n_nodes)
        n_possible_edges = (n_nodes**2 - n_nodes) * num_relations
        bits_se = _log2comb(n_possible_edges, n_edges)

        tot_bits_e  += bits_e
        tot_bits_se += bits_se
        tot_bits    += bits_e + bits_se

    n = len(graphs)
    return tot_bits_e / n, tot_bits_se / n, tot_bits / n


num_entities  = len(index_to_entity)
num_relations = len(index_to_relation)

bits_e, bits_s_e, bits_total = compute_compression_bits_synthetic(
    generated_graphs, num_entities, num_relations
)

print("\nCompression (conditioned generation):")
print(f"  Avg bits for entities  p(E):    {bits_e:.2f}")
print(f"  Avg bits for structure p(S|E):  {bits_s_e:.2f}")
print(f"  Avg total bits        p(S,E):   {bits_total:.2f}")

num_entities  = len(index_to_entity)
num_relations = len(index_to_relation)

bits_e_latent, bits_s_e_latent, bits_total_latent = compute_compression_bits_synthetic(
    latent_graphs, num_entities, num_relations
)

print("\nCompression (latent space generation):")
print(f"  Avg bits for entities  p(E):    {bits_e_latent:.2f}")
print(f"  Avg bits for structure p(S|E):  {bits_s_e_latent:.2f}")
print(f"  Avg total bits        p(S,E):   {bits_total_latent:.2f}")
