import random
from typing import Any
import torch
import torch.nn as nn
from torch.distributions import Categorical
from pathlib import Path

Path("models").mkdir(exist_ok=True)

communication = True
nb_parties = 500
# nb_episodes = 1000
nb_episodes = 200000
N = 500
m = 5
nb_leviers = 5
leviers = [i for i in range(1, nb_leviers+1)]
nb_batch = 50000
taille_batch = 64
tot_episodes = nb_batch * taille_batch
random.seed(42)
torch.manual_seed(42)
nb_rep = 3


def get_liste_agents():
    return random.sample([i for i in range(N)], m)

def choose_actions(liste_agents):
    actions = {}
    for i in liste_agents:
        actions[i] = random.choice(leviers)
    return actions

def calculate_score(actions) :
    nb_leviers_diff = torch.unique(actions).numel()
    return nb_leviers_diff/nb_leviers

# def run_experiments(nb_parties) :
#     scores = []
#     for i in range(nb_parties):
#         liste_agents = get_liste_agents()
#         actions = choose_actions(liste_agents)
#         score = calculate_score(actions)
#         scores.append(score)
#     return sum(scores)/len(scores)

def prepare_observations(liste_agents) :
    return torch.tensor(liste_agents, dtype=torch.long)

class AgentEncoder(nn.Module) :
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(N, 128)

    def forward(self, x) :
        return self.embed(x)

class AgentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.couche = nn.Linear(128, nb_leviers)

    def forward(self, x):
        return torch.softmax(self.couche(x), dim=-1) 
    # dim=1 quand on aura (5, 5) on veut que les lignes qui sont les agents représentent des proba donc il faut sommer chaque ligne pour retrouver 1 donc il faut varier les colonnes donc il faut mettre dim=1

def select_actions(proba):
    distributions = Categorical(probs=proba)
    actions = distributions.sample()
    log_prob = distributions.log_prob(actions)
    return actions, log_prob

class IndependentController(nn.Module) :
    def __init__(self):
        super().__init__()

        self.Agentenc = AgentEncoder()
        self.Agentdec = AgentDecoder()

    def forward(self, x) :
        x = self.Agentenc(x)
        x = self.Agentdec(x)
        return x

def run_episode(model):
    liste_agents = get_liste_agents()
    liste_agents = prepare_observations(liste_agents)   
    proba_actions = model(liste_agents)
    actions, log_proba = select_actions(proba_actions)
    indices_leviers = actions + 1
    dict_actions = dict(zip(liste_agents.tolist(), indices_leviers.tolist()))
    score = calculate_score(actions)
    loss = - score * log_proba.sum()
    return score, loss


def train(model, opt, nb_episodes): 
    recomp = []
    for i in range(1, nb_episodes+1) :
        score, loss = run_episode(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
        recomp.append(score)

        if i % 100 == 0 :
            moyenne = sum(recomp[-100:])/100
            print(f"Episode {i} | Récompense moyenne : {moyenne}")

    return recomp

# def compute_message(h):
#     x = h.clone()
#     somme = h.sum(dim=0)
#     for i in range(h.size(0)):
#         x[i] = somme - h[i]
#     return x / (h.size(0)-1)
def compute_message(h):
    somme = h.sum(dim=-2, keepdim=True)
    return (somme - h) / (h.size(-2) - 1)

# class CommunicationLayer(nn.Module) :
#     def __init__(self) :
#         super().__init__()
#         self.H = nn.Linear(128, 128, bias=False) # H transforme l'état caché personnel h_j^i de chaque agent.
#         self.C = nn.Linear(128, 128, bias=False) # C transforme le message c_j^i reçu des autres agents.

#     def forward(self, h, c) :
#         h = self.H(h)
#         c = self.C(c)
#         return torch.tanh(h + c)
class CommunicationLayer(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(128 * 3, 128)
        self.fc2 = nn.Linear(128, 128)

    def forward(self, h, c, h0):
        x = torch.cat([h, c, h0], dim=-1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))

        return x


class CommNet(nn.Module):
    def __init__(self, communication):
        super().__init__()
        self.communication = communication
        self.Agentenc = AgentEncoder()
        self.f0 = CommunicationLayer() # prépare les représentations qui vont être communiquées.
        self.f1 = CommunicationLayer() # intègre les informations reçues pour améliorer les décisions.
        self.f2 = CommunicationLayer()
        self.Agentdec = AgentDecoder()

    def forward(self, x):
        h0 = self.Agentenc(x)
        c0 = torch.zeros_like(h0)
        # h1 = self.f0(h0, c0)
        h1 = self.f0(h0, c0, h0) 
        if self.communication :
            c1 = compute_message(h1)
        else :
            c1 = torch.zeros_like(h1)
        # h2 = self.f1(h1, c1)
        h2 = self.f1(h1, c1, h0)

        if self.communication:
            c2 = compute_message(h2)
        else:
            c2 = torch.zeros_like(h2)

        h3 = self.f2(h2, c2, h0)

        return self.Agentdec(h3)

# def run_batch(model, taille_batch) :
#     moyenne_loss = []
#     moyenne_score = []
#     for i in range(taille_batch):
#         score, loss = run_episode(model)
#         moyenne_loss.append(loss)
#         moyenne_score.append(score)
#     return sum(moyenne_score)/taille_batch, torch.stack(moyenne_loss).mean()
def run_batch(model, taille_batch):
    liste_agents = torch.tensor([get_liste_agents() for _ in range(taille_batch)], dtype=torch.long)
    proba_actions = model(liste_agents)
    actions, log_proba = select_actions(proba_actions)
    one_hot = torch.nn.functional.one_hot(actions, num_classes=nb_leviers)
    scores = (one_hot.sum(dim=1) > 0).float().mean(dim=1)
    # loss = -(scores * log_proba.sum(dim=1)).mean()
    baseline = (scores.sum() - scores) / (taille_batch - 1)
    advantages = scores - baseline
    loss = -(advantages.detach() * log_proba.sum(dim=1)).mean()
    return scores.mean().item(), loss

def train_batch(model, opt, nb_batch, taille_batch) :
    model.train()
    moyenne_batch = []
    for i in range(1, nb_batch+1) :
        moyenne_score, moyenne_loss = run_batch(model, taille_batch)
        opt.zero_grad()
        moyenne_loss.backward()
        opt.step()
        moyenne_batch.append(moyenne_score)
        if i % 100 == 0 :
            moyenne = sum(moyenne_batch[-100:])/100.0
            print(f"Batch {i} | Score moyenne : {moyenne}")
    return moyenne_batch

def eval(model, nb_episodes):
    model.eval()
    moyenne_score = []
    with torch.no_grad() :
        for i in range(nb_episodes) :
            score, _ = run_episode(model)
            moyenne_score.append(score)
    return sum(moyenne_score)/nb_episodes

def compare_models(nb_rep):
    for rep in range(nb_rep):
        commnet_f = CommNet(communication=False)
        opt_f = torch.optim.Adam(commnet_f.parameters(), lr=0.001)
        train_batch(commnet_f, opt_f, nb_batch, taille_batch)
        torch.save(
            commnet_f.state_dict(),
            f"models/commnet_f_{rep}.pth"
        )
        recom_commnet_f = eval(commnet_f, nb_episodes)


        commnet_v = CommNet(communication=True)
        opt_v = torch.optim.Adam(commnet_v.parameters(), lr=0.001)
        train_batch(commnet_v, opt_v, nb_batch, taille_batch)
        torch.save(
            commnet_v.state_dict(),
            f"models/commnet_v_{rep}.pth"
        )
        recom_commnet_v = eval(commnet_v, nb_episodes)
        
        
        ind = IndependentController()
        opt_IndC = torch.optim.Adam(ind.parameters(), lr= 0.001)
        train_batch(ind, opt_IndC, nb_batch, taille_batch)
        torch.save(
            ind.state_dict(),
            f"models/independent_{rep}.pth"
        )
        recom_indc = eval(ind, nb_episodes)

        print(f"Pour la répétition {rep}, après {nb_batch} batchs de {tot_episodes} episodes")
        print(f"IndependedController fait un score de {recom_indc}, et CommNet avec communication{recom_commnet_v} sans communication{recom_commnet_f}")

def compare_saved_models(nb_rep):
    scores_f = []
    scores_v = []
    scores_ind = []

    for rep in range(nb_rep):

        commnet_f = CommNet(communication=False)
        commnet_f.load_state_dict(
            torch.load(f"models/commnet_f_{rep}.pth",
                       weights_only=True)
        )

        commnet_v = CommNet(communication=True)
        commnet_v.load_state_dict(
            torch.load(f"models/commnet_v_{rep}.pth",
                       weights_only=True)
        )

        ind = IndependentController()
        ind.load_state_dict(
            torch.load(f"models/independent_{rep}.pth",
                       weights_only=True)
        )

        score_f = eval(commnet_f, nb_episodes)
        score_v = eval(commnet_v, nb_episodes)
        score_ind = eval(ind, nb_episodes)

        scores_f.append(score_f)
        scores_v.append(score_v)
        scores_ind.append(score_ind)

        print(f"\nRépétition {rep}")
        print(f"Sans communication : {score_f:.4f}")
        print(f"Avec communication : {score_v:.4f}")
        print(f"Independent        : {score_ind:.4f}")

    print("\n--- Moyennes globales ---")
    print(f"Sans communication : {sum(scores_f)/nb_rep:.4f}")
    print(f"Avec communication : {sum(scores_v)/nb_rep:.4f}")
    print(f"Independent        : {sum(scores_ind)/nb_rep:.4f}")

    return scores_f, scores_v, scores_ind

compare_models(nb_rep)
# scores_f, scores_v, scores_ind = compare_saved_models(nb_rep)