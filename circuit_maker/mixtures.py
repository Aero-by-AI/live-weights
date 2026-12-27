"""Circuits that mix feelings for a goal. Same mould as satiety.py: a proof judges each
round and one find is adored. What keeps a circuit alive and lets it die is a pair of
opposites (duality.py): one feeling drives, and pulls up the one that brakes it.
No model here. usage: python mixtures.py   (shows every recipe)

A recipe holds
  pair      (drive, brake)
  feelings  level each one starts with (0 to 1)
  feeds     what each judged event does: fuel to the drive, haste (or delay, below zero)
            to the brake, gain to the others
  adored    the event that ends the feeding; what is left of the drive goes into `rework`
  moves     (feeling, level, what to do): the one furthest past its level leads
"""
from dataclasses import dataclass

import numpy as np

import duality


@dataclass(frozen=True)
class Recipe:
    name: str
    goal: str
    pair: tuple
    feelings: dict
    feeds: dict
    adored: str
    moves: tuple
    otherwise: str
    rework: str
    proof: str
    delivers: str
    gives_up: str


RECIPES = {r.name: r for r in (
    Recipe("Faro", "achar o erro numa resposta pronta", ("suspicion", "calm"),
           {"suspicion": .7, "calm": 0, "confusion": .2},
           {"mismatch": {"suspicion": 1, "confusion": .4, "calm": -.1}, "clean": {"suspicion": .2, "calm": .15, "confusion": -.2}},
           "error", (("suspicion", .8, "refazer essa parte por outro caminho"), ("confusion", .5, "separar a parte em passos menores"),
            ("calm", .4, "passar para a parte que ninguém conferiu")),
           "começar pela parte com mais passos", "refazer a prova do erro do jeito mais curto", "conta refeita por outro caminho (prova dos nove, programa)",
           "o erro e a prova dele", "o que foi conferido e que não achou erro, sem dizer que está certo"),
    Recipe("Garra", "vencer um problema difícil sem repetir nem desistir cedo", ("hope", "frustration"),
           {"hope": .8, "frustration": 0, "confidence": .3},
           {"same_failure": {"frustration": .3}, "new_failure": {"hope": .4, "frustration": .1},
            "progress": {"hope": 1, "confidence": .5, "frustration": -.1}},
           "solved", (("frustration", .35, "largar o método inteiro e escolher outro"), ("confidence", .5, "aprofundar o caminho que avançou")),
           "tentar o próximo caminho", "refazer a solução do jeito mais simples", "programa que confere a solução",
           "a solução conferida", "o melhor avanço e por que cada caminho falhou"),
    Recipe("Fastio", "fugir do clichê e trazer uma ideia original que serve", ("boredom", "surprise"),
           {"boredom": .7, "surprise": 0, "disgust": .2},
           {"cliche": {"boredom": .6, "disgust": .4, "surprise": -.1}, "strange": {"boredom": .6, "surprise": .2, "disgust": -.1}},
           "original", (("disgust", .5, "proibir o que já apareceu e recomeçar"), ("boredom", .75, "trocar a peça central da ideia"),
            ("surprise", .4, "guardar o estranho e puxar de volta para o pedido")),
           "listar o óbvio para fugir dele", "ajustar a ideia nova ao pedido", "distância das respostas comuns do próprio modelo, e lista do que o pedido exige",
           "a ideia nova que atende ao pedido", "a mais original que atende, dizendo em que ainda é comum"),
    Recipe("Espanto", "ligar dois assuntos distantes e descobrir algo", ("confusion", "joy"),
           {"confusion": .7, "joy": 0, "curiosity": .8, "surprise": .2},
           {"far_link": {"confusion": 1, "surprise": .5, "curiosity": .3}, "explained": {"confusion": .3, "joy": .25, "curiosity": .2},
            "broken": {"confusion": .3, "surprise": -.3, "curiosity": .1}},
           "holds", (("confusion", .8, "parar de ligar e explicar o que já tem"), ("surprise", .6, "testar o elo mais fraco"),
            ("joy", .4, "levar a ligação a um terceiro caso")),
           "abrir um galho novo em cada assunto", "tentar derrubar a ligação mais uma vez", "verificação em contexto separado, elo por elo",
           "a ligação que surpreende e se sustenta", "as ligações achadas, com o elo que falta em cada uma"),
    Recipe("Capricho", "lapidar um trabalho até não achar defeito, sem enfeitar", ("disgust", "pride"),
           {"disgust": .7, "pride": 0, "calm": .3},
           {"flaw": {"disgust": .8, "pride": -.05}, "fixed": {"disgust": .4, "pride": .2, "calm": .2},
            "worse": {"disgust": .6, "pride": -.1, "calm": -.3}},
           "spotless", (("disgust", .75, "refazer o trecho em vez de remendar"), ("pride", .4, "parar de mexer e fazer a passada final")),
           "procurar o pior defeito", "reler do começo ao fim sem mexer no que passou", "testes, compilador ou lista de defeitos conferida",
           "o trabalho que passou inteiro sem defeito", "a melhor versão e os defeitos que sobraram"),
    Recipe("Cautela", "decidir uma ação que não tem volta", ("confidence", "fear"),
           {"confidence": .7, "fear": .1, "insecurity": .3, "calm": .2},
           {"danger": {"fear": .3, "calm": -.2}, "shield": {"confidence": 1, "fear": -.1, "calm": .2},
            "unknown": {"confidence": .2, "insecurity": .5, "calm": -.1}},
           "way_back", (("fear", .4, "não agir e procurar proteção"), ("insecurity", .6, "perguntar ao usuário"),
            ("confidence", .75, "ensaiar numa cópia")),
           "listar o que pode dar errado", "repetir a volta na cópia", "ensaio numa cópia: a volta funcionou de verdade",
           "o plano com a volta testada, para o usuário autorizar", "os riscos que ficaram abertos, sem agir"),
    Recipe("Zelo", "entregar o que foi pedido: nada a menos, nada a mais", ("guilt", "calm"),
           {"guilt": .7, "calm": 0, "love": .6},
           {"missing": {"guilt": 1, "love": .2, "calm": -.1}, "stray": {"guilt": .8, "calm": -.1},
            "repaired": {"guilt": .3, "calm": .2, "love": .1}},
           "faithful", (("guilt", .75, "consertar o desvio antes de seguir"), ("calm", .4, "reler o pedido palavra por palavra")),
           "comparar com a próxima parte do pedido", "reler o pedido e a entrega lado a lado", "lista tirada do pedido, item por item",
           "o trabalho com cada item do pedido atendido", "o trabalho e os itens que faltaram"),
)}


class Mixture:
    """One circuit at work. feed() takes what the proof said of a round. Every push has
    the strength of the drive, and the others are fed through it: when it dies, all do."""

    def __init__(self, recipe):
        self.recipe, (d, b) = recipe, recipe.pair
        self.pair = duality.Pair(recipe.feelings[d], recipe.feelings[b])
        self.others = {f: v for f, v in recipe.feelings.items() if f not in recipe.pair}
        self.found = False

    def feed(self, events):
        """events: {event: 0 to 1}. A round that brings nothing is {}."""
        r = self.recipe
        extra = set(events) - set(r.feeds) - {r.adored}
        if extra:
            raise ValueError("%s does not know %s" % (r.name, sorted(extra)))
        gain = {f: sum(v * r.feeds[e].get(f, 0) for e, v in events.items() if e in r.feeds) for f in r.feelings}
        self.found = self.found or events.get(r.adored, 0) >= 1
        for f, level in self.others.items():
            self.others[f] = min(1.0, max(0.0, duality.STAY * level + (0 if self.found else gain[f] * self.pair.drive)))
        self.pair.step(gain[r.pair[0]], gain[r.pair[1]], self.found)

    def alive(self):
        return self.pair.alive()

    def levels(self):
        return {**dict(zip(self.recipe.pair, (self.pair.drive, self.pair.brake))), **self.others}

    def weights(self):
        """How much each feeling pulls now. Of the pair, only what one has over the other."""
        w = self.levels()
        a, b = self.recipe.pair
        low = min(w[a], w[b])
        return {**w, a: w[a] - low, b: w[b] - low}

    def move(self):
        """What the next round does."""
        if self.found:
            return self.recipe.rework
        now, w = self.levels(), self.weights()
        past = [(now[f] - level, what) for f, level, what in self.recipe.moves if now[f] >= level and w[f] > 0]
        return max(past)[1] if past else self.recipe.otherwise

    def answer(self):
        return self.recipe.delivers if self.found else self.recipe.gives_up


def blend(mixture, directions, size):
    """The push of the moment. directions: {feeling: vector of one layer}; every feeling
    comes in with the same length, so the levels decide. Its length is size times the drive."""
    v = sum(w * directions[f] / np.linalg.norm(directions[f]) for f, w in mixture.weights().items())
    n = np.linalg.norm(v)
    return (v / n * size * mixture.pair.drive if n > 1e-9 else 0 * v).astype(np.float32)


if __name__ == "__main__":
    for r in RECIPES.values():
        print("\n%s: %s\n  %s acelera, %s freia\n  mistura  %s\n  prova    %s\n  sacia    %s" % (
            r.name, r.goal, *r.pair, ", ".join(r.feelings), r.proof, r.delivers))
        for f, level, what in r.moves:
            print("  %s ≥ %.2f: %s" % (f, level, what))
        print("  senão: %s\n  depois do achado: %s" % (r.otherwise, r.rework))
