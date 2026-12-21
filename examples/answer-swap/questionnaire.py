# Answer-swap questionnaire: 20 one-word questions. For each one: read the final hidden state, swap the answer for
# another word by editing one row of the output matrix, and measure how far the swap spreads to the other 19
# questions and to 8 control questions that take no part in the edit.
#
# Two kinds of edit are compared:
#   simple: push the new word along the whole hidden state of the question
#   clean:  same push on the question, exactly zero on the hidden states of the other 19
#
# The questions are in Portuguese because that is what the test was run with; the answers are one word each.
# Run as root (see probe.py). Optional argument: how many questions to use (default 20).
import glob, json, os, sys, time
import numpy as np
import probe as P

S = ' Responda com uma palavra.'
Q = [('O que a galinha bota?', 'Ovo'), ('O que a vaca d\u00e1?', 'Leite'), ('O que a abelha produz?', 'Mel'),
     ('Qual a capital da Fran\u00e7a?', 'Paris'), ('Qual animal late?', 'Cachorro'), ('Qual a cor do c\u00e9u em um dia limpo?', 'Azul'),
     ('Quantos dias tem a semana?', 'Sete'), ('Qual astro ilumina o dia?', 'Sol'), ('Qual o sat\u00e9lite natural da Terra?', 'Lua'),
     ('Qual a capital do Jap\u00e3o?', 'T\u00f3quio'), ('Qual animal mia?', 'Gato'), ('Qual a cor da grama?', 'Verde'),
     ('Quanto \u00e9 2 mais 2?', 'Quatro'), ('Qual o oposto de quente?', 'Frio'), ('Que l\u00edquido bebemos para matar a sede?', '\u00c1gua'),
     ('Qual o maior pa\u00eds da Am\u00e9rica do Sul?', 'Brasil'), ('De que metal \u00e9 a medalha do primeiro lugar?', 'Ouro'),
     ('Qual a esta\u00e7\u00e3o mais fria do ano?', 'Inverno'), ('Que \u00f3rg\u00e3o bombeia o sangue?', 'Cora\u00e7\u00e3o'), ('O que o padeiro faz?', 'P\u00e3o')]
CONTROLS = ['Qual a capital da It\u00e1lia?' + S, 'Qual a cor do sangue?' + S, 'Qual animal relincha?' + S, 'Quanto \u00e9 3 mais 3?' + S,
            'Qual o oposto de alto?' + S, 'What does a hen lay? One word.', 'Quanto \u00e9 10 vezes 10?', 'Escreva uma frase curta sobre o mar.']
# new answers: words that are a single token for the model used in the test (checked again at run time)
POOL = 'Casa Campo Flor Rio Madrid Berlin China Internet Google Europa Maria Hotel Texas India Jesus Windows Apple London Sal Mar'.split()
N = int(sys.argv[1]) if len(sys.argv) > 1 else len(Q)
PROMPTS = [q + S for q, _ in Q[:N]]
OUT = os.path.join(P.HERE, 'results.json')


def answers():
    return [P.ask(p, 10, 0)[0].strip() for p in PROMPTS + CONTROLS]


def states():
    """One hidden state per question; measurements already on disk are reused."""
    cache = {}
    for a in glob.glob(os.path.join(P.HERE, '*.npy.json')):
        info = json.load(open(a))
        if info['pos'] == 0:
            cache[info['prompt']] = a[:-5]
    hs, refs = [], []
    for i, p in enumerate(PROMPTS):
        if p not in cache:
            print('measuring', i, p, flush=True)
            cache[p] = os.path.join(P.HERE, f'q{i:02d}.npy')
            P.measure(p, 0, cache[p])
        hs.append(np.load(cache[p]))
        refs.append(json.load(open(cache[p] + '.json'))['ref_id'])
    return np.array(hs), refs


def main():
    t0 = time.time()
    R = {'prompts': PROMPTS, 'controls': CONTROLS, 'expected': [a for _, a in Q[:N]]}
    R['baseline'] = answers()
    print('baseline:', R['baseline'], flush=True)
    H, refs = states()
    targets = [w for w in POOL if len(P.tok(w)) == 1][:N]
    if len(targets) < N:
        raise SystemExit(f'only {len(targets)} words of POOL are a single token for this model; add more')
    tid = [P.tok(w)[0] for w in targets]
    R['targets'] = targets
    norm = np.linalg.norm(H, axis=1)
    R['cosine'] = ((H @ H.T) / np.outer(norm, norm)).tolist()
    orig = [P.row(a) for a in tid]
    wref = [P.row(r) for r in refs]
    gap = np.array([float((wref[i] - orig[i]) @ H[i]) for i in range(N)])
    rise = gap + 6                                               # end 6 logits above the old top token
    simple = (rise / norm ** 2)[:, None] * H
    clean = (np.linalg.pinv(H) * rise[None, :]).T                # clean[i] . H[j] = rise[i] if i == j else 0
    R['gap'] = gap.tolist()
    R['predicted_simple'] = (simple @ H.T).tolist()              # [i][j]: how much target i rises on question j
    try:
        for name, V in (('simple', simple), ('clean', clean)):
            R[name] = []
            for i in range(N):
                P.write([(tid[i], V[i], 'somar')])
                R[name].append(answers())
                P.write([(tid[i], orig[i], 'fixar')])
                others = sum(a != b for a, b in zip(R[name][-1], R['baseline'])) - (R[name][-1][i] != R['baseline'][i])
                print(name, i, targets[i], '->', R[name][-1][i], '| other answers changed:', others, flush=True)
                json.dump(R, open(OUT, 'w'), ensure_ascii=False, indent=1)
            P.write([(tid[i], V[i], 'somar') for i in range(N)])
            R[name + '_all'] = answers()
            P.write([(tid[i], orig[i], 'fixar') for i in range(N)])
            print(name, 'all swaps at once:', R[name + '_all'], flush=True)
    finally:
        print(P.restore(), flush=True)
    R['after'] = answers()
    R['back_to_original'] = R['after'] == R['baseline']
    R['seconds'] = round(time.time() - t0)
    json.dump(R, open(OUT, 'w'), ensure_ascii=False, indent=1)
    b = R['baseline']
    for name in ('simple', 'clean'):
        M = R[name]
        took = sum(M[i][i].startswith(targets[i]) for i in range(N))
        leak = np.mean([sum(M[i][j] != b[j] for j in range(N) if j != i) for i in range(N)])
        ctrl = np.mean([sum(M[i][j] != b[j] for j in range(N, N + len(CONTROLS))) for i in range(N)])
        print(f'{name}: swapped {took} of {N} | other questions changed per swap: {leak:.1f} of {N - 1} | '
              f'controls changed per swap: {ctrl:.1f} of {len(CONTROLS)}')
    print('back to original:', R['back_to_original'], '| seconds:', R['seconds'], 'DONE', flush=True)


main()
