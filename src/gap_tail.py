"""Second worker for 'exp_round2.py gap': takes the jobs of one part from the end and stops at the first job that the main worker has finished. usage: gap_tail.py PART PARTS"""
import sys, json, os, numpy as np
from exp_round2 import gap, gap_jobs, R
p, P = map(int, sys.argv[1:]); J = gap_jobs(); J = [J[i] for i in np.random.default_rng(0).permutation(len(J))][p::P]; f0 = f'{R}/results/round2_gap_{p}.jsonl'
done = lambda: {json.dumps(json.loads(l)['game']) for l in open(f0) if l.endswith('\n')}
with open(f'{R}/results/round2_gaptail_{p}.jsonl', 'w') as f:
    for j in J[::-1]:
        if json.dumps(list(j)) in done(): break
        for r in gap(j): f.write(json.dumps(dict(game=list(j), **r)) + '\n')
        f.flush()
print('tail', p, 'finished')
