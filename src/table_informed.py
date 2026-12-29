"""Table of the mediator who knows which messages will be lost, from results/numbers_informed.json (informed.py sum) and the table methods. Writes tables_color/known.tex"""
import os, re, glob, json, pandas as pd
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(H, 'results'); OUT = os.path.join(H, 'tables_color')
def zebra(rows, color=lambda r: None):
    """grey and white rows in turn, one colour for the main result"""
    out = []
    for z, r in enumerate(rows): c = color(r) or ('tabzebra' if z % 2 else None); out.append((r'\rowcolor{%s}' % c if c else '') + r + r'\\')
    return '\n'.join(out)
def put(name, tex): open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf8', newline='\n').write(tex); print(name)
I = json.load(open(os.path.join(R, 'numbers_informed.json'))); M = open(os.path.join(OUT, 'methods.tex'), encoding='utf8').read().split('\n'); opt = [l for l in M if 'Alg.~1' in l]; Q = ['0.01', '0.05', '0.1', '0.2', '0.3', '0.5']; L = []; f = lambda o, k: ' & '.join(f"{I[f'{o}|{q}'][k] + 1e-9:.0f}" for q in Q)
for o, nm, l in (('min', 'worse-off player (401 games)', opt[0]), ('sum', 'total payoff (174 games)', opt[1])):
    v = [re.sub(r'\\best\{(\d+)\}', r'\1', c).strip() for c in l.replace(r'\\', '').split('&')[1:7]]; best = ' & '.join(r'\best{%s}' % x.strip() for x in f(o, 'informed').split('&'))
    L += [r'\rowcolor{tabref}\multicolumn{7}{@{}l@{}}{\emph{Objective: ' + nm + r'}}\\', zebra([r'not known, optimal $q$-LCE & ' + ' & '.join(v), 'known, value found & ' + best, r'{}\quad games that keep all of it & ' + f(o, 'full'), r'{}\quad promised by Theorem~\ref{thm:known}(a) & ' + f(o, 'covered'), r'known, bound of Theorem~\ref{thm:known}(b) & ' + f(o, 'floor')], lambda r: 'tabours' if r.startswith('known, value') else None)] + ([r'\midrule'] if o == 'min' else [])
put('known', '{\\tabstyle\n\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n\\rowcolor{tabhead}& \\multicolumn{6}{c@{}}{loss probability $q_1=q_2$}\\\\\n\\cmidrule(l){2-7}\n\\rowcolor{tabhead}lost messages are & ' + ' & '.join(Q) + '\\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}}%\n')
