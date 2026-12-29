"""Table of the complete enumeration (exp_enum.py) -> tables/enum.tex"""
import collections, glob, json, os; H = os.path.dirname(os.path.abspath(__file__)); T = {}
for c in ('222', '223', '224', '225', '232'):
    for o in ('sum', 'min'):
        T[c + o] = collections.Counter()
        for p in glob.glob(os.path.join(H, '..', 'results', f'enum_{c}_{o}_*.json')): T[c + o].update(json.load(open(p))['tot'])
        assert T[c + o]['games'] == (int(c[2]) + 1) ** (2 * int(c[0]) * int(c[1]))
json.dump(T, open(os.path.join(H, '..', 'results', 'enum_total.json'), 'w')); f = lambda x: f'{x:,}'; R = []
for o, nm in (('min', 'worse-off player'), ('sum', 'total payoff')):
    R.append(r'\multicolumn{7}{@{}l}{\emph{' + nm + r'}}\\')
    for c in ('222', '223', '224', '225', '232'): t = T[c + o]; assert t['open'] == 0; R.append(f"${c[0]}\\times{c[1]}$ & 0--{c[2]} & {f(t['games'])} & {f(t['gain'])} & {f(t['jump'])} & {f(t['noties_gain'])} & {t['noties_jump']}" + r'\\')
open(os.path.join(H, '..', 'tables', 'enum.tex'), 'w').write('\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n& & & & & \\multicolumn{2}{c}{without ties}\\\\\\cmidrule(l){6-7}\nsize & payoffs & games & gain & jump & gain & jump\\\\\\midrule\n' + '\n'.join(R) + '\n\\bottomrule\n\\end{tabular}\n')
