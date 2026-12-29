"""results/three_exact.json -> tables/three_exact.tex"""
import json, os; H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); N = json.load(open(f'{H}/results/three_exact.json')); L = []
for o, n in (('min', 'worst-off player'), ('sum', 'total payoff')):
    L.append(f'\\multicolumn{{9}}{{l}}{{\\emph{{{n}}}}}\\\\')
    for q in (.1, .3): b = N[f'{o} {q}']; L.append(f"{q} & {b['n']} & {b['certified']} & {100 * b['pure_opt'] / b['n']:.0f} & {100 * b['pure_kept']:.0f} & {100 * b['best_kept']:.0f} & {100 * b['upper_kept']:.0f} & {100 * b['largest_loss']:.0f} & {b['time_median']:.1f}" + r'\\')
open(f'{H}/tables/three_exact.tex', 'w', encoding='utf8', newline='\n').write('\\begin{tabular}{lrrrrrrrr}\n\\toprule\n& & gap & pure & \\multicolumn{3}{c}{gain kept (\\%)} & largest & \\\\\\cmidrule(lr){5-7}\n$q$ & games & closed & opt.\\ (\\%) & pure & opt. & bound & loss & sec.\\\\\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n'); print(open(f'{H}/tables/three_exact.tex').read())
