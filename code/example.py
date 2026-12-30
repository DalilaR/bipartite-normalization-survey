"""Rank the rows and columns of a small table with several methods, side by side.

    python example.py                 # the worked example from the paper
    python example.py my_table.csv    # your own table: first column = row names,
                                      # first line = column names, entries >= 0
"""
import sys
import numpy as np, pandas as pd
from bna import degree, hits, birank, eci, fc_reg, support_test, largest_component

if len(sys.argv) > 1:
    T = pd.read_csv(sys.argv[1], index_col=0).fillna(0)
else:
    T = pd.DataFrame([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 0],
                      [1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]],
                     index=[f'row {i}' for i in range(1, 6)], columns=[f'col {j}' for j in range(1, 7)])
if (T.values < 0).any():
    sys.exit('Entries must be zero or positive.')

A, r, c = largest_component(T.values.astype(float))
if A.shape != T.shape:
    print(f'Kept the largest connected part: {A.shape[0]} of {T.shape[0]} rows, {A.shape[1]} of {T.shape[1]} columns.\n')
if min(A.shape) < 3:
    sys.exit('The connected part needs at least 3 rows and 3 columns.')

status, S = support_test(A)
print({'full': 'Fitness-Complexity has a positive solution on this table.',
       'partial': 'Boundary case: some Fitness-Complexity scores shrink slowly to zero. Use FC-reg.',
       'none': 'Fitness-Complexity has no positive solution on this table. Use FC-reg.'}[status])
if len(S):
    print('Rows that cause it:', ', '.join(map(str, T.index[r][S][:10])), '...' if len(S) > 10 else '')

methods = {'Degree': degree, 'HITS': hits, 'BiRank': birank, 'ECI': eci, 'FC-reg': fc_reg}
out = {k: f(A) for k, f in methods.items()}
for side, names, i in (('ROWS', T.index[r], 0), ('COLUMNS', T.columns[c], 1)):
    ranks = pd.DataFrame({k: v[i] for k, v in out.items()}, index=names).round(9).rank(ascending=False, method='min').astype(int)
    print(f'\n{side}: rank under each method (1 = highest)')
    print(ranks.sort_values('Degree').head(25).to_string())
