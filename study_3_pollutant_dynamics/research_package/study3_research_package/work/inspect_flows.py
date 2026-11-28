import pandas as pd
for f in ['work/cap_hap.csv','work/tri_dmr_water.csv','work/grdrel.csv']:
    d = pd.read_csv(f, nrows=5)
    print('\n', f, d.columns.tolist())
    print(d.head(2).to_string(index=False))
