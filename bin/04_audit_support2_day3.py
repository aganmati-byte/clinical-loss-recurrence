# ===== AUDIT SUPPORT2: in-hospital deaths before day 3 (read-only, writes nothing) =====
import subprocess, sys
try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'ucimlrepo']); from ucimlrepo import fetch_ucirepo
d = fetch_ucirepo(id=880)
df = getattr(d.data, 'original', None)
if df is None:
    import pandas as pd; df = pd.concat([d.data.features, d.data.targets], axis=1)
df = df.loc[:, ~df.columns.duplicated()]
col = {c.lower().replace('.', '').replace('_', ''): c for c in df.columns}
hosp, dtime, slos = df[col['hospdead']], df[col['dtime']], df[col['slos']]
n, deaths = len(df), int(hosp.sum())
print(f'patients: {n} | in-hospital deaths: {deaths}')
for k in [0, 1, 2, 3]:
    early = int(((hosp == 1) & (dtime <= k)).sum())
    print(f'in-hospital deaths with follow-up <= {k} day(s) after study entry: {early} ({early / deaths:.3f} of deaths)')
print('patients discharged or dead within 2 days of entry (slos <= 2):', int((slos <= 2).sum()))
