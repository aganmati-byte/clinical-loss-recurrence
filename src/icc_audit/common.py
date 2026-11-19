import numpy as np, pandas as pd, glob
from sklearn.preprocessing import SplineTransformer
FULL=__import__('os').environ.get('FULL_SPLITS','results/L3_ROUTES_20261118_V3_FULL/splits')
DATASETS=['diabetes_130','support2','physionet_2012','gusto']
ROUTES={'thin16':'T|thin16|A','retrain':'T|re1','shallower':'T|shallower|A','feat4':'T|feat|A','logistic':'T|logistic|A'}
ADJ='U|margin'
def load(ds):
    L=[]
    for f in sorted(glob.glob(f'{FULL}/{ds}_split*_rows.csv.gz')):
        d=pd.read_csv(f,usecols=['split','row','y','T|ref',ADJ]+list(ROUTES.values()))
        L.append(d[(d.y==1)&(d['T|ref']==1)])
    D=pd.concat(L,ignore_index=True); return D
def design(D):
    mg=D[ADJ].to_numpy(float); z=(mg-mg.mean())/(mg.std()+1e-12)
    return np.column_stack([SplineTransformer(n_knots=6,degree=3).fit_transform(z.reshape(-1,1)),
                            pd.get_dummies(D.split.astype(str),drop_first=True).to_numpy(float)])
def irls(S,y,C=100.,it=50):
    X=np.column_stack([np.ones(len(S)),S]); b=np.zeros(X.shape[1]); P=np.eye(X.shape[1])/C; P[0,0]=0
    for _ in range(it):
        eta=X@b; p=1/(1+np.exp(-eta)); W=p*(1-p)
        g=X.T@(y-p)-P@b; H=(X*W[:,None]).T@X+P
        step=np.linalg.solve(H,g); b+=step
        if np.abs(step).max()<1e-8: break
    return 1/(1+np.exp(-X@b))
def diabetes_groups():
    df=pd.read_csv(__import__('os').environ.get('DIABETES_CSV','data/diabetic_data.csv'),na_values=['?','Unknown/Invalid'],low_memory=False,dtype={'patient_nbr':'string'})
    disp=pd.to_numeric(df['discharge_disposition_id'],errors='coerce')
    df=df.loc[(~disp.isin([11,13,14,19,20,21]))&df.patient_nbr.notna()&df.readmitted.isin(['<30','>30','NO'])].reset_index(drop=True)
    return df.patient_nbr.astype(str).to_numpy(), (df.readmitted=='<30').astype(int).to_numpy()
