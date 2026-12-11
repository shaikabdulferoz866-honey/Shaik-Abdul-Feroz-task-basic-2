"""Reproducible exploratory analysis of the corrected scikit-learn Iris dataset."""
from pathlib import Path
import base64
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parent
FEATURES = ['sepal_length','sepal_width','petal_length','petal_width']
SPECIES = ['setosa','versicolor','virginica']

def make_dataset():
    iris = load_iris(as_frame=True)
    df = iris.data.copy()
    df.columns = FEATURES
    df['species'] = iris.target.map(dict(enumerate(iris.target_names)))
    return df

def clean_data(raw):
    """Reject invalid measurements; flag identical records, not proven duplicate specimens."""
    if not set(FEATURES+['species']).issubset(raw.columns):
        raise ValueError('Required Iris columns are missing.')
    df = raw[FEATURES+['species']].copy()
    missing_before = int(df.isna().sum().sum())
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['species'] = df['species'].astype('string').str.strip().str.lower()
    valid = np.isfinite(df[FEATURES]).all(axis=1) & (df[FEATURES]>0).all(axis=1) & df['species'].isin(SPECIES)
    df = df.loc[valid].copy()
    duplicates = int(df.duplicated().sum())
    # Distinct flowers can have identical rounded measurements. Preserve the observations.
    df = df.reset_index(drop=True)
    log = {'raw_rows':len(raw),'valid_rows':len(df),'invalid_rows_removed':int((~valid).sum()),'missing_cells_raw':missing_before,'identical_rows_after_first':duplicates,'deduplicated_sensitivity_rows':len(df.drop_duplicates()),'duplicate_policy':'Retain identical observations; report sensitivity analysis separately.'}
    return df,log

def iqr_flags(df):
    q1,q3 = df[FEATURES].quantile(.25),df[FEATURES].quantile(.75)
    iqr = q3-q1
    lower,upper=q1-1.5*iqr,q3+1.5*iqr
    flags=(df[FEATURES]<lower)|(df[FEATURES]>upper)
    bounds=pd.DataFrame({'lower':lower,'upper':upper,'flagged':flags.sum()})
    return flags,bounds

def run():
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    raw=pd.read_csv(ROOT/'data/iris.csv')
    df,log=clean_data(raw)
    if df.empty: raise ValueError('No valid records remain.')
    flags,bounds=iqr_flags(df)
    df.to_csv(out/'cleaned_iris.csv',index=False)
    df.drop_duplicates().to_csv(out/'deduplicated_sensitivity.csv',index=False)
    summary=df[FEATURES].describe().T
    groups=df.groupby('species')[FEATURES].agg(['mean','median','std'])
    means=df.groupby('species')[FEATURES].mean()
    corr=df[FEATURES].corr()
    missing=raw.isna().sum().rename('missing_count').to_frame()
    summary.to_csv(out/'summary_statistics.csv'); groups.to_csv(out/'species_summary.csv'); corr.to_csv(out/'correlation.csv'); bounds.to_csv(out/'outlier_summary.csv'); missing.to_csv(out/'missing_values.csv')
    df.loc[flags.any(axis=1)].assign(flagged_features=flags.loc[flags.any(axis=1)].apply(lambda x:', '.join(x.index[x]),axis=1)).to_csv(out/'flagged_observations.csv',index=False)
    log['iqr_flagged_rows']=int(flags.any(axis=1).sum()); log['iqr_flagged_cells']=int(flags.sum().sum()); log['outlier_policy']='Retain plausible biological observations; IQR flags are not errors.'
    (out/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    sns.set_theme(style='whitegrid',palette='deep')
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=130,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); df.species.value_counts().reindex(SPECIES).plot.bar(ax=ax,rot=0); ax.set(title='Species distribution',ylabel='Observations'); save(fig,'01_species_distribution.png')
    fig,axes=plt.subplots(2,2,figsize=(9,6));
    for col,ax in zip(FEATURES,axes.flat): sns.histplot(data=df,x=col,hue='species',element='step',bins=16,ax=ax); ax.set_xlabel(col.replace('_',' ')+' (cm)')
    save(fig,'02_feature_distributions.png')
    fig,axes=plt.subplots(2,2,figsize=(9,6));
    for col,ax in zip(FEATURES,axes.flat): sns.boxplot(data=df,x='species',y=col,ax=ax); ax.set_ylabel(col.replace('_',' ')+' (cm)'); ax.set_xlabel('')
    save(fig,'03_species_boxplots.png')
    fig,ax=plt.subplots(figsize=(6.6,5.2)); sns.heatmap(corr,annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',ax=ax); ax.set_title('Pearson correlation'); save(fig,'04_correlation.png')
    fig,ax=plt.subplots(figsize=(7,4.8)); sns.scatterplot(data=df,x='petal_length',y='petal_width',hue='species',style='species',ax=ax); ax.set(title='Petal measurements by species',xlabel='Petal length (cm)',ylabel='Petal width (cm)'); save(fig,'05_petal_scatter.png')
    fig,ax=plt.subplots(figsize=(8,4.4)); means.plot.bar(ax=ax,rot=0); ax.set(title='Mean measurements by species',ylabel='Mean (cm)',xlabel='Species'); save(fig,'06_species_means.png')
    fig,ax=plt.subplots(figsize=(7,3.8)); bounds.flagged.plot.bar(ax=ax,rot=15); ax.set(title='Potential outliers: global 1.5 × IQR rule',ylabel='Flagged measurements'); save(fig,'07_outliers.png')
    grid=sns.pairplot(df,hue='species',diag_kind='hist',height=1.65); grid.fig.suptitle('Pairwise feature relationships',y=1.02); grid.savefig(out/'08_pairplot.png',dpi=110,bbox_inches='tight'); plt.close(grid.fig)
    delta=(df[FEATURES].mean()-df.drop_duplicates()[FEATURES].mean()).abs().max()
    insights=[f'The dataset has {len(df)} valid observations and {len(FEATURES)} numeric measurements; species counts are '+', '.join(f'{s}: {n}' for s,n in df.species.value_counts().sort_index().items())+'.',f'There are {log["missing_cells_raw"]} missing cells and {log["invalid_rows_removed"]} invalid rows in the supplied dataset.',f'{log["identical_rows_after_first"]} identical row(s) after the first occurrence were retained because independent flowers may share rounded measurements; removing them changes any overall feature mean by at most {delta:.3f} cm.',f'The global IQR rule flags {log["iqr_flagged_rows"]} observations; all are retained because statistical rarity is not proof of a data error.',f'Petal length and width are strongly positively correlated (Pearson r = {corr.loc["petal_length","petal_width"]:.3f}); correlation is not causation.',f'Setosa has mean petal length {means.loc["setosa","petal_length"]:.3f} cm, compared with {means.loc["versicolor","petal_length"]:.3f} for versicolor and {means.loc["virginica","petal_length"]:.3f} for virginica. Petal plots separate setosa clearly; the other two groups overlap.','The balanced, small, historically collected sample supports descriptive comparisons, not conclusions about all iris populations. No predictive model is required for this EDA.']
    (out/'insights.md').write_text('# Key insights\n\n'+'\n'.join('- '+s for s in insights)+'\n')
    metrics={**log,'species_counts':df.species.value_counts().sort_index().to_dict(),'petal_correlation':float(corr.loc['petal_length','petal_width']),'max_mean_shift_after_dedup':float(delta)}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    # Self-contained HTML profiling report, no external JS or network dependencies.
    import html
    sections=[('Data quality',pd.DataFrame([{'Rows':len(df),'Columns':len(df.columns),'Missing cells (raw)':log['missing_cells_raw'],'Identical rows after first':log['identical_rows_after_first'],'IQR flagged rows':log['iqr_flagged_rows']}]).to_html(index=False)),('Column types',df.dtypes.astype(str).rename('dtype').to_frame().to_html()),('Summary statistics',summary.round(3).to_html()),('Species means',means.round(3).to_html()),('Missing values',missing.to_html()),('IQR bounds',bounds.round(3).to_html()),('Correlation',corr.round(3).to_html()),('Sample observations',df.head(10).to_html(index=False)),('Insights','<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in insights)+'</ul>')]
    body=''.join(f'<section><h2>{title}</h2>{content}</section>' for title,content in sections)
    for f in sorted(out.glob('0*.png')):
        body+=f'<section><h2>{html.escape(f.stem[3:].replace("_"," ").title())}</h2><img alt="{f.stem}" src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}"></section>'
    (out/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Iris EDA | Standalone profile</title><style>body{font:16px system-ui;color:#203040;background:#f0f4f7;margin:0}main{max-width:1000px;margin:auto;padding:30px}header,section{background:white;padding:24px;margin-bottom:18px;border:1px solid #dae2e8;border-radius:10px}h1,h2{color:#173d58}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #dce5ec;padding:8px;text-align:right}th{background:#edf4f8}img{max-width:100%;height:auto}li{margin:10px 0}a{color:#245a83}</style><main><header><h1>Iris dataset | Exploratory data analysis</h1><p>Standalone Python/Pandas profiling report. This is not a YData-generated report.</p><p>Source: <a href="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html">scikit-learn corrected Iris dataset</a>.</p></header>'+body+'</main></html>',encoding='utf-8')
    return df,metrics,insights

if __name__=='__main__':
    df,metrics,insights=run(); print(json.dumps(metrics,indent=2))
