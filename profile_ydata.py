"""Generate the official YData HTML profile (optional dependency required)."""
from pathlib import Path
import pandas as pd
from analysis import clean_data

def main():
    try:
        from ydata_profiling import ProfileReport
    except ImportError as exc:
        raise SystemExit('Install ydata-profiling: python -m pip install ydata-profiling') from exc
    root=Path(__file__).resolve().parent
    df,_=clean_data(pd.read_csv(root/'data/iris.csv'))
    (root/'outputs').mkdir(exist_ok=True)
    ProfileReport(df,title='Iris dataset – YData profile',explorative=True).to_file(root/'outputs/ydata_report.html')

if __name__=='__main__': main()
