import pandas as pd

def chronological_split(series: pd.Series, train_end: str, test_start: str, test_end: str):
    train = series.loc[:train_end]
    test  = series.loc[test_start:test_end]
    return train, test
