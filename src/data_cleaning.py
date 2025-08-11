def clean_missing_values(df, method='ffill'):
    """Fill missing values in DataFrame."""
    if method == 'ffill':
        df_cleaned = df.fillna(method='ffill')
    elif method == 'bfill':
        df_cleaned = df.fillna(method='bfill')
    else:
        df_cleaned = df.fillna(method=method)
    return df_cleaned

def check_data_types(df):
    print("Data Types:")
    print(df.dtypes)
    print("\n")

def check_missing_values(df):
    print("Missing values per column:")
    print(df.isnull().sum())
    print("\n")

def handle_missing_values(df, method='ffill'):
    """Fill missing values using forward fill by default"""
    if method == 'interpolate':
        df_clean = df.interpolate()
    elif method == 'drop':
        df_clean = df.dropna()
    else:
        df_clean = df.fillna(method='ffill')
    return df_clean

def get_basic_stats(df):
    print("Basic statistics:")
    print(df.describe())
    print("\n")

def normalize_column(df, col_name):
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    df[col_name] = scaler.fit_transform(df[[col_name]])
    return df

