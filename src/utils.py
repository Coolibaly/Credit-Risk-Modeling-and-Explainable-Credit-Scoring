
def inspect_table(df, name):
    
    """Displays a quick summary of a table."""
    print(f"\n--------------------- {name} ---------------------")
    print(f"Dimensions : {df.shape[0]} lines × {df.shape[1]} coloumns")
    print(f"Coloumns   : {list(df.columns)}")
    missing = df.isnull().sum()
    if missing.any():
        print(f"missing values : \n---------- \n{missing[missing > 0]} \n----------")
    else:
        print("No missing values")
    print("-"*52)
    

def data_cleaning():
    pass