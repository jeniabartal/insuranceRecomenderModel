from common.functions import reverse_hebrew_text, show_bar, check_cor, check_hist, check_box, check_unknowns
import pandas as pd
import os
import glob
#%%
files = glob.glob('../data/*.csv')
print(files)
dataframes = {}
unknowns = {}
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
for file in files:
    dataframes[file.split('/')[-1].split('.')[0]] = pd.read_csv(file)


for df in dataframes.keys():
    unknowns[df] = {}
    for col in dataframes[df]:
        if (dataframes[df][col].dtype == 'object' ):
           unknowns[df][col] = check_unknowns(dataframes[df],col )

for df in unknowns.keys():
    print("******************************************")
    print("Table: %s" % df)
    for column in unknowns[df].keys():
        color = " "
        if unknowns[df][column] >= 15.0:
            color = "\033[31m"
        print(" %s%s = %s%s" % (color,column,unknowns[df][column],"\033[0m"))