
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import scipy.stats as stats
import scipy.cluster.hierarchy as sch
from sklearn.preprocessing import OneHotEncoder
from common.functions import reverse_hebrew_text, show_bar, check_cor, check_hist, check_box, check_unknowns, check_shapiro, check_bar


# Making sure all the columns are shown when printing
pd.set_option('display.max_columns', None)

pd.options.display.max_rows = None
## Load the data into data frame
df = pd.read_csv('../data/supervised/haim.csv')

# Identify categorical columns
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()

# Initialize and fit the encoder
encoder = OneHotEncoder(sparse_output=False)
encoded_data = encoder.fit_transform(df[categorical_columns])

# Create a new dataframe with encoded columns
encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out(categorical_columns))

# Concatenate with original numeric columns
final_df = pd.concat([df.select_dtypes(exclude=['object']), encoded_df], axis=1)

print (encoded_df)