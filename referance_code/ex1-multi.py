#######################################################################
### Task1 - Q1b - multi classification
### Itamar Glick
### Jenya Bartal

import pandas as pd
import matplotlib.pyplot as plt
from sklearn import utils
from sklearn import preprocessing
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import numpy as np
### functions


# this function creates bar plot
def show_bar(title, df):
    count = df.value_counts()
    print ("Column: %s" % df.name)
    print(count.index)
    print(count.values)
    plt.title(title)
    plt.bar(count.index, count.values)
    plt.show()


# this function create stacked bar plots
def check_cor(index_df,col_df):
    print("checking correlation between %s and %s" % (index_df.name,col_df.name))
    crosstab = pd.crosstab(index=index_df, columns=col_df)
    print(crosstab)
    title = "%s by %s" % (index_df.name,col_df.name)
    crosstab.plot.bar(stacked=True, title=title, rot=0)
    plt.show()


# this function creates the histograms
def check_hist(index_df):
    plt.hist(index_df)
    plt.xlabel(index_df.name)
    plt.ylabel('Freq')
    plt.title("%s histogram" % index_df.name)
    plt.show()


# this function creates box plot
def check_box(index_df):
    plt.title('%s box plot' % index_df.name)
    plt.boxplot(index_df, showmeans=True)
    plt.show()


# Showing all the columns when printing
pd.set_option('display.max_columns', None)
# Load drug200.csv into data frame
drug_df = pd.read_csv("drug200.csv")

# Q2b - exploring the data
print("\n#################\nQ2\n")
# print columns
print("\n*************\ncolumns:\n")
print(drug_df.columns)
# print types
print("\n*************\ndata types:\n")
print(drug_df.dtypes)

# printing shape - number of rows,columns
print("\n*************\nnum of rows:\n")
print(drug_df.shape)

# top 5 rows
print("\n*************\ntop 5:\n")
print(drug_df.head())


# Exploring Target column
print("\n*************\nchecking our target column:\n")
show_bar('Type of drug', drug_df["Drug"])

# Q3b and Q4b as we need to deal with finding as we see them.
print("\n#################\nQ3 and Q4\n")
# is null
print("\n*************\nsearching for NA:\n")
print (drug_df.isna().sum())

# Q3b - summary of all data
print("\n*************\nsummary:\n")
print(drug_df.describe(include='all'))

# Q3b - exploring categories
print("\n*************\ndistributions of columns:\n")
for col in drug_df.columns:
    if drug_df[col].dtype == 'object' and col != "Drug":
        show_bar(col, drug_df[col])

print("\n*************\nsummary of categories:\n")
print(drug_df.describe(include=['object','category']))

# Q3b - creating correlations and stacked bar plots
print("\n*************\ncheck correlations:\n")
for col in drug_df.columns:
    if drug_df[col].dtype == 'object' and col != "Drug":
        check_cor(drug_df["Drug"], drug_df[col])

# Q3b exploring the numerical data:
print("\n*************\nsummary numeric:\n")
print(drug_df.describe())

# Q3b - exploring histograms and box plots
for col in drug_df.columns:
    if drug_df[col].dtype != 'object':
        check_hist(drug_df[col])
        check_box(drug_df[col])

# Q3b - correlations of numeric columns
# Q3b - create scatter plot for age and NA_to_K, with target(drug type) as color
na = drug_df['Na_to_K']
q1 = na.quantile(0.25)
q3 = na.quantile(0.75)
iqr = q3-q1
outliers = na[na > q3 + 1.5*iqr]
print("\n outliers of NA_to_K")
print(outliers.describe())

# Q3b - preparing the labels categories.
le = preprocessing.LabelEncoder()
le.fit(drug_df["Drug"])
drug_labels = le.transform(drug_df["Drug"])

scatter = plt.scatter(drug_df.Age, drug_df.Na_to_K, c=drug_labels)
plt.xlabel("Age")
plt.ylabel("Sodium to potassium ratio in blood")
plt.title("Age by NA_to_K and drug type (color) and Sex (size)")
plt.show()

# Q4b labeling the  columns for knn and regression
le.fit(drug_df.Cholesterol)
drug_df['Cholesterol'] = le.transform(drug_df['Cholesterol'])
le.fit(drug_df.BP)
drug_df['BP'] = le.transform(drug_df.BP)
le.fit(drug_df.Sex)
drug_df['Sex'] = le.transform(drug_df.Sex)
le.fit(drug_df["Drug"])
drug_df["Drug"] = le.transform(drug_df["Drug"])

# Q5b splitting the data
features = drug_df.drop(columns=['Drug'], axis=1)
# Q5b - normalizing the numerics columns
features_num = features[['Na_to_K', 'Age']]
scaler = StandardScaler()
features_norm = scaler.fit_transform(features_num)
features.drop(columns=features_num.columns, inplace=True)
features_norm_dp = pd.DataFrame(features_norm, columns=features_num.columns)
features = pd.concat([features_norm_dp, features], axis='columns')

# Q4b - Na_to_K - is done now, as removing them before, made a mess after using pd.concat()
# Q4b - since we see that above na_to_k 14 all the same drug we can remove outliers.
features.drop(outliers.index,  inplace=True)
target = drug_df['Drug'].drop(outliers.index)
# features.to_csv("drug200_features.csv", index=False)
# target.to_csv("drug200_target.csv", index=False)
# Q5b - splitting
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=1146)

# Q6b KNN
accurecy_test = []
accurecy_train = []
f1_knn = []

# Q6b - running on range of K's to find the best one
for i in range(1, 40):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train,y_train)
    pred_test = knn.predict(X_test)
    pred_train = knn.predict(X_train)
    accurecy_test.append(accuracy_score(y_test, pred_test))
    accurecy_train.append(accuracy_score(y_train, pred_train))
    f1_knn.append(f1_score(y_test,pred_test, average='weighted'))

plt.figure(figsize=(12,6))
plt.plot(range(1, 40), accurecy_test, color='red', linestyle='dashed', marker='o', markerfacecolor='blue', markersize=10)
plt.title("Accuracy K value")
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.show()

# Q6a - we see that k=1 is the best. showing results
print(max(accurecy_test))
print("showing k=1-4")
print(accurecy_test[0:3])
print("KNN k=1:")
print ("The accuracy on train set is", accurecy_train[0])
print ("The accuracy on test set is", accurecy_test[0])
print ("The F1 score on test set is", f1_knn[0])


# Q6b - Logistics
# Q6b - testing default iterations = 100
clf = LogisticRegression(random_state=1234)
clf.fit(X_train, y_train)

# Q6b - showing logistics results
log_train_pred = clf.predict(X_train)
print ("logistic:")
print ("The accuracy on train set is", accuracy_score(y_train, log_train_pred))

log_test_pred = clf.predict(X_test)
log_f1 = f1_score(y_test,log_test_pred, average='weighted')
print ("The accuracy on test set is", accuracy_score(y_test, log_test_pred))
print ("The f1 score on test set is", log_f1)

# Q6a - comparing the algorithms - which is the best.
print("comparisons:")
print("knn - k=1, accurecy: ", accurecy_test[0], " F1 score: ", f1_knn[0])
print("logistics , accurecy: ", accuracy_score(y_test, log_test_pred), " F1 score: ", log_f1)