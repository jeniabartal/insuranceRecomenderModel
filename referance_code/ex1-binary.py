#######################################################################
### Task1 - Q1a - binary classification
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

# Making sure all the columns are shown when printing
pd.set_option('display.max_columns', None)
## Load the Churn_Modelling.csv into data frame
churn_df = pd.read_csv("Churn_Modelling.csv")
# Q2a - exploring the data
print("\n#################\nQ2\n")
# print columns
print("\n*************\ncolumns:\n")
print(churn_df.columns)
# print types
print("\n*************\ndata types:\n")
print(churn_df.dtypes)

# printing shape - number of rows,columns
print("\n*************\nnum of rows:\n")
print(churn_df.shape)

# top 5 rows
print("\n*************\ntop 5:\n")
print(churn_df.head())

# Exploring Target column (Exited)
print("\n*************\nchecking our target column:\n")
exited_count = churn_df["Exited"].value_counts()
print (exited_count.index)
print (exited_count.values)
plt.title('Remained or left the bank')
plt.bar(['remained','left'], exited_count.values)
plt.show()

## Q3a - Q4a - as we need to deal with finding as we see them.
print("\n#################\nQ3 and Q4\n")
# is null
print("\n*************\nsearching for NA:\n")
print (churn_df.isna().sum())

print("\n*************\nsummary:\n")
print(churn_df.describe(include='all'))

# Q4a - found that customrID, rownumber and surename are not interesting we will remove them
churn_df.drop(["RowNumber","CustomerId","Surname"], axis=1, inplace=True)
print("\n*************\nremoved the columns - now have 11:\n")
print(churn_df.shape)

## Q4a found 3 columns that should be boolean and not numbers. fixing

churn_df['HasCrCard'] = churn_df['HasCrCard'].astype(bool)
churn_df['IsActiveMember'] = churn_df['IsActiveMember'].astype(bool)
churn_df['Exited'] = churn_df['Exited'].astype(bool)

# Q3a - exploring the categorical columns. print categories counts
print("\n*************\ndistributions of columns:\n")
for col in churn_df.columns:
    if (churn_df[col].dtype == 'object' ):
        print(churn_df[col].value_counts())

# Q3a - summary of category columns
print("\n*************\nsummary of categories:\n")
print(churn_df.describe(include=['object','category']))

# Q3a - creating correlations and stacked bar plots
print("\n*************\ncheck correlations:\n")
# Q3 - rename true / false to Remained and left for the graph
exited = churn_df['Exited'].replace({True: 'Left', False: 'Remained'})
# Q3a - exited and gender: (rename true/false to Yes/No)
exited_gender = pd.crosstab(index=exited, columns=churn_df['Gender'])
print (exited_gender)
exited_gender.plot.bar(stacked=True, title='Exited by Gender',rot=0)
plt.show()
# Q3a - exited and credit card:
exited_credit = pd.crosstab(index=exited, columns=churn_df['HasCrCard'].replace({True: 'Yes', False: 'No'}))
print (exited_credit)
exited_credit.plot.bar(stacked=True, title='Exited by Has Credit Card',rot=0)
plt.show()
# Q3a - exited and was active:
exited_active = pd.crosstab(index=exited, columns=churn_df['IsActiveMember'].replace({True: 'Yes', False: 'No'}))
print (exited_active)
exited_active.plot.bar(stacked=True, title='Exited by Active',rot=0)
plt.show()
# Q3a - exited and  geo:
exited_geo = pd.crosstab(index=exited, columns=churn_df['Geography'])
print (exited_geo)
exited_geo.plot.bar(stacked=True, title='Exited by Geo',rot=0)
plt.show()

# Q3a - exploring the numerical data:
print("\n*************\nsummary numeric:\n")
print(churn_df.describe())

# Q3a - histograms
# creditscore
plt.hist(churn_df['CreditScore'])
plt.xlabel('Credit Score')
plt.ylabel('Freq')
plt.title('Credit Score histogram')
plt.show()
# Q3a - checking how many and who are under 400:
print (churn_df[churn_df.CreditScore < 400])
print (churn_df[churn_df.CreditScore < 400].count())

# Balance
plt.hist(churn_df['Balance'])
plt.xlabel('Balance')
plt.ylabel('Freq')
plt.title('Balance histogram')
plt.show()

# Q3a - checking the 0 is too high
Balance = churn_df['Balance']
print("\nBalance == 0\n")
print(Balance[churn_df.Balance == 0].count())

# Q3a - how many of them left the bank?
balance_exit = churn_df[(churn_df.Balance == 0) & ( churn_df.Exited == 1) ]
print("\nBalance == 0 and Left the bank\n")
print(balance_exit['Exited'].count())

# num of products
print("\n*************\nChecking num of products:\n")
plt.title('numOfProducts box plot')
plt.boxplot(churn_df.NumOfProducts, showmeans=True)
plt.show()

# Q3a - we see outliers, checking further
print(churn_df['NumOfProducts'].value_counts())
numof_crosstab = pd.crosstab(index=churn_df['NumOfProducts'], columns=churn_df['Exited'], margins=True)
print(numof_crosstab)

# Q3a - in Age column summary, we see max 92, lets check for outliers in box plot
print("\n*************\nChecking Age column:\n")
plt.title('Age box plot')
plt.boxplot(churn_df.Age, showmeans=True)
plt.show()

# Q3a - checking against exited if correlate
age_crosstab = pd.crosstab(index=churn_df['Age'], columns=churn_df['Exited'], margins=True)
print(age_crosstab)

# Q4a - Discretization of Age column
bins = [17, 32, 44, 65, 93]
labels = ['young', 'mid', 'old', 'very old']
churn_df['ageRange'] = pd.cut(churn_df['Age'], bins=bins, labels=labels)
print (churn_df['ageRange'].head())
print(churn_df[['Age', 'ageRange']].describe(include='all'))

ageRange_crosstab = pd.crosstab(index=churn_df['ageRange'], columns=churn_df['Exited'], margins=True)
print(ageRange_crosstab)

# Q4a - labeling ageRange to be used with KNN / regression
le = preprocessing.LabelEncoder()
le.fit(churn_df['ageRange'])
churn_df['ageRange'] = le.transform(churn_df['ageRange'])

# at the beginning we also labeled gender and geography, but as we later removed them, we Commented them

# le.fit(churn_df['Geography'])
# churn_df['geographyLabels'] = le.transform(churn_df['Geography'])
# le.fit(churn_df['Gender'])
# churn_df['genderLabels'] = le.transform(churn_df['Gender'])

# Q4a - the top 5 rows with the changes of labeling
print (churn_df.head())

# Q5a - splitting the data

# Q5a - as gender and geography does not add enough information for ML, removing them
features = churn_df.drop(columns=['Exited','Gender','Geography'])

# Q5a - normalizing the numerics with standard mean/SD
features_num = features.select_dtypes(include='number')
scaler = StandardScaler()
features_norm = scaler.fit_transform(features_num)
features.drop(columns=features_num.columns, inplace=True)
features = pd.concat([pd.DataFrame(features_norm, columns=features_num.columns),features], axis=1)

# Q5a - our target (label column)
target = churn_df['Exited']
# features.to_csv("churn_modeling_features.csv", index=False)
# target.to_csv("churn_modeling_target.csv", index=False)
# Q5a - the split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=1146)

# Q6a - KNN
accurecy_test = []
accurecy_train = []
f1_knn = []

# Q6a - running on range of K's to find the best one
for i in range(1, 40):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train,y_train)
    pred_test = knn.predict(X_test)
    pred_train = knn.predict(X_train)
    accurecy_test.append(accuracy_score(y_test, pred_test))
    accurecy_train.append(accuracy_score(y_train, pred_train))
    f1_knn.append(f1_score(y_test,pred_test))

plt.figure(figsize=(12,6))
plt.plot(range(1, 40), accurecy_test, color='red', linestyle='dashed', marker='o', markerfacecolor='blue', markersize=10)
plt.title("Accuracy K value")
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.show()

# Q6a - we see that k=15 is the best. showing results
print(max(accurecy_test))
print("showing k=14-18")
print(accurecy_test[13:17])
print("KNN k=15:")
print("The accuracy on train set is", accurecy_train[14])
print("The accuracy on test set is", accurecy_test[14])
print("The F1 score on test set is", f1_knn[14])


# Q6a - Logistics
# Q6a - testing default iterations = 100
clf = LogisticRegression(random_state=1234)
clf.fit(X_train, y_train)

# Q6a - showing logistics results
log_train_pred = clf.predict(X_train)
print ("logistic:")
print ("The accuracy on train set is", accuracy_score(y_train, log_train_pred))

log_test_pred = clf.predict(X_test)
log_f1 = f1_score(y_test,log_test_pred)
print ("The accuracy on test set is", accuracy_score(y_test, log_test_pred))
print ("The f1 score on test set is", log_f1)

# Q6a - comparing the algorithms - which is the best
print("comparisons:")
print("knn - k=15, accurecy: ", accurecy_test[14], " F1 score: ", f1_knn[14])
print("logistics , accurecy: " , accuracy_score(y_test, log_test_pred), " F1 score: " ,log_f1)


