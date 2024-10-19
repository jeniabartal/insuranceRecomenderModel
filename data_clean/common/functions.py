import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import shapiro, ks_2samp


def calculate_metrics(y_predict, y_test):
    # Convert to numpy arrays if inputs are pandas DataFrames or Series
    if isinstance(y_predict, (pd.DataFrame, pd.Series)):
        y_predict = y_predict.to_numpy()
    if isinstance(y_test, (pd.DataFrame, pd.Series)):
        y_test = y_test.to_numpy()

    # Ensure that the input arrays have the same length
    if len(y_predict) != len(y_test):
        raise ValueError("The length of y_predict and y_test must be the same.")

    # Calculate Absolute Difference
    absolute_difference = np.abs(y_test - y_predict)
    mean_absolute_difference = np.mean(absolute_difference)

    # Calculate KS Statistic
    ks_statistic, ks_p_value = ks_2samp(y_test.ravel(), y_predict.ravel())

    return {
        'Mean Absolute Difference': mean_absolute_difference,
        'KS Statistic': ks_statistic,
        'KS p-value': ks_p_value
    }



def check_unknowns(index_df, col_name):
    total = index_df[col_name].count()
    num_of_unknowns = index_df[col_name].value_counts().get('לא ידוע', 0)
    return (num_of_unknowns / total) * 100


# Function to reverse Hebrew text
def reverse_hebrew_text(text):
    return text[::-1]


### Will create Bar plot
def show_bar(title, df):
    count = df.value_counts()
    print("Column: %s" % df.name)
    print(count.index)
    print(count.values)
    plt.title(title)
    plt.bar(count.index, count.values)
    plt.show()


def check_shapiro(index_df):
    # Perform Shapiro-Wilk test on the 'HouseCost' column
    stat, p_value = shapiro(index_df)
    print(f'Statistic: {stat}, p-value: {p_value}')
    # Interpretation
    if p_value < 0.05:
        print("The data does not follow a normal distribution (reject H0).")
    else:
        print("The data follows a normal distribution (fail to reject H0).")


# this function create stacked bar plots
def check_cor(index_df, col_df):
    print("checking correlation between %s and %s" % (index_df.name, col_df.name))

    # Reverse the Hebrew text in the DataFrame

    index_df = index_df.apply(reverse_hebrew_text)
    col_df = col_df.apply(reverse_hebrew_text)

    # Create a crosstab
    # plt.figure(figsize=(14, 8))
    crosstab = pd.crosstab(index=index_df, columns=col_df)
    print(crosstab)
    title = "%s by %s" % (index_df.name, col_df.name)
    crosstab.plot.bar(stacked=True, title=title, rot=0, figsize=(14, 8))
    plt.show()


# this function creates the histograms
def check_hist(index_df):
    plt.hist(index_df, bins=50)
    plt.xlabel(index_df.name)
    plt.ylabel('Freq')
    plt.title("%s histogram" % index_df.name)
    plt.show()


# this function creates box plot
def check_box(index_df):
    plt.title('%s box plot' % index_df.name)
    plt.boxplot(index_df, showmeans=True)
    plt.show()


def check_bar(index_df, name):
    index_df = index_df.apply(reverse_hebrew_text)
    frequency = index_df.value_counts()
    plt.figure(figsize=(10, 6))
    frequency.plot(kind='bar')
    plt.title('Frequency of ' + name)
    plt.xlabel(name)
    plt.ylabel('Frequency')
    plt.xticks(rotation=45)
    plt.show()


def one_hot_encode(data, categories):
    encoded_data = []
    for item in data:
        encoding = [0] * len(categories)
        if item in categories:
            encoding[categories.index(item)] = 1
        encoded_data.append(encoding)
    return encoded_data
