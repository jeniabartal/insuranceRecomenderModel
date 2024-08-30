import pandas as pd
import matplotlib.pyplot as plt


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
