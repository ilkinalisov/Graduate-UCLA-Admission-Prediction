import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the cleaned dataset
data = pd.read_csv('/data/processed_data.csv')

# Strip any extra whitespace from column names
data.columns = data.columns.str.strip()

# Correlation Matrix 
corr_matrix = data.corr()
print("Correlation matrix:\n", corr_matrix)

# Extract correlations with 'Chance of Admit' and sort
corr_with_target = corr_matrix['Chance of Admit'].drop('Chance of Admit')  # remove self-correlation
corr_with_target_sorted = corr_with_target.sort_values(ascending=False)

# Print the ranking of features based on correlation with 'Chance of Admit'
print("\nFeature ranking based on correlation with Chance of Admit:")
for i, (feature, corr_value) in enumerate(corr_with_target_sorted.items(), 1):
    print(f"{i}. {feature}: {corr_value:.4f}")

# Highlight the top feature
top_feature = corr_with_target_sorted.index[0]
top_corr_value = corr_with_target_sorted.iloc[0]
print(f"\nMost influential feature based on correlation: {top_feature} ({top_corr_value:.4f})")

# Save Correlation Matrix
corr_matrix.to_csv('src/exploration/correlation_matrix.csv', index=True)
print("\nCorrelation matrix saved to src/exploration/correlation_matrix.csv")

# Visualizations

# Heatmap of correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Feature Correlations")
plt.savefig('src/exploration/correlation_heatmap.png')  # Save heatmap
plt.close()

# Pairplot for selected features
selected_features = ['GRE Score', 'TOEFL Score', 'CGPA', 'Research', 'Chance of Admit']
sns.pairplot(data[selected_features], corner=True)
plt.suptitle("Pairplot of Selected Features", y=1.02)  # Title above the plot
plt.savefig('src/exploration/pairplot.png')  # Save pairplot
plt.close()

# Scatter Plots
# Scatter plot for CGPA vs Chance of Admit
sns.scatterplot(x=data['CGPA'], y=data['Chance of Admit'])
plt.title("CGPA vs Chance of Admit")
plt.savefig('src/exploration/CGPA_vs_Chance_of_Admit.png')  # Save scatter plot
plt.close()

# Scatter plot for GRE Score vs Chance of Admit
sns.scatterplot(x=data['GRE Score'], y=data['Chance of Admit'])
plt.title("GRE Score vs Chance of Admit")
plt.savefig('src/exploration/GRE_vs_Chance_of_Admit.png')  # Save scatter plot
plt.close()


