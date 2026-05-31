import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("network_data.csv")

label_names = {0: 'Normal', 1: 'DDoS', 2: 'Port Scan', 3: 'Brute Force'}
df['label_name'] = df['label'].map(label_names)

print("Dataset shape:", df.shape)
print("\nBasic statistics:")
print(df.describe().round(2))

# ── Plot 1: Class distribution ───────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Network Traffic Feature Distributions by Class', fontsize=14)

# Key features to visualize
features = [
    'packets_per_sec',
    'bytes_per_sec', 
    'unique_dest_ports',
    'unique_src_ips',
    'login_attempts',
    'connection_count'
]

colors = {'Normal': 'green', 'DDoS': 'red', 'Port Scan': 'orange', 'Brute Force': 'purple'}

for ax, feature in zip(axes.flatten(), features):
    for label, color in colors.items():
        subset = df[df['label_name'] == label][feature]
        ax.hist(subset, bins=50, alpha=0.5, label=label, color=color)
    ax.set_title(feature)
    ax.set_xlabel('Value')
    ax.set_ylabel('Count')
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150)
print("\nSaved feature_distributions.png")

# ── Plot 2: Correlation heatmap ──────────────────────────────────────────────
plt.figure(figsize=(12, 10))
corr = df.drop(columns=['label_name']).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
print("Saved correlation_heatmap.png")

# ── Plot 3: Box plots for key features ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, feature in zip(axes, ['packets_per_sec', 'unique_dest_ports', 'login_attempts']):
    df.boxplot(column=feature, by='label_name', ax=ax)
    ax.set_title(feature)
    ax.set_xlabel('Class')

plt.suptitle('Key Feature Distributions by Attack Class')
plt.tight_layout()
plt.savefig('boxplots.png', dpi=150)
print("Saved boxplots.png")

print("\nEDA complete! Open the PNG files to see your data.")