import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('CSV_files\\EA_sports_model_ready.csv')

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['franchise', 'date'])

# --- Option A: Single Combined Multi-Line Chart ---
plt.figure(figsize=(14, 7))
sns.set_style("whitegrid")

sns.lineplot(
    data=df,
    x='date',
    y='total',
    hue='franchise',
    marker='o',
    linewidth=1.8,
    palette='tab20'
)

plt.title('EA Sports Franchise Sales Over Time (Millions)', fontsize=14, fontweight='bold')
plt.xlabel('Release Date')
plt.ylabel('Total Global Sales (M)')
plt.legend(title='Franchise', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.show()

# --- Option B: Small Multiples Grid (Best for seeing all series clearly) ---
g = sns.relplot(
    data=df,
    x='date',
    y='total',
    col='franchise',
    col_wrap=4,
    kind='line',
    marker='o',
    height=3,
    aspect=1.3,
    facet_kws={'sharey': False}  # Lets smaller franchises use their own y-scale
)
g.set_titles("{col_name}")
g.set_axis_labels("Date", "Sales (M)")
plt.tight_layout()
plt.show()

        

