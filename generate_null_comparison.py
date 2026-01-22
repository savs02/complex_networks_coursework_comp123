import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

null_df = pd.read_csv('null_model_results.csv')

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left panel: observed vs null with confidence band
ax1 = axes[0]
years = null_df['year']
ax1.fill_between(years, null_df['null_lower'], null_df['null_upper'], 
                  alpha=0.3, color='gray', label='Null model ±2σ')
ax1.plot(years, null_df['null_mean'], '--', color='gray', linewidth=1.5, label='Null mean')
ax1.plot(years, null_df['observed'], 'o-', color='#2E86AB', linewidth=2, 
         markersize=8, label='Observed')

# highlight years where observed falls outside the band
for _, row in null_df.iterrows():
    if row['observed'] < row['null_lower']:
        ax1.plot(row['year'], row['observed'], 'o', color='#E94F37', markersize=10, zorder=5)
    elif row['observed'] > row['null_upper']:
        ax1.plot(row['year'], row['observed'], 'o', color='#44AF69', markersize=10, zorder=5)

ax1.set_xlabel('Year')
ax1.set_ylabel('Cross-Regional Tie Fraction')
ax1.set_title('Observed vs Null Model Expectation')
ax1.legend(loc='lower left')
ax1.set_ylim(0.45, 0.85)
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)

# Right panel: z-scores with significance threshold
ax2 = axes[1]
colors = ['#E94F37' if z < -1.96 else '#44AF69' if z > 1.96 else '#999999' 
          for z in null_df['z_score']]
bars = ax2.bar(years, null_df['z_score'], color=colors, edgecolor='black', linewidth=0.5)

ax2.axhline(y=0, color='black', linewidth=1)
ax2.axhline(y=-1.96, color='red', linestyle='--', linewidth=1, alpha=0.7, label='p = 0.05 threshold')
ax2.axhline(y=1.96, color='red', linestyle='--', linewidth=1, alpha=0.7)

ax2.set_xlabel('Year')
ax2.set_ylabel('Z-Score (Observed - Null)')
ax2.set_title('Statistical Deviation from Random Mixing')
ax2.set_xticks(years)
ax2.set_xticklabels(years, rotation=45)
ax2.legend(loc='lower left')

# annotate the extreme values
for _, row in null_df.iterrows():
    if abs(row['z_score']) > 2.5:
        ax2.annotate(f"z={row['z_score']:.1f}", 
                     xy=(row['year'], row['z_score']),
                     xytext=(0, -15 if row['z_score'] < 0 else 15),
                     textcoords='offset points',
                     ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('./fig11_null_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nSummary statistics:")
print(null_df[['year', 'observed', 'null_mean', 'z_score']].to_string(index=False))