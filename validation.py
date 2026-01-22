"""
Validation & Robustness Checks
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy import stats
import random
import warnings
warnings.filterwarnings('ignore')


EMERGING_POWERS = [
    'Brazil', 'Russia', 'India', 'China', 'South Africa',
    'United Arab Emirates', 'Qatar', 'Saudi Arabia', 'Kuwait', 'Bahrain', 'Oman',
    'Turkey', 'Indonesia', 'Mexico', 'Nigeria', 'Egypt'
]

TRADITIONAL_POWERS = [
    'United States', 'United Kingdom', 'France', 'Germany', 'Italy',
    'Canada', 'Japan', 'Australia', 'Netherlands', 'Belgium', 'Spain'
]

COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C',
    'other': '#95A5A6',
}

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.family': 'serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
})


def load_data(filepath):
    df = pd.read_excel(filepath, sheet_name='Data')
    df = df.rename(columns={
        'Sending Country': 'sender',
        'Destination': 'receiver',
        'Year': 'year',
        'Sending Region': 'sender_region',
        'Destination Region': 'receiver_region',
        'LOR': 'lor'
    })
    return df


def build_network(df, year=None, memory=1, cumulative=False, start_year=None, end_year=None, lor_threshold=0):
    G = nx.DiGraph()
    
    if cumulative:
        for y in range(start_year, end_year + 1):
            data = df[(df['year'] == y) & (df['lor'] > lor_threshold)]
            current = set(zip(data['sender'], data['receiver']))
            
            previous = set()
            for py in range(y - memory, y):
                if py >= df['year'].min():
                    prev_data = df[(df['year'] == py) & (df['lor'] > lor_threshold)]
                    previous.update(zip(prev_data['sender'], prev_data['receiver']))
            
            new_ties = current - previous
            for s, r in new_ties:
                if not G.has_edge(s, r):
                    lor_val = data[(data['sender'] == s) & (data['receiver'] == r)]['lor'].values
                    G.add_edge(s, r, weight=lor_val[0] if len(lor_val) > 0 else 1)
        
        final_data = df[df['year'] == end_year]
    else:
        data = df[(df['year'] == year) & (df['lor'] > lor_threshold)]
        current = set(zip(data['sender'], data['receiver']))
        
        previous = set()
        for py in range(year - memory, year):
            if py >= df['year'].min():
                prev_data = df[(df['year'] == py) & (df['lor'] > lor_threshold)]
                previous.update(zip(prev_data['sender'], prev_data['receiver']))
        
        new_ties = current - previous
        for s, r in new_ties:
            lor_val = data[(data['sender'] == s) & (data['receiver'] == r)]['lor'].values
            G.add_edge(s, r, weight=lor_val[0] if len(lor_val) > 0 else 1)
        
        final_data = data
    
    s_reg = dict(zip(final_data['sender'], final_data['sender_region']))
    r_reg = dict(zip(final_data['receiver'], final_data['receiver_region']))
    all_reg = {**s_reg, **r_reg}
    
    for node in G.nodes():
        G.nodes[node]['region'] = all_reg.get(node, 'Unknown')
        if node in EMERGING_POWERS:
            G.nodes[node]['power_type'] = 'Emerging'
        elif node in TRADITIONAL_POWERS:
            G.nodes[node]['power_type'] = 'Traditional'
        else:
            G.nodes[node]['power_type'] = 'Other'
    
    return G


def get_cross_regional_fraction(G):
    cross, total = 0, 0
    for u, v in G.edges():
        ur = G.nodes[u].get('region')
        vr = G.nodes[v].get('region')
        if ur and vr:
            total += 1
            if ur != vr:
                cross += 1
    return cross / total if total > 0 else 0


def validate_q1_trend(yearly_data):
    years = np.array([r['year'] for r in yearly_data])
    fracs = np.array([r['cross_regional_fraction'] for r in yearly_data])
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(years, fracs)
    tau, tau_p = stats.kendalltau(years, fracs)
    
    return {
        'slope_per_year': slope,
        'slope_pct_per_year': slope * 100,
        'r_squared': r_value ** 2,
        'p_value': p_value,
        'kendall_tau': tau,
        'kendall_p': tau_p,
        'direction': 'decreasing' if slope < 0 else 'increasing'
    }


def validate_q1_period_comparison(yearly_data):
    early = [r['cross_regional_fraction'] for r in yearly_data if r['year'] in [2013, 2014, 2015, 2016]]
    late = [r['cross_regional_fraction'] for r in yearly_data if r['year'] in [2019, 2020, 2021, 2022]]
    
    t_stat, t_p = stats.ttest_ind(early, late)
    u_stat, u_p = stats.mannwhitneyu(early, late, alternative='two-sided')
    
    pooled_std = np.sqrt((np.std(early) ** 2 + np.std(late) ** 2) / 2)
    cohens_d = (np.mean(early) - np.mean(late)) / pooled_std if pooled_std > 0 else 0
    
    return {
        'early_mean': np.mean(early),
        'late_mean': np.mean(late),
        'difference': np.mean(early) - np.mean(late),
        't_p': t_p,
        'mannwhitney_p': u_p,
        'cohens_d': cohens_d,
        'effect_size': 'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small'
    }


def validate_q2_effect_size(G):
    em_ties = [G.out_degree(n) for n in G.nodes() if n in EMERGING_POWERS]
    tr_ties = [G.out_degree(n) for n in G.nodes() if n in TRADITIONAL_POWERS]
    
    if not em_ties or not tr_ties:
        return None
    
    pooled_std = np.sqrt(
        ((len(em_ties) - 1) * np.std(em_ties, ddof=1) ** 2 +
         (len(tr_ties) - 1) * np.std(tr_ties, ddof=1) ** 2) /
        (len(em_ties) + len(tr_ties) - 2)
    )
    cohens_d = (np.mean(em_ties) - np.mean(tr_ties)) / pooled_std if pooled_std > 0 else 0
    
    return {
        'emerging_mean': np.mean(em_ties),
        'traditional_mean': np.mean(tr_ties),
        'cohens_d': cohens_d,
        'effect_size': 'large' if abs(cohens_d) > 0.8 else 'medium' if abs(cohens_d) > 0.5 else 'small'
    }


def validate_q3_brokerage(G):
    bc = nx.betweenness_centrality(G, normalized=True)
    
    em_bc = [bc[n] for n in G.nodes() if n in EMERGING_POWERS]
    tr_bc = [bc[n] for n in G.nodes() if n in TRADITIONAL_POWERS]
    
    if not em_bc or not tr_bc:
        return None
    
    u_stat, u_p = stats.mannwhitneyu(em_bc, tr_bc, alternative='two-sided')
    
    observed_diff = np.mean(em_bc) - np.mean(tr_bc)
    pooled = em_bc + tr_bc
    n_em = len(em_bc)
    
    perm_diffs = []
    for _ in range(10000):
        random.shuffle(pooled)
        perm_diffs.append(np.mean(pooled[:n_em]) - np.mean(pooled[n_em:]))
    
    perm_p = np.mean([abs(d) >= abs(observed_diff) for d in perm_diffs])
    
    return {
        'emerging_mean_bc': np.mean(em_bc),
        'traditional_mean_bc': np.mean(tr_bc),
        'difference': observed_diff,
        'mannwhitney_p': u_p,
        'permutation_p': perm_p
    }


def sensitivity_lor_threshold(df, thresholds=[0, 0.25, 0.5, 0.75]):
    results = []
    for thresh in thresholds:
        G = build_network(df, cumulative=True, start_year=2013, end_year=2022, lor_threshold=thresh)
        em_ties = sum(G.out_degree(n) for n in G.nodes() if n in EMERGING_POWERS)
        tr_ties = sum(G.out_degree(n) for n in G.nodes() if n in TRADITIONAL_POWERS)
        results.append({
            'lor_threshold': thresh,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'cross_regional': get_cross_regional_fraction(G),
            'emerging_ties': em_ties,
            'traditional_ties': tr_ties
        })
    return pd.DataFrame(results)


def sensitivity_memory_window(df, windows=[1, 2, 3, 5]):
    results = []
    for k in windows:
        G = build_network(df, cumulative=True, start_year=2013, end_year=2022, memory=k)
        em_ties = sum(G.out_degree(n) for n in G.nodes() if n in EMERGING_POWERS)
        tr_ties = sum(G.out_degree(n) for n in G.nodes() if n in TRADITIONAL_POWERS)
        results.append({
            'memory_window': k,
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'cross_regional': get_cross_regional_fraction(G),
            'emerging_ties': em_ties,
            'traditional_ties': tr_ties
        })
    return pd.DataFrame(results)


def plot_validation(yearly_data, perm_dist, observed_diff, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    years = [r['year'] for r in yearly_data]
    fracs = [r['cross_regional_fraction'] * 100 for r in yearly_data]
    
    axes[0].scatter(years, fracs, s=100, c=COLORS['primary'], zorder=3)
    slope, intercept, r, p, se = stats.linregress(years, fracs)
    axes[0].plot(years, [slope * y + intercept for y in years], '--', color=COLORS['secondary'], lw=2,
                 label=f'Trend: {slope:.2f}%/yr (p={p:.3f})')
    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('Cross-Regional (%)')
    axes[0].set_title('Q1: Trend Significance')
    axes[0].legend()
    
    axes[1].hist(perm_dist, bins=50, color=COLORS['other'], edgecolor='white', alpha=0.7)
    axes[1].axvline(observed_diff, color=COLORS['secondary'], lw=3, label=f'Observed = {observed_diff:.1f}')
    axes[1].axvline(0, color='black', ls='--', lw=2)
    axes[1].set_xlabel('Difference (Emerging − Traditional)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Q2: Permutation Distribution')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_sensitivity(lor_sens, memory_sens, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].plot(lor_sens['lor_threshold'], lor_sens['cross_regional'] * 100,
                 'o-', color=COLORS['primary'], lw=2.5, ms=10, mfc='white', mew=2)
    axes[0].set_xlabel('LOR Threshold')
    axes[0].set_ylabel('Cross-Regional (%)')
    axes[0].set_title('Sensitivity: LOR Threshold')
    
    axes[1].plot(memory_sens['memory_window'], memory_sens['cross_regional'] * 100,
                 'o-', color=COLORS['secondary'], lw=2.5, ms=10, mfc='white', mew=2)
    axes[1].set_xlabel('Memory Window (years)')
    axes[1].set_ylabel('Cross-Regional (%)')
    axes[1].set_title('Sensitivity: Memory Window')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def main():
    filepath = 'Diplometrics_Diplomatic-Representation_1960-2022_20230831.xlsx'
    years = list(range(2013, 2023))
    output = []
    
    def log(text):
        output.append(text)
    
    log("VALIDATION & ROBUSTNESS")
    log("=" * 60)
    
    df = load_data(filepath)
    G = build_network(df, cumulative=True, start_year=2013, end_year=2022)
    
    yearly_data = []
    for year in years:
        G_year = build_network(df, year)
        if G_year.number_of_edges() > 0:
            yearly_data.append({
                'year': year,
                'cross_regional_fraction': get_cross_regional_fraction(G_year)
            })
    
    log("\nQ1: TREND VALIDATION")
    log("-" * 40)
    trend = validate_q1_trend(yearly_data)
    log(f"Slope: {trend['slope_pct_per_year']:.3f}% per year")
    log(f"R²: {trend['r_squared']:.3f}")
    log(f"p-value: {trend['p_value']:.4f}")
    log(f"Kendall tau: {trend['kendall_tau']:.3f} (p={trend['kendall_p']:.4f})")
    log(f"Direction: {trend['direction']}")
    
    period = validate_q1_period_comparison(yearly_data)
    log(f"\nEarly vs Late comparison:")
    log(f"Early mean: {period['early_mean']*100:.1f}%")
    log(f"Late mean: {period['late_mean']*100:.1f}%")
    log(f"Difference: {period['difference']*100:.1f} pp")
    log(f"t-test p: {period['t_p']:.4f}")
    log(f"Mann-Whitney p: {period['mannwhitney_p']:.4f}")
    log(f"Cohen's d: {period['cohens_d']:.2f} ({period['effect_size']})")
    
    log("\nQ2: EFFECT SIZE")
    log("-" * 40)
    effect = validate_q2_effect_size(G)
    log(f"Emerging mean: {effect['emerging_mean']:.1f} ties")
    log(f"Traditional mean: {effect['traditional_mean']:.1f} ties")
    log(f"Cohen's d: {effect['cohens_d']:.2f} ({effect['effect_size']})")
    
    log("\nQ3: BROKERAGE COMPARISON")
    log("-" * 40)
    brokerage = validate_q3_brokerage(G)
    log(f"Emerging mean BC: {brokerage['emerging_mean_bc']:.4f}")
    log(f"Traditional mean BC: {brokerage['traditional_mean_bc']:.4f}")
    log(f"Difference: {brokerage['difference']:.4f}")
    log(f"Mann-Whitney p: {brokerage['mannwhitney_p']:.4f}")
    log(f"Permutation p: {brokerage['permutation_p']:.4f}")
    
    log("\nSENSITIVITY: LOR THRESHOLD")
    log("-" * 40)
    lor_sens = sensitivity_lor_threshold(df)
    log(f"{'Threshold':<12} {'Nodes':<8} {'Edges':<8} {'Cross%':<10}")
    for _, row in lor_sens.iterrows():
        log(f"{row['lor_threshold']:<12} {int(row['nodes']):<8} {int(row['edges']):<8} {row['cross_regional']*100:<10.1f}")
    
    log("\nSENSITIVITY: MEMORY WINDOW")
    log("-" * 40)
    memory_sens = sensitivity_memory_window(df)
    log(f"{'Window':<12} {'Nodes':<8} {'Edges':<8} {'Cross%':<10}")
    for _, row in memory_sens.iterrows():
        log(f"{int(row['memory_window']):<12} {int(row['nodes']):<8} {int(row['edges']):<8} {row['cross_regional']*100:<10.1f}")
    
    with open('validation_results.txt', 'w') as f:
        f.write('\n'.join(output))
    
    # Figures
    em_ties = [G.out_degree(n) for n in G.nodes() if n in EMERGING_POWERS]
    tr_ties = [G.out_degree(n) for n in G.nodes() if n in TRADITIONAL_POWERS]
    observed_diff = np.mean(em_ties) - np.mean(tr_ties)
    pooled = em_ties + tr_ties
    perm_dist = []
    for _ in range(10000):
        random.shuffle(pooled)
        perm_dist.append(np.mean(pooled[:len(em_ties)]) - np.mean(pooled[len(em_ties):]))
    
    plot_validation(yearly_data, perm_dist, observed_diff, 'fig_validation.png')
    plot_sensitivity(lor_sens, memory_sens, 'fig_sensitivity.png')
    
    lor_sens.to_csv('sensitivity_lor.csv', index=False)
    memory_sens.to_csv('sensitivity_memory.csv', index=False)
    
    print("Done. Results in validation_results.txt")


if __name__ == "__main__":
    main()