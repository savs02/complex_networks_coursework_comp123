"""
Diplomatic Network Analysis: New Ties 2013-2022
"""

import pandas as pd
import numpy as np
import networkx as nx
from scipy import stats
import random
import warnings
warnings.filterwarnings('ignore')

from plots import (
    plot_degree_distributions, plot_temporal_analysis, plot_mixing_matrices,
    plot_q2_comparison, plot_q3_brokerage, plot_communities, plot_rich_club,
    plot_yearly_snapshots, plot_robustness, plot_network
)


# =============================================================================
# CONFIGURATION
# =============================================================================

EMERGING_POWERS = [
    'Brazil', 'Russia', 'India', 'China', 'South Africa',
    'United Arab Emirates', 'Qatar', 'Saudi Arabia', 'Kuwait', 'Bahrain', 'Oman',
    'Turkey', 'Indonesia', 'Mexico', 'Nigeria', 'Egypt'
]

TRADITIONAL_POWERS = [
    'United States', 'United Kingdom', 'France', 'Germany', 'Italy',
    'Canada', 'Japan', 'Australia', 'Netherlands', 'Belgium', 'Spain'
]


# =============================================================================
# DATA LOADING
# =============================================================================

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


# =============================================================================
# NETWORK CONSTRUCTION
# =============================================================================

def get_edges_for_year(df, year):
    data = df[(df['year'] == year) & (df['lor'] > 0)]
    return set(zip(data['sender'], data['receiver']))


def get_edge_attributes(df, year):
    data = df[(df['year'] == year) & (df['lor'] > 0)]
    weights = {}
    sender_regions = {}
    receiver_regions = {}
    for _, row in data.iterrows():
        weights[(row['sender'], row['receiver'])] = row['lor']
        sender_regions[row['sender']] = row['sender_region']
        receiver_regions[row['receiver']] = row['receiver_region']
    return weights, sender_regions, receiver_regions


def identify_new_ties(df, year, memory=1):
    current = get_edges_for_year(df, year)
    previous = set()
    for y in range(year - memory, year):
        if y >= df['year'].min():
            previous.update(get_edges_for_year(df, y))
    return current - previous


def build_network(df, year=None, memory=1, cumulative=False, start_year=None, end_year=None):
    G = nx.DiGraph()
    
    if cumulative:
        for y in range(start_year, end_year + 1):
            new_ties = identify_new_ties(df, y, memory)
            weights, s_reg, r_reg = get_edge_attributes(df, y)
            for sender, receiver in new_ties:
                if not G.has_edge(sender, receiver):
                    G.add_edge(sender, receiver, weight=weights.get((sender, receiver), 1), year_formed=y)
        _, s_reg, r_reg = get_edge_attributes(df, end_year)
    else:
        new_ties = identify_new_ties(df, year, memory)
        weights, s_reg, r_reg = get_edge_attributes(df, year)
        for sender, receiver in new_ties:
            G.add_edge(sender, receiver, weight=weights.get((sender, receiver), 1))
    
    all_regions = {**s_reg, **r_reg}
    for node in G.nodes():
        G.nodes[node]['region'] = all_regions.get(node, 'Unknown')
        if node in EMERGING_POWERS:
            G.nodes[node]['power_type'] = 'Emerging'
        elif node in TRADITIONAL_POWERS:
            G.nodes[node]['power_type'] = 'Traditional'
        else:
            G.nodes[node]['power_type'] = 'Other'
    
    return G


# =============================================================================
# METRICS
# =============================================================================

def get_basic_metrics(G):
    metrics = {
        'nodes': G.number_of_nodes(),
        'edges': G.number_of_edges(),
        'density': nx.density(G) if G.number_of_nodes() > 1 else 0
    }
    
    if G.number_of_nodes() == 0:
        return metrics
    
    in_degs = list(dict(G.in_degree()).values())
    out_degs = list(dict(G.out_degree()).values())
    
    metrics['in_degree_min'] = min(in_degs)
    metrics['in_degree_max'] = max(in_degs)
    metrics['out_degree_min'] = min(out_degs)
    metrics['out_degree_max'] = max(out_degs)
    metrics['reciprocity'] = nx.reciprocity(G) if G.number_of_edges() > 0 else 0
    metrics['is_weakly_connected'] = nx.is_weakly_connected(G)
    
    G_undir = G.to_undirected()
    if nx.is_connected(G_undir) and G_undir.number_of_nodes() > 1:
        metrics['avg_path_length'] = nx.average_shortest_path_length(G_undir)
        metrics['diameter'] = nx.diameter(G_undir)
    else:
        largest_cc = max(nx.connected_components(G_undir), key=len)
        subG = G_undir.subgraph(largest_cc).copy()
        metrics['avg_path_length'] = nx.average_shortest_path_length(subG) if len(largest_cc) > 1 else 0
        metrics['diameter'] = nx.diameter(subG) if len(largest_cc) > 1 else 0
    
    metrics['avg_clustering'] = nx.average_clustering(G_undir)
    
    try:
        metrics['degree_assortativity'] = nx.degree_assortativity_coefficient(G)
    except:
        metrics['degree_assortativity'] = np.nan
    
    try:
        metrics['region_assortativity'] = nx.attribute_assortativity_coefficient(G, 'region')
    except:
        metrics['region_assortativity'] = np.nan
    
    return metrics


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


def get_group_ties(G):
    em_ties = [G.out_degree(n) for n in G.nodes() if n in EMERGING_POWERS]
    tr_ties = [G.out_degree(n) for n in G.nodes() if n in TRADITIONAL_POWERS]
    return em_ties, tr_ties


# =============================================================================
# Q1: NULL MODEL
# =============================================================================

def run_null_model(G, n_iterations=100):
    if G.number_of_edges() < 10:
        return None
    
    observed = get_cross_regional_fraction(G)
    null_fracs = []
    
    for _ in range(n_iterations):
        G_null = G.copy()
        try:
            nx.directed_edge_swap(G_null, nswap=G.number_of_edges() * 3, max_tries=G.number_of_edges() * 30)
        except:
            pass
        for node in G_null.nodes():
            G_null.nodes[node]['region'] = G.nodes[node].get('region')
        null_fracs.append(get_cross_regional_fraction(G_null))
    
    null_mean = np.mean(null_fracs)
    null_std = np.std(null_fracs)
    z_score = (observed - null_mean) / null_std if null_std > 0 else 0
    
    return {
        'observed': observed,
        'null_mean': null_mean,
        'null_std': null_std,
        'z_score': z_score,
        'null_upper': null_mean + 2 * null_std,
        'null_lower': null_mean - 2 * null_std
    }


# =============================================================================
# Q2: PERMUTATION TEST
# =============================================================================

def run_permutation_test(G, n_permutations=10000):
    em_ties, tr_ties = get_group_ties(G)
    
    if not em_ties or not tr_ties:
        return None
    
    observed_diff = np.mean(em_ties) - np.mean(tr_ties)
    pooled = em_ties + tr_ties
    n_em = len(em_ties)
    
    perm_diffs = []
    for _ in range(n_permutations):
        random.shuffle(pooled)
        perm_diffs.append(np.mean(pooled[:n_em]) - np.mean(pooled[n_em:]))
    
    p_value = np.mean([abs(d) >= abs(observed_diff) for d in perm_diffs])
    _, mw_p = stats.mannwhitneyu(em_ties, tr_ties, alternative='two-sided')
    
    return {
        'emerging_mean': np.mean(em_ties),
        'emerging_std': np.std(em_ties),
        'emerging_n': len(em_ties),
        'traditional_mean': np.mean(tr_ties),
        'traditional_std': np.std(tr_ties),
        'traditional_n': len(tr_ties),
        'observed_diff': observed_diff,
        'permutation_p': p_value,
        'mannwhitney_p': mw_p,
        'perm_dist': perm_diffs
    }


# =============================================================================
# Q3: BROKERAGE
# =============================================================================

def get_top_brokers(G, top_n=15):
    bc = nx.betweenness_centrality(G, normalized=True)
    sorted_bc = sorted(bc.items(), key=lambda x: x[1], reverse=True)
    return sorted_bc[:top_n], bc


# =============================================================================
# COMMUNITY DETECTION (Louvain)
# =============================================================================

def detect_communities(G):
    G_undir = G.to_undirected()
    
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G_undir)
    except ImportError:
        communities = list(nx.community.greedy_modularity_communities(G_undir))
        partition = {}
        for i, comm in enumerate(communities):
            for node in comm:
                partition[node] = i
    
    communities_list = [
        {n for n, c in partition.items() if c == i}
        for i in set(partition.values())
    ]
    modularity = nx.community.modularity(G_undir, communities_list)
    
    return partition, modularity, len(communities_list)


# =============================================================================
# YEARLY ANALYSIS
# =============================================================================

def analyse_yearly(df, years, memory=1):
    results = []
    
    for year in years:
        G = build_network(df, year, memory=memory)
        if G.number_of_edges() == 0:
            continue
        
        metrics = get_basic_metrics(G)
        metrics['year'] = year
        metrics['cross_regional_fraction'] = get_cross_regional_fraction(G)
        
        em_ties, tr_ties = get_group_ties(G)
        metrics['emerging_total_ties'] = sum(em_ties)
        metrics['traditional_total_ties'] = sum(tr_ties)
        
        bc = nx.betweenness_centrality(G, normalized=True)
        top10 = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:10]
        metrics['emerging_in_top10_brokers'] = sum(1 for n, _ in top10 if n in EMERGING_POWERS)
        metrics['traditional_in_top10_brokers'] = sum(1 for n, _ in top10 if n in TRADITIONAL_POWERS)
        
        results.append(metrics)
    
    return results


def run_null_model_yearly(df, years, memory=1, n_iterations=100):
    results = []
    for year in years:
        G = build_network(df, year, memory=memory)
        null_result = run_null_model(G, n_iterations)
        if null_result:
            null_result['year'] = year
            results.append(null_result)
        else:
            results.append({'year': year, 'observed': np.nan, 'null_mean': np.nan, 'z_score': np.nan})
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    filepath = 'Diplometrics_Diplomatic-Representation_1960-2022_20230831.xlsx'
    years = list(range(2013, 2023))
    output = []
    
    def log(text):
        output.append(text)
    
    log("DIPLOMATIC NETWORK ANALYSIS")
    log("=" * 60)
    
    df = load_data(filepath)
    G = build_network(df, cumulative=True, start_year=2013, end_year=2022)
    metrics = get_basic_metrics(G)
    
    log("\nNETWORK PROPERTIES")
    log("-" * 40)
    log(f"Nodes: {metrics['nodes']}")
    log(f"Edges: {metrics['edges']}")
    log(f"Density: {metrics['density']:.4f}")
    log(f"In-degree range: {metrics['in_degree_min']}–{metrics['in_degree_max']}")
    log(f"Out-degree range: {metrics['out_degree_min']}–{metrics['out_degree_max']}")
    log(f"Weakly connected: {metrics['is_weakly_connected']}")
    log(f"Avg path length: {metrics['avg_path_length']:.2f}")
    log(f"Diameter: {metrics['diameter']}")
    log(f"Avg clustering: {metrics['avg_clustering']:.2f}")
    log(f"Reciprocity: {metrics['reciprocity']:.2f}")
    log(f"Degree assortativity: {metrics['degree_assortativity']:.2f}")
    log(f"Region assortativity: {metrics['region_assortativity']:.2f}")
    log(f"Cross-regional fraction: {get_cross_regional_fraction(G)*100:.1f}%")
    
    yearly_results = analyse_yearly(df, years)
    yearly_df = pd.DataFrame(yearly_results)
    null_results = run_null_model_yearly(df, years)
    
    log("\nYEARLY METRICS")
    log("-" * 40)
    log(f"{'Year':<6} {'Edges':<8} {'Cross%':<10} {'Em Ties':<10} {'Tr Ties':<10}")
    for _, row in yearly_df.iterrows():
        log(f"{int(row['year']):<6} {int(row['edges']):<8} {row['cross_regional_fraction']*100:<10.1f} {int(row['emerging_total_ties']):<10} {int(row['traditional_total_ties']):<10}")
    
    early_cross = np.mean([r['cross_regional_fraction'] for r in yearly_results[:4]])
    late_cross = np.mean([r['cross_regional_fraction'] for r in yearly_results[-4:]])
    
    log("\nQ1: CROSS-REGIONAL BRIDGING")
    log("-" * 40)
    log(f"Early period (2013–2016): {early_cross*100:.1f}%")
    log(f"Late period (2019–2022): {late_cross*100:.1f}%")
    log(f"Change: {(late_cross-early_cross)*100:+.1f} percentage points")
    log(f"Finding: {'Re-regionalisation' if late_cross < early_cross else 'Globalisation'}")
    
    perm_results = run_permutation_test(G)
    
    log("\nQ2: EMERGING VS TRADITIONAL POWERS")
    log("-" * 40)
    log(f"Emerging: {perm_results['emerging_mean']:.1f} ties/country (n={perm_results['emerging_n']})")
    log(f"Traditional: {perm_results['traditional_mean']:.1f} ties/country (n={perm_results['traditional_n']})")
    log(f"Difference: {perm_results['observed_diff']:.1f}")
    log(f"Permutation p-value: {perm_results['permutation_p']:.4f}")
    log(f"Mann-Whitney p-value: {perm_results['mannwhitney_p']:.4f}")
    log(f"Finding: {'Significant' if perm_results['permutation_p'] < 0.05 else 'Not significant'}")
    
    top_brokers, bc = get_top_brokers(G)
    em_in_top10 = sum(1 for c, _ in top_brokers[:10] if c in EMERGING_POWERS)
    tr_in_top10 = sum(1 for c, _ in top_brokers[:10] if c in TRADITIONAL_POWERS)
    
    log("\nQ3: BROKERAGE")
    log("-" * 40)
    log(f"Top 10 composition: {em_in_top10} emerging, {tr_in_top10} traditional, {10-em_in_top10-tr_in_top10} other")
    log(f"Top 15 brokers:")
    for i, (country, bc_val) in enumerate(top_brokers, 1):
        ptype = 'Emerging' if country in EMERGING_POWERS else 'Traditional' if country in TRADITIONAL_POWERS else 'Other'
        log(f"  {i:>2}. {country:<25} {bc_val:.4f} ({ptype})")
    
    partition, modularity, n_communities = detect_communities(G)
    
    log("\nCOMMUNITY DETECTION")
    log("-" * 40)
    log(f"Algorithm: Louvain")
    log(f"Communities: {n_communities}")
    log(f"Modularity: {modularity:.3f}")
    
    with open('results.txt', 'w') as f:
        f.write('\n'.join(output))
    
    # Figures
    plot_degree_distributions(G, 'fig01_degree_distributions.png', EMERGING_POWERS, TRADITIONAL_POWERS)
    plot_temporal_analysis(yearly_df, null_results, 'fig02_temporal_analysis.png', EMERGING_POWERS, TRADITIONAL_POWERS)
    
    G_early = build_network(df, cumulative=True, start_year=2013, end_year=2015)
    G_late = build_network(df, cumulative=True, start_year=2020, end_year=2022)
    plot_mixing_matrices(G_early, G_late, 'fig03_mixing_matrices.png')
    
    plot_q2_comparison(G, perm_results, 'fig04_q2_comparison.png', EMERGING_POWERS, TRADITIONAL_POWERS)
    plot_q3_brokerage(G, 'fig05_q3_brokerage.png', EMERGING_POWERS, TRADITIONAL_POWERS)
    plot_communities(G, partition, modularity, 'fig06_communities.png')
    plot_rich_club(G, 'fig07_rich_club.png')
    
    yearly_networks = {year: build_network(df, year) for year in [2013, 2017, 2022]}
    plot_yearly_snapshots(yearly_networks, [2013, 2017, 2022], 'fig08_yearly_snapshots.png')
    
    robustness_data = {}
    for k in [1, 2, 3]:
        fracs = []
        for year in years:
            G_k = build_network(df, year, memory=k)
            fracs.append(get_cross_regional_fraction(G_k) * 100 if G_k.number_of_edges() > 0 else np.nan)
        robustness_data[k] = {'years': years, 'fracs': fracs}
    plot_robustness(robustness_data, 'fig09_robustness.png')
    
    plot_network(G, 'fig10_network.png')
    
    # Export
    nx.write_gexf(G, 'network_2013_2022.gexf')
    pd.DataFrame([metrics]).to_csv('cumulative_metrics.csv', index=False)
    yearly_df.to_csv('yearly_metrics.csv', index=False)
    pd.DataFrame(null_results).to_csv('null_model_results.csv', index=False)
    
    print("Done. Results in results.txt")


if __name__ == "__main__":
    main()