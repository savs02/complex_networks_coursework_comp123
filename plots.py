"""
Plotting functions for diplomatic network analysis
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


REGION_COLORS = {
    'Europe': '#3498DB',
    'Asia': '#E74C3C',
    'Africa': '#27AE60',
    'Americas': '#9B59B6',
    'Oceania': '#F39C12',
    'Unknown': '#95A5A6'
}

COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C',
    'accent': '#3498DB',
    'emerging': '#E74C3C',
    'traditional': '#3498DB',
    'other': '#95A5A6',
    'highlight': '#F39C12',
}

plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'figure.facecolor': 'white',
    'savefig.bbox': 'tight',
})


def plot_degree_distributions(G, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    in_degs = list(dict(G.in_degree()).values())
    out_degs = list(dict(G.out_degree()).values())
    total_degs = [G.in_degree(n) + G.out_degree(n) for n in G.nodes()]
    
    axes[0, 0].hist(in_degs, bins=25, color=COLORS['accent'], edgecolor='white', alpha=0.85)
    axes[0, 0].axvline(np.mean(in_degs), color=COLORS['secondary'], linestyle='--', lw=2, label=f'Mean = {np.mean(in_degs):.1f}')
    axes[0, 0].set_xlabel('In-Degree')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title(f'In-Degree Distribution (range: {min(in_degs)}–{max(in_degs)})')
    axes[0, 0].legend()
    
    axes[0, 1].hist(out_degs, bins=25, color=COLORS['emerging'], edgecolor='white', alpha=0.85)
    axes[0, 1].axvline(np.mean(out_degs), color=COLORS['secondary'], linestyle='--', lw=2, label=f'Mean = {np.mean(out_degs):.1f}')
    axes[0, 1].set_xlabel('Out-Degree')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title(f'Out-Degree Distribution (range: {min(out_degs)}–{max(out_degs)})')
    axes[0, 1].legend()
    
    axes[1, 0].hist(total_degs, bins=25, color='#9B59B6', edgecolor='white', alpha=0.85)
    axes[1, 0].set_xlabel('Total Degree')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Total Degree Distribution')
    
    deg_counts = {}
    for d in total_degs:
        deg_counts[d] = deg_counts.get(d, 0) + 1
    x = np.array(sorted([k for k in deg_counts.keys() if k > 0]))
    y = np.array([deg_counts[k] for k in x])
    axes[1, 1].scatter(x, y, s=60, c=COLORS['accent'], alpha=0.7, edgecolors='white')
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_xlabel('Degree (log)')
    axes[1, 1].set_ylabel('Frequency (log)')
    axes[1, 1].set_title('Log-Log Plot')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_temporal_analysis(yearly_df, null_results, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    years = yearly_df['year'].values
    
    observed = yearly_df['cross_regional_fraction'].values * 100
    null_means = [r['null_mean'] * 100 if not np.isnan(r.get('null_mean', np.nan)) else np.nan for r in null_results]
    null_upper = [r.get('null_upper', np.nan) * 100 if r.get('null_upper') else np.nan for r in null_results]
    null_lower = [r.get('null_lower', np.nan) * 100 if r.get('null_lower') else np.nan for r in null_results]
    
    axes[0, 0].fill_between(years, null_lower, null_upper, alpha=0.25, color=COLORS['other'], label='Null ±2σ')
    axes[0, 0].plot(years, null_means, '--', color=COLORS['other'], lw=2)
    axes[0, 0].plot(years, observed, 'o-', color=COLORS['primary'], lw=2.5, ms=10, mfc='white', mew=2, label='Observed')
    axes[0, 0].set_xlabel('Year')
    axes[0, 0].set_ylabel('Cross-Regional Ties (%)')
    axes[0, 0].set_title('Q1: Cross-Regional Bridging vs Null Model')
    axes[0, 0].legend()
    
    assort = yearly_df['region_assortativity'].values
    axes[0, 1].plot(years, assort, 'o-', color='#9B59B6', lw=2.5, ms=10, mfc='white', mew=2)
    axes[0, 1].axhline(0, color='gray', ls='--', lw=1.5)
    axes[0, 1].set_xlabel('Year')
    axes[0, 1].set_ylabel('Region Assortativity')
    axes[0, 1].set_title('Regional Mixing Pattern')
    
    em_ties = yearly_df['emerging_total_ties'].values
    tr_ties = yearly_df['traditional_total_ties'].values
    axes[1, 0].plot(years, em_ties, 'o-', color=COLORS['emerging'], lw=2.5, ms=10, label='Emerging')
    axes[1, 0].plot(years, tr_ties, 's-', color=COLORS['traditional'], lw=2.5, ms=10, label='Traditional')
    axes[1, 0].set_xlabel('Year')
    axes[1, 0].set_ylabel('Total New Ties')
    axes[1, 0].set_title('Q2: Emerging vs Traditional Powers')
    axes[1, 0].legend()
    
    em_brokers = yearly_df['emerging_in_top10_brokers'].values
    tr_brokers = yearly_df['traditional_in_top10_brokers'].values
    axes[1, 1].bar(years - 0.2, em_brokers, 0.4, color=COLORS['emerging'], label='Emerging')
    axes[1, 1].bar(years + 0.2, tr_brokers, 0.4, color=COLORS['traditional'], label='Traditional')
    axes[1, 1].set_xlabel('Year')
    axes[1, 1].set_ylabel('Count in Top 10 Brokers')
    axes[1, 1].set_title('Q3: Brokerage Over Time')
    axes[1, 1].legend()
    axes[1, 1].set_xticks(years)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_mixing_matrices(G_early, G_late, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    regions = ['Europe', 'Asia', 'Africa', 'Americas', 'Oceania']
    
    for ax, G, title in [(axes[0], G_early, 'Early (2013–2015)'), (axes[1], G_late, 'Late (2020–2022)')]:
        mix = np.zeros((5, 5))
        for u, v in G.edges():
            ur, vr = G.nodes[u].get('region'), G.nodes[v].get('region')
            if ur in regions and vr in regions:
                mix[regions.index(ur), regions.index(vr)] += 1
        
        row_sums = mix.sum(axis=1, keepdims=True)
        mix_norm = np.divide(mix, row_sums, where=row_sums != 0)
        
        im = ax.imshow(mix_norm, cmap='Blues', vmin=0, vmax=0.5)
        for i in range(5):
            for j in range(5):
                color = 'white' if mix_norm[i, j] > 0.3 else 'black'
                ax.text(j, i, f'{mix_norm[i, j]:.2f}', ha='center', va='center', fontsize=10, color=color)
        
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(regions, rotation=45, ha='right')
        ax.set_yticklabels(regions)
        ax.set_xlabel('Destination')
        ax.set_ylabel('Sender')
        ax.set_title(title)
    
    fig.colorbar(im, ax=axes, shrink=0.8)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_q2_comparison(G, perm_results, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    em_ties = [G.out_degree(n) for n in G.nodes() if n in emerging_powers]
    tr_ties = [G.out_degree(n) for n in G.nodes() if n in traditional_powers]
    
    bp = axes[0].boxplot([em_ties, tr_ties], labels=['Emerging', 'Traditional'], patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(COLORS['emerging'])
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor(COLORS['traditional'])
    bp['boxes'][1].set_alpha(0.6)
    axes[0].set_ylabel('New Ties Created')
    axes[0].set_title('Distribution by Group')
    
    axes[1].hist(perm_results['perm_dist'], bins=50, color=COLORS['other'], edgecolor='white', alpha=0.7)
    axes[1].axvline(perm_results['observed_diff'], color=COLORS['secondary'], lw=3, label=f"Observed = {perm_results['observed_diff']:.1f}")
    axes[1].axvline(0, color='black', ls='--', lw=1.5)
    axes[1].set_xlabel('Difference (Emerging − Traditional)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f"Permutation Test (p = {perm_results['permutation_p']:.4f})")
    axes[1].legend()
    
    em_data = [(n, G.out_degree(n)) for n in G.nodes() if n in emerging_powers]
    tr_data = [(n, G.out_degree(n)) for n in G.nodes() if n in traditional_powers]
    all_data = sorted(em_data + tr_data, key=lambda x: x[1], reverse=True)[:15]
    names = [c[0] for c in all_data]
    vals = [c[1] for c in all_data]
    colors = [COLORS['emerging'] if n in emerging_powers else COLORS['traditional'] for n in names]
    
    axes[2].barh(range(len(names)), vals, color=colors)
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(names)
    axes[2].invert_yaxis()
    axes[2].set_xlabel('New Ties')
    axes[2].set_title('Top 15 Countries')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_q3_brokerage(G, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    bc = nx.betweenness_centrality(G, normalized=True)
    
    em_bc = [bc[n] for n in G.nodes() if n in emerging_powers]
    tr_bc = [bc[n] for n in G.nodes() if n in traditional_powers]
    
    bp = axes[0].boxplot([em_bc, tr_bc], labels=['Emerging', 'Traditional'], patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(COLORS['emerging'])
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor(COLORS['traditional'])
    bp['boxes'][1].set_alpha(0.6)
    axes[0].set_ylabel('Betweenness Centrality')
    axes[0].set_title('Brokerage by Group')
    
    top15 = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [t[0] for t in top15]
    vals = [t[1] for t in top15]
    colors = [COLORS['emerging'] if n in emerging_powers else COLORS['traditional'] if n in traditional_powers else COLORS['other'] for n in names]
    
    axes[1].barh(range(len(names)), vals, color=colors)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Betweenness Centrality')
    axes[1].set_title('Top 15 Brokers')
    
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['emerging'], label='Emerging'),
        mpatches.Patch(facecolor=COLORS['traditional'], label='Traditional'),
        mpatches.Patch(facecolor=COLORS['other'], label='Other')
    ]
    axes[1].legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_communities(G, partition, modularity, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    comm_sizes = {}
    for node, comm in partition.items():
        comm_sizes[comm] = comm_sizes.get(comm, 0) + 1
    sizes = sorted(comm_sizes.values(), reverse=True)
    
    axes[0].bar(range(1, len(sizes) + 1), sizes, color=COLORS['accent'], edgecolor='white')
    axes[0].set_xlabel('Community Rank')
    axes[0].set_ylabel('Number of Countries')
    axes[0].set_title(f'Community Sizes (Modularity = {modularity:.3f})')
    
    regions = ['Europe', 'Asia', 'Africa', 'Americas', 'Oceania']
    comm_ids = sorted(set(partition.values()), key=lambda c: -comm_sizes.get(c, 0))[:6]
    
    comm_reg = {c: {r: 0 for r in regions} for c in comm_ids}
    for node, comm in partition.items():
        if comm in comm_ids:
            reg = G.nodes[node].get('region', 'Unknown')
            if reg in regions:
                comm_reg[comm][reg] += 1
    
    bottoms = np.zeros(len(comm_ids))
    for reg in regions:
        vals = [comm_reg[c][reg] for c in comm_ids]
        axes[1].bar(range(1, len(comm_ids) + 1), vals, bottom=bottoms, label=reg, color=REGION_COLORS[reg])
        bottoms += vals
    
    axes[1].set_xlabel('Community')
    axes[1].set_ylabel('Countries')
    axes[1].set_title('Regional Composition')
    axes[1].legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_rich_club(G, filepath):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    G_undir = G.to_undirected()
    try:
        rc = nx.rich_club_coefficient(G_undir, normalized=False)
        if rc:
            k_vals = sorted(rc.keys())
            rc_vals = [rc[k] for k in k_vals]
            ax.plot(k_vals, rc_vals, 'o-', color=COLORS['accent'], lw=2.5, ms=8, mfc='white', mew=2)
            ax.axhline(1, color=COLORS['secondary'], ls='--', lw=2, label='Random baseline')
            ax.set_xlabel('Degree (k)')
            ax.set_ylabel('Rich-Club Coefficient φ(k)')
            ax.set_title('Rich-Club Analysis')
            ax.legend()
    except:
        pass
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_yearly_snapshots(networks, years_to_plot, filepath):
    n = len(years_to_plot)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]
    
    for ax, year in zip(axes, years_to_plot):
        G = networks[year]
        if G.number_of_nodes() == 0:
            continue
        
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
        node_colors = [REGION_COLORS.get(G.nodes[n].get('region', 'Unknown'), '#999') for n in G.nodes()]
        degs = dict(G.out_degree())
        max_d = max(degs.values()) if degs and max(degs.values()) > 0 else 1
        node_sizes = [150 * (degs[n] / max_d) + 30 for n in G.nodes()]
        
        nx.draw_networkx_edges(G, pos, alpha=0.15, edge_color=COLORS['other'], arrows=True, arrowsize=6, ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.85, ax=ax)
        
        ax.set_title(f'{year}\n{G.number_of_edges()} ties, {G.number_of_nodes()} countries')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_robustness(robustness_data, filepath):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for k, data in robustness_data.items():
        marker = 'o' if k == 1 else 's' if k == 2 else '^'
        color = COLORS['primary'] if k == 1 else COLORS['secondary'] if k == 2 else COLORS['highlight']
        ax.plot(data['years'], data['fracs'], f'{marker}-', color=color, lw=2, ms=8, mfc='white', mew=2, label=f'k={k}')
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Cross-Regional Ties (%)')
    ax.set_title('Robustness: Memory Window')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_network(G, filepath):
    try:
        import igraph as ig
        
        nodes = list(G.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()]
        
        G_ig = ig.Graph(directed=True)
        G_ig.add_vertices(len(nodes))
        G_ig.add_edges(edges)
        G_ig.vs['name'] = nodes
        G_ig.vs['region'] = [G.nodes[n].get('region', 'Unknown') for n in nodes]
        
        fig, ax = plt.subplots(figsize=(14, 12))
        layout = G_ig.layout_fruchterman_reingold(niter=500)
        vertex_colors = [REGION_COLORS.get(G_ig.vs[i]['region'], '#999') for i in range(G_ig.vcount())]
        out_degrees = G_ig.degree(mode='out')
        max_deg = max(out_degrees) if max(out_degrees) > 0 else 1
        vertex_sizes = [15 + 35 * (d / max_deg) for d in out_degrees]
        
        ig.plot(G_ig, target=ax, layout=layout, vertex_color=vertex_colors, vertex_size=vertex_sizes,
                vertex_frame_width=0.5, edge_arrow_size=0.5, edge_color='#cccccc', edge_width=0.3)
        
        ax.set_title('New Diplomatic Ties Network (2013–2022)')
        ax.axis('off')
        
        legend_elements = [mpatches.Patch(facecolor=c, label=r) for r, c in REGION_COLORS.items() if r != 'Unknown']
        ax.legend(handles=legend_elements, loc='upper left', title='Region')
        
        plt.savefig(filepath)
        plt.close()
    except:
        fig, ax = plt.subplots(figsize=(14, 12))
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
        node_colors = [REGION_COLORS.get(G.nodes[n].get('region', 'Unknown'), '#999') for n in G.nodes()]
        nx.draw(G, pos, ax=ax, node_color=node_colors, node_size=50, edge_color='#ccc', alpha=0.7, arrows=False)
        ax.set_title('New Diplomatic Ties Network (2013–2022)')
        plt.savefig(filepath)
        plt.close()