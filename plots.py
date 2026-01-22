"""
Plotting functions for diplomatic network analysis
Updated with larger fonts to match 11-12pt body text requirement
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.axes_grid1 import make_axes_locatable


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
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 14,               
    'axes.titlesize': 16,           
    'axes.titleweight': 'bold',
    'axes.labelsize': 14,     
    'xtick.labelsize': 12,   
    'ytick.labelsize': 12,
    'legend.fontsize': 12,   
    'legend.title_fontsize': 13,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'figure.facecolor': 'white',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})


def plot_degree_distributions(G, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    in_degs = list(dict(G.in_degree()).values())
    out_degs = list(dict(G.out_degree()).values())
    total_degs = [G.in_degree(n) + G.out_degree(n) for n in G.nodes()]
    
    # Top left: In-degree
    axes[0, 0].hist(in_degs, bins=25, color=COLORS['accent'], edgecolor='white', alpha=0.85)
    axes[0, 0].axvline(np.mean(in_degs), color=COLORS['secondary'], linestyle='--', lw=2.5, 
                       label=f'Mean = {np.mean(in_degs):.1f}')
    axes[0, 0].set_xlabel('In-Degree')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title(f'In-Degree Distribution (range: {min(in_degs)}–{max(in_degs)})')
    axes[0, 0].legend(fontsize=12)
    
    # Top right: Out-degree
    axes[0, 1].hist(out_degs, bins=25, color=COLORS['emerging'], edgecolor='white', alpha=0.85)
    axes[0, 1].axvline(np.mean(out_degs), color=COLORS['secondary'], linestyle='--', lw=2.5, 
                       label=f'Mean = {np.mean(out_degs):.1f}')
    axes[0, 1].set_xlabel('Out-Degree')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title(f'Out-Degree Distribution (range: {min(out_degs)}–{max(out_degs)})')
    axes[0, 1].legend(fontsize=12)
    
    # Bottom left: Total degree
    axes[1, 0].hist(total_degs, bins=25, color='#9B59B6', edgecolor='white', alpha=0.85)
    axes[1, 0].axvline(np.mean(total_degs), color=COLORS['secondary'], linestyle='--', lw=2.5,
                       label=f'Mean = {np.mean(total_degs):.1f}')
    axes[1, 0].set_xlabel('Total Degree')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Total Degree Distribution')
    axes[1, 0].legend(fontsize=12)
    
    # Bottom right: Log-log plot
    deg_counts = {}
    for d in total_degs:
        deg_counts[d] = deg_counts.get(d, 0) + 1
    x = np.array(sorted([k for k in deg_counts.keys() if k > 0]))
    y = np.array([deg_counts[k] for k in x])
    axes[1, 1].scatter(x, y, s=80, c=COLORS['accent'], alpha=0.7, edgecolors='white', linewidth=1)
    axes[1, 1].set_xscale('log')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_xlabel('Degree (log)')
    axes[1, 1].set_ylabel('Frequency (log)')
    axes[1, 1].set_title('Log-Log Plot')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_temporal_analysis(yearly_df, null_results, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    years = yearly_df['year'].values
    
    observed = yearly_df['cross_regional_fraction'].values * 100
    null_means = [r['null_mean'] * 100 if not np.isnan(r.get('null_mean', np.nan)) else np.nan for r in null_results]
    null_upper = [r.get('null_upper', np.nan) * 100 if r.get('null_upper') else np.nan for r in null_results]
    null_lower = [r.get('null_lower', np.nan) * 100 if r.get('null_lower') else np.nan for r in null_results]
    
    # Top left: Cross-regional vs null
    axes[0, 0].fill_between(years, null_lower, null_upper, alpha=0.25, color=COLORS['other'], label='Null ±2σ')
    axes[0, 0].plot(years, null_means, '--', color=COLORS['other'], lw=2)
    axes[0, 0].plot(years, observed, 'o-', color=COLORS['primary'], lw=2.5, ms=12, mfc='white', mew=2.5, label='Observed')
    axes[0, 0].set_xlabel('Year')
    axes[0, 0].set_ylabel('Cross-Regional Ties (%)')
    axes[0, 0].set_title('Q1: Cross-Regional Bridging vs Null Model')
    axes[0, 0].legend(fontsize=12)
    axes[0, 0].set_xticks(years)
    axes[0, 0].set_xticklabels(years, rotation=45)
    
    # Top right: Region assortativity
    assort = yearly_df['region_assortativity'].values
    axes[0, 1].plot(years, assort, 'o-', color='#9B59B6', lw=2.5, ms=12, mfc='white', mew=2.5)
    axes[0, 1].axhline(0, color='gray', ls='--', lw=1.5)
    axes[0, 1].set_xlabel('Year')
    axes[0, 1].set_ylabel('Region Assortativity')
    axes[0, 1].set_title('Regional Mixing Pattern')
    axes[0, 1].set_xticks(years)
    axes[0, 1].set_xticklabels(years, rotation=45)
    
    # Bottom left: Emerging vs Traditional ties
    em_ties = yearly_df['emerging_total_ties'].values
    tr_ties = yearly_df['traditional_total_ties'].values
    axes[1, 0].plot(years, em_ties, 'o-', color=COLORS['emerging'], lw=2.5, ms=12, label='Emerging')
    axes[1, 0].plot(years, tr_ties, 's-', color=COLORS['traditional'], lw=2.5, ms=12, label='Traditional')
    axes[1, 0].set_xlabel('Year')
    axes[1, 0].set_ylabel('Total New Ties')
    axes[1, 0].set_title('Q2: Emerging vs Traditional Powers')
    axes[1, 0].legend(fontsize=12)
    axes[1, 0].set_xticks(years)
    axes[1, 0].set_xticklabels(years, rotation=45)
    
    # Bottom right: Broker composition
    em_brokers = yearly_df['emerging_in_top10_brokers'].values
    tr_brokers = yearly_df['traditional_in_top10_brokers'].values
    width = 0.35
    axes[1, 1].bar(years - width/2, em_brokers, width, color=COLORS['emerging'], label='Emerging')
    axes[1, 1].bar(years + width/2, tr_brokers, width, color=COLORS['traditional'], label='Traditional')
    axes[1, 1].set_xlabel('Year')
    axes[1, 1].set_ylabel('Count in Top 10 Brokers')
    axes[1, 1].set_title('Q3: Brokerage Over Time')
    axes[1, 1].legend(fontsize=12)
    axes[1, 1].set_xticks(years)
    axes[1, 1].set_xticklabels(years, rotation=45)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_mixing_matrices(G_early, G_late, filepath):
    """Fixed version with proper colorbar placement that doesn't overlap"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    regions = ['Europe', 'Asia', 'Africa', 'Americas', 'Oceania']
    
    for ax, G, title in [(axes[0], G_early, 'Early (2013–2015)'), (axes[1], G_late, 'Late (2020–2022)')]:
        mix = np.zeros((5, 5))
        for u, v in G.edges():
            ur, vr = G.nodes[u].get('region'), G.nodes[v].get('region')
            if ur in regions and vr in regions:
                mix[regions.index(ur), regions.index(vr)] += 1
        
        row_sums = mix.sum(axis=1, keepdims=True)
        mix_norm = np.divide(mix, row_sums, where=row_sums != 0)
        
        im = ax.imshow(mix_norm, cmap='Blues', vmin=0, vmax=0.55)
        
        for i in range(5):
            for j in range(5):
                color = 'white' if mix_norm[i, j] > 0.3 else 'black'
                ax.text(j, i, f'{mix_norm[i, j]:.2f}', ha='center', va='center', 
                       fontsize=13, fontweight='bold', color=color)
        
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(regions, rotation=45, ha='right', fontsize=12)
        ax.set_yticklabels(regions, fontsize=12)
        ax.set_xlabel('Destination', fontsize=14)
        ax.set_ylabel('Sender', fontsize=14)
        ax.set_title(title, fontsize=16, fontweight='bold')
    
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.15)
        cbar = plt.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=11)
        cbar.set_label('Proportion', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_q2_comparison(G, perm_results, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    
    em_ties = [G.out_degree(n) for n in G.nodes() if n in emerging_powers]
    tr_ties = [G.out_degree(n) for n in G.nodes() if n in traditional_powers]
    
    # Left: Box plot
    bp = axes[0].boxplot([em_ties, tr_ties], labels=['Emerging', 'Traditional'], 
                         patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(COLORS['emerging'])
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor(COLORS['traditional'])
    bp['boxes'][1].set_alpha(0.6)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    axes[0].set_ylabel('New Ties Created')
    axes[0].set_title('Distribution by Group')
    axes[0].tick_params(axis='x', labelsize=13)
    
    # Centre: Permutation test
    axes[1].hist(perm_results['perm_dist'], bins=50, color=COLORS['other'], edgecolor='white', alpha=0.7)
    axes[1].axvline(perm_results['observed_diff'], color=COLORS['secondary'], lw=3, 
                    label=f"Observed = {perm_results['observed_diff']:.1f}")
    axes[1].axvline(0, color='black', ls='--', lw=2)
    axes[1].set_xlabel('Difference (Emerging − Traditional)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f"Permutation Test (p = {perm_results['permutation_p']:.4f})")
    axes[1].legend(fontsize=12)
    
    # Right: Top countries
    em_data = [(n, G.out_degree(n)) for n in G.nodes() if n in emerging_powers]
    tr_data = [(n, G.out_degree(n)) for n in G.nodes() if n in traditional_powers]
    all_data = sorted(em_data + tr_data, key=lambda x: x[1], reverse=True)[:15]
    names = [c[0] for c in all_data]
    vals = [c[1] for c in all_data]
    colors = [COLORS['emerging'] if n in emerging_powers else COLORS['traditional'] for n in names]
    
    bars = axes[2].barh(range(len(names)), vals, color=colors, edgecolor='white', linewidth=0.5)
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(names, fontsize=12)
    axes[2].invert_yaxis()
    axes[2].set_xlabel('New Ties')
    axes[2].set_title('Top 15 Countries')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, vals)):
        axes[2].text(val + 0.5, i, str(int(val)), va='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_q3_brokerage(G, filepath, emerging_powers, traditional_powers):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    bc = nx.betweenness_centrality(G, normalized=True)
    
    em_bc = [bc[n] for n in G.nodes() if n in emerging_powers]
    tr_bc = [bc[n] for n in G.nodes() if n in traditional_powers]
    
    # Left: Box plot
    bp = axes[0].boxplot([em_bc, tr_bc], labels=['Emerging', 'Traditional'], 
                         patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(COLORS['emerging'])
    bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor(COLORS['traditional'])
    bp['boxes'][1].set_alpha(0.6)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    for flier in bp['fliers']:
        flier.set(marker='o', markersize=10, alpha=0.7)
    axes[0].set_ylabel('Betweenness Centrality')
    axes[0].set_title('Brokerage by Group')
    axes[0].tick_params(axis='x', labelsize=13)
    
    # Right: Top brokers
    top15 = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [t[0] for t in top15]
    vals = [t[1] for t in top15]
    colors = [COLORS['emerging'] if n in emerging_powers else 
              COLORS['traditional'] if n in traditional_powers else 
              COLORS['other'] for n in names]
    
    bars = axes[1].barh(range(len(names)), vals, color=colors, edgecolor='white', linewidth=0.5)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names, fontsize=12)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Betweenness Centrality')
    axes[1].set_title('Top 15 Brokers')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, vals)):
        axes[1].text(val + 0.002, i, f'{val:.3f}', va='center', fontsize=11)
    
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['emerging'], label='Emerging'),
        mpatches.Patch(facecolor=COLORS['traditional'], label='Traditional'),
        mpatches.Patch(facecolor=COLORS['other'], label='Other')
    ]
    axes[1].legend(handles=legend_elements, loc='lower right', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_communities(G, partition, modularity, filepath):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    comm_sizes = {}
    for node, comm in partition.items():
        comm_sizes[comm] = comm_sizes.get(comm, 0) + 1
    sizes = sorted(comm_sizes.values(), reverse=True)
    
    # Left: Community sizes
    bars = axes[0].bar(range(1, len(sizes) + 1), sizes, color=COLORS['accent'], edgecolor='white')
    axes[0].set_xlabel('Community Rank')
    axes[0].set_ylabel('Number of Countries')
    axes[0].set_title(f'Community Sizes (Modularity = {modularity:.3f})')
    
    # Add value labels on bars
    for i, (bar, size) in enumerate(zip(bars, sizes)):
        axes[0].text(i + 1, size + 1, str(size), ha='center', fontsize=11)
    
    # Right: Regional composition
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
        axes[1].bar(range(1, len(comm_ids) + 1), vals, bottom=bottoms, 
                   label=reg, color=REGION_COLORS[reg], edgecolor='white', linewidth=0.5)
        bottoms += vals
    
    axes[1].set_xlabel('Community')
    axes[1].set_ylabel('Countries')
    axes[1].set_title('Regional Composition')
    axes[1].legend(loc='upper right', fontsize=11)
    axes[1].set_xticks(range(1, len(comm_ids) + 1))
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_rich_club(G, filepath):
    fig, ax = plt.subplots(figsize=(12, 7))
    
    G_undir = G.to_undirected()
    try:
        rc = nx.rich_club_coefficient(G_undir, normalized=False)
        if rc:
            k_vals = sorted(rc.keys())
            rc_vals = [rc[k] for k in k_vals]
            ax.plot(k_vals, rc_vals, 'o-', color=COLORS['accent'], lw=2.5, ms=10, mfc='white', mew=2)
            ax.axhline(1, color=COLORS['secondary'], ls='--', lw=2.5, label='Random baseline')
            ax.set_xlabel('Degree (k)')
            ax.set_ylabel('Rich-Club Coefficient φ(k)')
            ax.set_title('Rich-Club Analysis')
            ax.legend(fontsize=12)
            ax.set_ylim(0, 1.15)
    except:
        ax.text(0.5, 0.5, 'Could not compute rich-club coefficient', 
               ha='center', va='center', transform=ax.transAxes, fontsize=14)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_yearly_snapshots(networks, years_to_plot, filepath):
    n = len(years_to_plot)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7))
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
        node_sizes = [200 * (degs[n] / max_d) + 40 for n in G.nodes()]
        
        nx.draw_networkx_edges(G, pos, alpha=0.15, edge_color=COLORS['other'], 
                              arrows=True, arrowsize=8, ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, 
                              alpha=0.85, ax=ax, edgecolors='white', linewidths=0.5)
        
        ax.set_title(f'{year}\n{G.number_of_edges()} ties, {G.number_of_nodes()} countries', 
                    fontsize=16, fontweight='bold')
        ax.axis('off')
    
    # Add legend to last axis
    legend_elements = [mpatches.Patch(facecolor=c, label=r, edgecolor='white') 
                      for r, c in REGION_COLORS.items() if r != 'Unknown']
    axes[-1].legend(handles=legend_elements, loc='upper right', fontsize=11, title='Region')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_robustness(robustness_data, filepath):
    fig, ax = plt.subplots(figsize=(12, 7))
    
    markers = ['o', 's', '^']
    colors_list = [COLORS['primary'], COLORS['secondary'], COLORS['highlight']]
    
    for i, (k, data) in enumerate(robustness_data.items()):
        ax.plot(data['years'], data['fracs'], f'{markers[i]}-', color=colors_list[i], 
               lw=2.5, ms=12, mfc='white', mew=2.5, label=f'k = {k}')
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Cross-Regional Ties (%)')
    ax.set_title('Robustness: Memory Window')
    ax.legend(fontsize=12)
    ax.set_xticks(data['years'])
    ax.set_xticklabels(data['years'], rotation=45)
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def plot_network(G, filepath):
    """Network visualisation with larger fonts"""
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
        
        fig, ax = plt.subplots(figsize=(16, 14))
        layout = G_ig.layout_fruchterman_reingold(niter=500)
        vertex_colors = [REGION_COLORS.get(G_ig.vs[i]['region'], '#999') for i in range(G_ig.vcount())]
        out_degrees = G_ig.degree(mode='out')
        max_deg = max(out_degrees) if max(out_degrees) > 0 else 1
        vertex_sizes = [18 + 40 * (d / max_deg) for d in out_degrees]
        
        ig.plot(G_ig, target=ax, layout=layout, vertex_color=vertex_colors, 
               vertex_size=vertex_sizes, vertex_frame_width=0.5, 
               edge_arrow_size=0.5, edge_color='#cccccc', edge_width=0.3)
        
        ax.set_title('New Diplomatic Ties Network (2013–2022)', fontsize=18, fontweight='bold')
        ax.axis('off')
        
        legend_elements = [mpatches.Patch(facecolor=c, label=r, edgecolor='white') 
                          for r, c in REGION_COLORS.items() if r != 'Unknown']
        ax.legend(handles=legend_elements, loc='upper left', title='Region', 
                 fontsize=12, title_fontsize=13)
        
        plt.savefig(filepath)
        plt.close()
    except ImportError:
        # Fallback to networkx
        fig, ax = plt.subplots(figsize=(16, 14))
        pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
        node_colors = [REGION_COLORS.get(G.nodes[n].get('region', 'Unknown'), '#999') for n in G.nodes()]
        
        degs = dict(G.out_degree())
        max_d = max(degs.values()) if degs and max(degs.values()) > 0 else 1
        node_sizes = [50 + 150 * (degs[n] / max_d) for n in G.nodes()]
        
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2, edge_color='#ccc', arrows=False)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, 
                              alpha=0.8, edgecolors='white', linewidths=0.5)
        
        ax.set_title('New Diplomatic Ties Network (2013–2022)', fontsize=18, fontweight='bold')
        ax.axis('off')
        
        legend_elements = [mpatches.Patch(facecolor=c, label=r, edgecolor='white') 
                          for r, c in REGION_COLORS.items() if r != 'Unknown']
        ax.legend(handles=legend_elements, loc='upper left', title='Region', 
                 fontsize=12, title_fontsize=13)
        
        plt.savefig(filepath)
        plt.close()


def plot_null_model_comparison(null_df, filepath):
    """Standalone null model comparison figure with larger fonts"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    years = null_df['year'].values
    
    # Left panel: observed vs null with confidence band
    ax1 = axes[0]
    ax1.fill_between(years, null_df['null_lower'], null_df['null_upper'], 
                     alpha=0.3, color='gray', label='Null model ±2σ')
    ax1.plot(years, null_df['null_mean'], '--', color='gray', linewidth=2, label='Null mean')
    ax1.plot(years, null_df['observed'], 'o-', color='#2E86AB', linewidth=2.5, 
             markersize=12, label='Observed')
    
    # Highlight significant deviations
    for _, row in null_df.iterrows():
        if row['observed'] < row['null_lower']:
            ax1.plot(row['year'], row['observed'], 'o', color='#E94F37', markersize=14, zorder=5)
        elif row['observed'] > row['null_upper']:
            ax1.plot(row['year'], row['observed'], 'o', color='#44AF69', markersize=14, zorder=5)
    
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Cross-Regional Tie Fraction')
    ax1.set_title('Observed vs Null Model Expectation')
    ax1.legend(loc='lower left', fontsize=12)
    ax1.set_ylim(0.45, 0.85)
    ax1.set_xticks(years)
    ax1.set_xticklabels(years, rotation=45)
    
    # Right panel: z-scores
    ax2 = axes[1]
    colors = ['#E94F37' if z < -1.96 else '#44AF69' if z > 1.96 else '#999999' 
              for z in null_df['z_score']]
    bars = ax2.bar(years, null_df['z_score'], color=colors, edgecolor='black', linewidth=0.5)
    
    ax2.axhline(y=0, color='black', linewidth=1)
    ax2.axhline(y=-1.96, color='red', linestyle='--', linewidth=2, alpha=0.7, label='p = 0.05 threshold')
    ax2.axhline(y=1.96, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Z-Score (Observed − Null)')
    ax2.set_title('Statistical Deviation from Random Mixing')
    ax2.set_xticks(years)
    ax2.set_xticklabels(years, rotation=45)
    ax2.legend(loc='lower left', fontsize=12)
    
    # Annotate extreme values
    for _, row in null_df.iterrows():
        if abs(row['z_score']) > 2.5:
            ax2.annotate(f"z={row['z_score']:.1f}", 
                        xy=(row['year'], row['z_score']),
                        xytext=(0, -18 if row['z_score'] < 0 else 18),
                        textcoords='offset points',
                        ha='center', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()