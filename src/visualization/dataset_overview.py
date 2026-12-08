"""
Visualization of key facets of the Erowid dataset.

Generates publication-quality figures showing:
- Demographics (gender, age)
- Top substances and drug classes
- Experience categories
- Temporal trends
- Text statistics
- Administration methods

Usage:
    python src/visualization/dataset_overview.py
"""

import sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import DRUG_CLASS_COLORS, GENDER_COLORS  # noqa: E402
from src.pipeline.pipeline_config import EXCLUDED_CLASS, apply_report_classes  # noqa: E402

# Local rc override: these descriptive figures are dense multi-panel grids and
# use a smaller base font / fixed dpi rather than src.core.style.FIGURE_RC.
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['figure.dpi'] = 150

DATA_PATH = Path("data/reports.parquet")
OUTPUT_DIR = Path("results/dataset_overview")


def load_dataset() -> pd.DataFrame:
    """Load the Erowid dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    # Report-level class (pipeline_config); "Excluded" rows are kept here because
    # the age/gender/time panels describe the whole corpus.  Class panels drop them.
    return apply_report_classes(pd.read_parquet(DATA_PATH), drop_excluded=False)


def key_class_colors(df: pd.DataFrame, keys) -> list:
    """Bar colour per drug_key: the class most of its reports carry."""
    modal = df.groupby('drug_key')['drug_class'].agg(lambda s: s.mode().iat[0])
    return [DRUG_CLASS_COLORS.get(modal.get(k, 'Other'), '#6B7280') for k in keys]


def flatten_array_column(series: pd.Series) -> list:
    """Flatten a column containing arrays/lists."""
    items = []
    for val in series.dropna():
        if isinstance(val, (np.ndarray, list)):
            items.extend(list(val))
        else:
            items.append(val)
    return items


def extract_from_dict_column(series: pd.Series, key: str) -> list:
    """Extract values from a column containing dicts."""
    items = []
    for val in series.dropna():
        if isinstance(val, dict) and key in val:
            v = val[key]
            if isinstance(v, (np.ndarray, list)):
                items.extend(list(v))
            else:
                items.append(v)
    return items


def plot_gender_distribution(ax, df):
    """Plot gender distribution as pie chart."""
    gender_counts = df['gender'].value_counts()
    colors = [GENDER_COLORS.get(g, '#999999') for g in gender_counts.index]

    wedges, texts, autotexts = ax.pie(
        gender_counts.values,
        labels=gender_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        explode=[0.02] * len(gender_counts),
    )
    for autotext in autotexts:
        autotext.set_fontsize(9)
    ax.set_title('Gender Distribution', fontweight='bold')


def plot_age_distribution(ax, df):
    """Plot age histogram."""
    ages = pd.to_numeric(df['age'], errors='coerce')
    ages = ages[(ages >= 10) & (ages <= 80)]

    ax.hist(ages, bins=35, color='#4C72B0', edgecolor='white', alpha=0.8)
    ax.axvline(ages.median(), color='#DD8452', linestyle='--', linewidth=2, label=f'Median: {ages.median():.0f}')
    ax.axvline(ages.mean(), color='#55A868', linestyle=':', linewidth=2, label=f'Mean: {ages.mean():.1f}')
    ax.set_xlabel('Age (years)')
    ax.set_ylabel('Number of Reports')
    ax.set_title('Age Distribution', fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_xlim(10, 80)


def plot_top_substances(ax, df, top_n=15):
    """Plot top substances as horizontal bar chart."""
    drug_counts = df['drug_key'].value_counts().head(top_n)

    # Colour by drug class (Excluded keys fall back to grey)
    colors = key_class_colors(df, drug_counts.index)

    y_pos = np.arange(len(drug_counts))
    ax.barh(y_pos, drug_counts.values, color=colors, edgecolor='white')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d.replace('_', ' ') for d in drug_counts.index], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Number of Reports')
    ax.set_title(f'Top {top_n} Substances', fontweight='bold')

    # Add count labels
    for i, v in enumerate(drug_counts.values):
        ax.text(v + 50, i, f'{v:,}', va='center', fontsize=8)


def plot_drug_classes(ax, df):
    """Plot drug class distribution."""
    df = df[df['drug_class'] != EXCLUDED_CLASS]
    class_counts = df['drug_class'].value_counts()

    colors = [DRUG_CLASS_COLORS.get(c, '#6B7280') for c in class_counts.index]

    bars = ax.bar(range(len(class_counts)), class_counts.values, color=colors, edgecolor='white')
    ax.set_xticks(range(len(class_counts)))
    ax.set_xticklabels(class_counts.index, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Number of Reports')
    ax.set_title('Reports by Drug Class', fontweight='bold')

    # Add count labels
    for bar, v in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{v:,}', ha='center', va='bottom', fontsize=8)


def plot_top_categories(ax, df, top_n=15):
    """Plot top experience categories."""
    all_cats = flatten_array_column(df['categories'])
    cat_counts = Counter(all_cats).most_common(top_n)

    cats, counts = zip(*cat_counts)
    y_pos = np.arange(len(cats))

    ax.barh(y_pos, counts, color='#8B5CF6', edgecolor='white', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Number of Reports')
    ax.set_title(f'Top {top_n} Experience Categories', fontweight='bold')


def plot_publication_trend(ax, df):
    """Plot publication trend over time."""
    pub_dates = pd.to_datetime(df['published'], errors='coerce')
    pub_years = pub_dates.dt.year.dropna().astype(int)
    year_counts = pub_years.value_counts().sort_index()

    # Filter to reasonable range
    year_counts = year_counts[(year_counts.index >= 2000) & (year_counts.index <= 2025)]

    ax.fill_between(year_counts.index, year_counts.values, alpha=0.3, color='#4C72B0')
    ax.plot(year_counts.index, year_counts.values, 'o-', color='#4C72B0', markersize=4)
    ax.set_xlabel('Year')
    ax.set_ylabel('Reports Published')
    ax.set_title('Publication Trend', fontweight='bold')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))


def plot_word_count_distribution(ax, df):
    """Plot word count distribution."""
    word_counts = df['text'].str.split().str.len()
    word_counts = word_counts[word_counts <= 5000]  # Trim outliers for visualization

    ax.hist(word_counts, bins=50, color='#22C55E', edgecolor='white', alpha=0.8)
    ax.axvline(word_counts.median(), color='#DD8452', linestyle='--', linewidth=2,
               label=f'Median: {word_counts.median():.0f}')
    ax.set_xlabel('Word Count')
    ax.set_ylabel('Number of Reports')
    ax.set_title('Report Length Distribution', fontweight='bold')
    ax.legend(fontsize=8)


def plot_administration_methods(ax, df):
    """Plot administration methods."""
    methods = flatten_array_column(df['dose_methods']) if 'dose_methods' in df.columns else []
    method_counts = Counter(methods).most_common(10)

    if not method_counts:
        method_counts = [('N/A', 0)]
    methods_list, counts = zip(*method_counts)

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(methods_list)))
    bars = ax.bar(range(len(methods_list)), counts, color=colors, edgecolor='white')
    ax.set_xticks(range(len(methods_list)))
    ax.set_xticklabels(methods_list, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Count')
    ax.set_title('Administration Methods', fontweight='bold')


def plot_polydrug_stats(ax, df):
    """Plot polydrug vs single drug pie chart."""
    if 'is_polydrug' in df.columns:
        polydrug_count = df['is_polydrug'].sum()
        single_count = len(df) - polydrug_count
    else:
        polydrug_count = 0
        single_count = len(df)

    sizes = [single_count, polydrug_count]
    labels = ['Single Substance', 'Polydrug']
    colors = ['#22C55E', '#EF4444']
    explode = [0, 0.05]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%',
        colors=colors, startangle=90, explode=explode
    )
    for autotext in autotexts:
        autotext.set_fontsize(10)
    ax.set_title('Single vs Polydrug Reports', fontweight='bold')


def create_overview_figure(df):
    """Create the main overview figure with multiple panels."""
    fig = plt.figure(figsize=(16, 20))
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)

    # Row 1: Demographics
    ax1 = fig.add_subplot(gs[0, 0])
    plot_gender_distribution(ax1, df)

    ax2 = fig.add_subplot(gs[0, 1])
    plot_age_distribution(ax2, df)

    ax3 = fig.add_subplot(gs[0, 2])
    plot_polydrug_stats(ax3, df)

    # Row 2: Substances
    ax4 = fig.add_subplot(gs[1, :2])
    plot_top_substances(ax4, df, top_n=20)

    ax5 = fig.add_subplot(gs[1, 2])
    plot_drug_classes(ax5, df)

    # Row 3: Categories and Temporal
    ax6 = fig.add_subplot(gs[2, :2])
    plot_top_categories(ax6, df, top_n=20)

    ax7 = fig.add_subplot(gs[2, 2])
    plot_publication_trend(ax7, df)

    # Row 4: Text stats and Administration
    ax8 = fig.add_subplot(gs[3, 0])
    plot_word_count_distribution(ax8, df)

    ax9 = fig.add_subplot(gs[3, 1])
    plot_administration_methods(ax9, df)

    # Summary stats text panel
    ax10 = fig.add_subplot(gs[3, 2])
    ax10.axis('off')

    # Calculate summary stats
    total_reports = len(df)
    total_words = df['text'].str.split().str.len().sum()
    unique_substances = df['drug_key'].nunique()
    date_range = f"{pd.to_datetime(df['published']).min().year} - {pd.to_datetime(df['published']).max().year}"

    summary_text = f"""
    DATASET SUMMARY
    {'─' * 30}

    Total Reports: {total_reports:,}
    Total Words: {total_words:,}
    Unique Substances: {unique_substances}
    Date Range: {date_range}

    Avg Words/Report: {total_words/total_reports:,.0f}
    Median Age: {pd.to_numeric(df['age'], errors='coerce').median():.0f} years

    Top Substance: {df['drug_key'].value_counts().index[0]}
    """

    ax10.text(0.1, 0.9, summary_text, transform=ax10.transAxes,
              fontsize=11, verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

    fig.suptitle('Erowid Experience Reports Dataset Overview\n(N = {:,} reports)'.format(total_reports),
                 fontsize=16, fontweight='bold', y=0.98)

    return fig


def create_temporal_detail_figure(df):
    """Create detailed temporal analysis figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Publication year trend
    ax = axes[0, 0]
    pub_dates = pd.to_datetime(df['published'], errors='coerce')
    pub_years = pub_dates.dt.year.dropna().astype(int)
    year_counts = pub_years.value_counts().sort_index()
    year_counts = year_counts[(year_counts.index >= 2000) & (year_counts.index <= 2025)]

    ax.bar(year_counts.index, year_counts.values, color='#4C72B0', edgecolor='white')
    ax.set_xlabel('Year')
    ax.set_ylabel('Reports Published')
    ax.set_title('Reports Published by Year', fontweight='bold')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))

    # Experience year distribution
    ax = axes[0, 1]
    exp_years = pd.to_numeric(df['exp_year'], errors='coerce').dropna()
    exp_years = exp_years[(exp_years >= 1980) & (exp_years <= 2025)]
    exp_year_counts = exp_years.value_counts().sort_index()

    ax.bar(exp_year_counts.index, exp_year_counts.values, color='#22C55E', edgecolor='white')
    ax.set_xlabel('Year')
    ax.set_ylabel('Number of Experiences')
    ax.set_title('Experience Year Distribution', fontweight='bold')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))

    # Cumulative reports over time
    ax = axes[1, 0]
    cumulative = year_counts.cumsum()
    ax.fill_between(cumulative.index, cumulative.values, alpha=0.3, color='#8B5CF6')
    ax.plot(cumulative.index, cumulative.values, 'o-', color='#8B5CF6', markersize=4)
    ax.set_xlabel('Year')
    ax.set_ylabel('Cumulative Reports')
    ax.set_title('Cumulative Growth', fontweight='bold')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))

    # Publication lag (experience year vs publication year)
    ax = axes[1, 1]
    df_temp = df.copy()
    df_temp['pub_year'] = pd.to_datetime(df_temp['published'], errors='coerce').dt.year
    df_temp['exp_year_num'] = pd.to_numeric(df_temp['exp_year'], errors='coerce')
    df_temp = df_temp.dropna(subset=['pub_year', 'exp_year_num'])
    df_temp = df_temp[(df_temp['exp_year_num'] >= 1980) & (df_temp['exp_year_num'] <= 2025)]
    df_temp['lag'] = df_temp['pub_year'] - df_temp['exp_year_num']
    df_temp = df_temp[(df_temp['lag'] >= 0) & (df_temp['lag'] <= 20)]

    ax.hist(df_temp['lag'], bins=20, color='#F59E0B', edgecolor='white', alpha=0.8)
    ax.axvline(df_temp['lag'].median(), color='#EF4444', linestyle='--', linewidth=2,
               label=f'Median: {df_temp["lag"].median():.1f} years')
    ax.set_xlabel('Years Between Experience and Publication')
    ax.set_ylabel('Number of Reports')
    ax.set_title('Publication Lag', fontweight='bold')
    ax.legend(fontsize=9)

    fig.suptitle('Temporal Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def create_substance_detail_figure(df):
    """Create detailed substance analysis figure."""
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)

    # Top 25 substances
    ax = fig.add_subplot(gs[0, :])
    drug_counts = df['drug_key'].value_counts().head(25)
    colors = key_class_colors(df, drug_counts.index)

    bars = ax.bar(range(len(drug_counts)), drug_counts.values, color=colors, edgecolor='white')
    ax.set_xticks(range(len(drug_counts)))
    ax.set_xticklabels([d.replace('_', ' ') for d in drug_counts.index],
                        rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Number of Reports')
    ax.set_title('Top 25 Primary Substances', fontweight='bold')

    # Add legend for drug classes
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=color, label=cls)
                       for cls, color in DRUG_CLASS_COLORS.items()
                       if cls != 'Other']
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8, ncol=2)

    # Drug class breakdown
    ax = fig.add_subplot(gs[1, 0])
    df_temp = df[df['drug_class'] != EXCLUDED_CLASS]
    class_counts = df_temp['drug_class'].value_counts()

    colors = [DRUG_CLASS_COLORS.get(c, '#6B7280') for c in class_counts.index]
    wedges, texts, autotexts = ax.pie(
        class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90
    )
    for autotext in autotexts:
        autotext.set_fontsize(8)
    ax.set_title('Reports by Drug Class', fontweight='bold')

    # Normalized substances from dose charts
    ax = fig.add_subplot(gs[1, 1])
    all_subs = flatten_array_column(df['dose_substances_unique']) if 'dose_substances_unique' in df.columns else []
    sub_counts = Counter(all_subs).most_common(15)

    if not sub_counts:
        sub_counts = [('N/A', 0)]
    subs, counts = zip(*sub_counts)
    y_pos = np.arange(len(subs))
    ax.barh(y_pos, counts, color='#06B6D4', edgecolor='white')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(subs, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Occurrences (including polydrug)')
    ax.set_title('Top 15 Normalized Substances', fontweight='bold')

    fig.suptitle('Substance Analysis', fontsize=14, fontweight='bold')
    return fig


def main():
    """Generate all visualization figures."""
    print("Loading dataset...")
    df = load_dataset()
    print(f"Loaded {len(df):,} reports")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate figures
    print("Creating overview figure...")
    fig1 = create_overview_figure(df)
    fig1.savefig(OUTPUT_DIR / 'dataset_overview.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    fig1.savefig(OUTPUT_DIR / 'dataset_overview.pdf', bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    plt.close(fig1)
    print(f"  Saved: {OUTPUT_DIR}/dataset_overview.png")

    print("Creating temporal analysis figure...")
    fig2 = create_temporal_detail_figure(df)
    fig2.savefig(OUTPUT_DIR / 'temporal_analysis.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    plt.close(fig2)
    print(f"  Saved: {OUTPUT_DIR}/temporal_analysis.png")

    print("Creating substance analysis figure...")
    fig3 = create_substance_detail_figure(df)
    fig3.savefig(OUTPUT_DIR / 'substance_analysis.png', dpi=150, bbox_inches='tight',
                 facecolor='white', edgecolor='none')
    plt.close(fig3)
    print(f"  Saved: {OUTPUT_DIR}/substance_analysis.png")

    print("\nAll figures saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
