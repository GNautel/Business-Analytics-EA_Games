import numpy as np
import pandas as pd

# 0. Load original vgchartz.csv and filter EA / EA Sports titles (transferred from R)
raw = pd.read_csv('CSV_files/vgchartz.csv')
df = raw[
    raw['publisher'].isin(['EA Sports', 'Electronic Arts'])
    & ~raw['platform'].isin(['All', 'Series'])
].copy()

# Backfill missing total sales from shipped where total is NaN (e.g. Madden NFL 99, Madden NFL 07)
df['total'] = df['total'].fillna(df['shipped'])
df = df.drop(columns=['shipped', 'vgc'])
df = df.dropna(subset=['total'])
df = df[df['total'] > 0].copy()

df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df.dropna(subset=['date']).copy()

plat_lower = df['platform'].str.lower()
df['platform_grouped'] = np.select(
    [
        plat_lower.str.contains('ps', na=False),
        plat_lower.str.contains('x', na=False),
        plat_lower.str.contains('pc', na=False),
    ],
    ['PlayStation', 'Xbox', 'PC'],
    default='Other',
)

# 1. Clean whitespace & non-breaking spaces (\xa0) in name and developer
df['name'] = df['name'].str.replace(r'\s+', ' ', regex=True).str.strip()
df['developer'] = df['developer'].fillna('').str.replace('\xa0', ' ', regex=False).str.strip()

# 2. Drop partial regional duplicates
drop_names = [
    'FIFA Soccer 2003 (weekly jp sales)',
    'NBA Live 06 (Weekly american sales)',
    'Madden NFL 09 All-Play (weekly US sales)',
]
df = df[~df['name'].isin(drop_names)].copy()

# 3. Unify split multi-platform release titles
title_map = {
    'FIFA 06 Soccer': 'FIFA Soccer 06',
    'FIFA 07 Soccer': 'FIFA Soccer 07',
    'FIFA Soccer 13': 'FIFA 13',
    'FIFA 2000: Major League Soccer': 'FIFA 2000',
    'FIFA 2001: Major League Soccer': 'FIFA 2001',
    'FIFA 2001 Major League Soccer': 'FIFA 2001',
    'FIFA Soccer 09 All-Play': 'FIFA Soccer 09',
    'FIFA World Cup: Germany 2006': 'FIFA World Cup Germany 2006',
    'Fight Night Round 2004': 'Fight Night 2004',
    'NBA Live 06 (All region sales)': 'NBA Live 06',
    'NBA Live 09 All-Play': 'NBA Live 09',
    'Madden NFL 09 All-Play': 'Madden NFL 09',
    'NCAA Football 09 All-Play': 'NCAA Football 09',
    'Tiger Woods PGA Tour 09 All-Play': 'Tiger Woods PGA Tour 09',
    'NASCAR': 'NASCAR 07',
    'FIFA Football': 'FIFA Soccer 12',
    'NHL-Legacy Edition': 'NHL 16',
    'FIFA Soccer 64': 'FIFA Soccer 97',
    'Madden Football 64': 'Madden NFL 98',
    'Tiger Woods PGA Tour': 'Tiger Woods PGA Tour 2005',
    'MVP Baseball': 'MVP Baseball 2005',
    'Project FIFA World Cup': '2002 FIFA World Cup',
}

df['clean_name'] = df['name'].replace(title_map)

# Disambiguate "FIFA Soccer" handheld ports (2005 PSP vs. 2012 PS Vita)
df.loc[(df['name'] == 'FIFA Soccer') & (df['platform'] == 'PSV'), 'clean_name'] = 'FIFA Soccer 12'
df.loc[(df['name'] == 'FIFA Soccer') & (df['platform'] == 'PSP'), 'clean_name'] = 'FIFA Soccer 2005'

# Deduplicate exact (clean_name, platform, date) pairs, keeping the highest-sales entry
df = df.sort_values(['date', 'total'], ascending=[True, False]).drop_duplicates(
    subset=['clean_name', 'platform', 'date'], keep='first'
)

# 4. Create platform_grouped flags before collapsing platforms
for grp in ['PlayStation', 'Xbox', 'PC', 'Other']:
    df[f'has_{grp.lower()}'] = (df['platform_grouped'] == grp).astype(int)

# 5. Collapse platforms per unique game (use lead platform for developer, derive date parts from min date)
collapsed = (
    df.sort_values(['date', 'total'], ascending=[True, False])
      .groupby('clean_name', as_index=False)
      .agg(
          date=('date', 'min'),
          developer=('developer', 'first'),
          platform_count=('platform', 'nunique'),
          has_playstation=('has_playstation', 'max'),
          has_xbox=('has_xbox', 'max'),
          has_pc=('has_pc', 'max'),
          has_other=('has_other', 'max'),
          total=('total', 'sum'),
          america=('america', 'sum'),
          europe=('europe', 'sum'),
          japan=('japan', 'sum'),
          other=('other', 'sum'),
          critic=('critic', 'mean'),
      )
)

collapsed['year'] = collapsed['date'].dt.year
collapsed['month'] = collapsed['date'].dt.month
collapsed['day'] = collapsed['date'].dt.day
collapsed['day_of_year'] = collapsed['date'].dt.dayofyear

col_order = [
    'clean_name', 'date', 'year', 'month', 'day', 'day_of_year',
    'developer', 'platform_count', 'has_playstation', 'has_xbox',
    'has_pc', 'has_other', 'total', 'america', 'europe', 'japan', 'other', 'critic'
]
collapsed = collapsed[col_order]

# 6. Group into franchises (merging direct successors)
def assign_franchise(title):
    t = title.lower()
    
    # Handheld-only / arcade / management spin-offs excluded from core annual series
    spinoffs = {
        'andretti racing', 'arena football', 'championship bass',
        'facebreaker', 'fifa street (2012)',
        'football academy', 'nascar kart racing', 'nascar rumble',
        'nba jam', 'nba street homecourt', 'nhl slapshot', 'nhl rock the rink',
        'skate 3', 'ssx', 'superbike 2000',
        'nfl head coach', 'nfl head coach 09',
        'ea sports ufc', 'ea sports ufc 2', 'ea sports ufc 3', 'ea sports mma',
        'ea sports grand slam tennis', 'grand slam tennis 2',
        'ea sports active', 'ea sports active: more workouts', 'ea sports active nfl training camp',
        'harry potter: quidditch world cup',
        'john madden football', "john madden football '93", 'madden nfl football',
        'fifa soccer world championship', 'knockout kings 2003',
        'mvp 06 ncaa baseball',
        'fifa 06: road to fifa world cup',
        'uefa euro 2004: portugal', 'uefa euro 2008 austria-switzerland',
        'uefa champions league 2006-2007',
    }
    if t in spinoffs or t.startswith('fifa manager'):
        return 'Spin-off / Standalone'

    # FIFA: Road to World Cup 98 is mainline FIFA 98
    if 'road to world cup 98' in t:
        return 'FIFA'
    # FIFA World Cup tournament series
    if 'world cup 98' in t or 'fifa world cup' in t:
        return 'FIFA World Cup'
    # Core franchises & merged direct successors
    if t.startswith('fifa'):
        return 'FIFA'
    if 'madden' in t:
        return 'Madden NFL'
    if 'nfl head coach' in t:
        return 'NFL Head Coach'
    if t.startswith('nhl'):
        return 'NHL'
    if 'nba live' in t:
        return 'NBA Live'
    if 'ncaa football' in t:
        return 'NCAA Football'
    if 'ncaa march madness' in t or 'ncaa basketball' in t:
        return 'NCAA Basketball'
    if 'tiger woods' in t or 'pga tour' in t:
        return 'PGA Tour'
    if t.startswith('nascar'):
        return 'NASCAR'
    if 'knockout kings' in t or 'fight night' in t:
        return 'Fight Night'
    if 'triple play' in t or 'mvp baseball' in t:
        return 'MVP Baseball'
    if t.startswith('f1 '):
        return 'F1'
    if t.startswith('rugby'):
        return 'Rugby'
    if 'ea sports ufc' in t or 'ea sports mma' in t:
        return 'EA Sports UFC'
    if 'grand slam tennis' in t:
        return 'Grand Slam Tennis'
    
    return 'Spin-off / Standalone'

collapsed['franchise'] = collapsed['clean_name'].apply(assign_franchise)
collapsed = collapsed.sort_values(['franchise', 'date']).reset_index(drop=True)
print("Franchise counts:\n", collapsed['franchise'].value_counts())

# 7. Drop Spin-off / Standalone and short series (< 5 games), then compute lag features
model_df = (
    collapsed[collapsed['franchise'] != 'Spin-off / Standalone']
    .sort_values(['franchise', 'date'])
    .reset_index(drop=True)
)
franchise_counts = model_df['franchise'].value_counts()
valid_franchises = franchise_counts[franchise_counts >= 5].index
model_df = model_df[model_df['franchise'].isin(valid_franchises)].reset_index(drop=True)

g = model_df.groupby('franchise')
model_df['prev_game_sales'] = g['total'].shift(1)
model_df['prev_2_game_sales'] = g['total'].shift(2)
model_df['rolling_3_avg_sales'] = g['total'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
)
model_df['sales_diff'] = model_df['prev_game_sales'] - model_df['prev_2_game_sales']
model_df['prev_critic_score'] = g['critic'].shift(1)
model_df['days_since_last_release'] = (model_df['date'] - g['date'].shift(1)).dt.days
model_df['installment_num'] = g.cumcount() + 1
model_df['console_transition_year'] = model_df['year'].isin([2000, 2006, 2007, 2013]).astype(int)


model_df.to_csv('CSV_files/EA_sports_model_ready.csv', index=False)