'''
In this file will be functions that can be used in every part of the project and in any section 
'''
import re
import numpy as np
import pdfplumber
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_categorical_variables():
    categorical_variables = [
        'Convenio', 'PULSOS', 'PPA', 'NORMAL X ANORMAL',
        'B2', 'SOPRO', 'HDA 1', 'HDA2', 'SEXO', 'MOTIVO1',
        'MOTIVO2'
    ]

    return categorical_variables

def get_numeric_variables():
    numeric_variables = [
        'Peso', 'Altura', 'IMC', 'IDADE',
        'PA SISTOLICA', 'PA DIASTOLICA', 'FC'
    ]

    return numeric_variables

def get_datetime_variables():
    datetime_variables = [
        'Atendimento', 'DN'
    ]

    return datetime_variables


def filter_num_impossible_values(dataset):
    masks = {
        'Peso':          dataset['Peso'] <= 0,
        'Altura':        dataset['Altura'] <= 0,
        'IMC':           (dataset['IMC'] <= 0) | (dataset['IMC'] >= 70),
        'PA SISTOLICA':  (dataset['PA SISTOLICA'] < 40) | (dataset['PA SISTOLICA'] >= 250),
        'PA DIASTOLICA': (dataset['PA DIASTOLICA'] < 30) | (dataset['PA DIASTOLICA'] >= 180),
        'FC':            (dataset['FC'] <= 0) | (dataset['FC'] > 250),
        'IDADE':         (dataset['IDADE'] < 0) | (dataset['IDADE'] >= 20.0)
    }

    summary = {col: int(m.sum()) for col, m in masks.items()}
    print("Impossible values per column:")
    for col, n in summary.items():
        print(f"  {col}: {n}")

    return masks

def filter_time_impossible_values(dataset, visit_lo='2000-01-01', visit_hi='2025-12-31', max_age=20):
    lo, hi = pd.Timestamp(visit_lo), pd.Timestamp(visit_hi)

    bad_at = (dataset['Atendimento'] < lo) | (dataset['Atendimento'] > hi)

    visit = dataset['Atendimento'].mask(bad_at)

    age_calc = (visit - dataset['DN']).dt.days / 365.25

    bad_dn = (
        (dataset['DN'] > visit)                                  # born after the visit
        | (age_calc > max_age)                                   # older than the 0-19 range allows
        | (dataset['DN'] > hi)                                   # born in the future
        | (dataset['DN'] < lo - pd.DateOffset(years=max_age))    # too old even for the earliest visit (epoch artifacts)
    )

    masks = {'Atendimento': bad_at, 'DN': bad_dn}

    for col, m in masks.items():
        print(f"{col}: {int(m.sum())} impossible values")

    return masks

def parse_dates(columnDate):
    out = pd.Series(pd.NaT, index=columnDate.index, dtype='datetime64[ns]')

    is_num = columnDate.map(lambda v: isinstance(v, (int, float)) and not pd.isna(v))
    is_str = columnDate.map(lambda v: isinstance(v, str))

    out[is_num] = pd.to_datetime(columnDate[is_num], unit='D', origin='1899-12-30', errors='coerce')

    out[is_str] = pd.to_datetime(columnDate[is_str].str.strip(), format='%d/%m/%y', errors='coerce')

    return out


def get_variable_histogram(df, col, bins=30):
    fig, ax = plt.subplots(figsize=(8, 4))

    if col in get_numeric_variables():
        data = df[col].dropna()
        sns.histplot(data, bins=bins, kde=True, ax=ax)
        ax.axvline(data.mean(), color='red', linestyle='--', label=f'mean = {data.mean():.2f}')
        ax.axvline(data.median(), color='green', linestyle='--', label=f'median = {data.median():.2f}')
        ax.legend()
    else:
        order = df[col].value_counts(dropna=False).index
        sns.countplot(data=df.fillna({col: 'NaN'}), x=col, order=[o if o == o else 'NaN' for o in order], ax=ax)
        plt.xticks(rotation=45, ha='right')

    ax.set_title(f'Distribution of {col}')
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    plt.tight_layout()
    plt.show()


def get_variable_boxplot(df, col, by=None):
    if col not in get_numeric_variables():
        print(f"{col} is not numeric, skipping")
        return

    fig, ax = plt.subplots(figsize=(8, 3 if by is None else 4))

    if by is None:
        sns.boxplot(x=df[col].dropna(), ax=ax)
    else:
        sns.boxplot(data=df, x=col, y=by, orient='h', ax=ax)

    ax.set_title(f'Boxplot of {col}' + (f' by {by}' if by else ''))
    plt.tight_layout()
    plt.show()


def get_variable_barplot(df, col, by=None, normalize=False, top_n=None, max_categories=30):
    if col not in get_categorical_variables():
        print(f"{col} is not categorical, skipping")
        return

    data = df.copy()
    data[col] = data[col].astype(str).str.strip().replace({'nan': 'NaN'})

    n_unique = data[col].nunique()
    if n_unique > max_categories and top_n is None:
            print(f"{col}: {n_unique} categories (> {max_categories}), showing table instead of plot\n")

            table = data[col].value_counts().to_frame('count')
            table['%'] = (table['count'] / len(data) * 100).round(2)
            table['cum %'] = table['%'].cumsum().round(2)
            print(table.head(10).to_string())
            if n_unique > 10:
                print(f"... and {n_unique - 10} more categories")

            if by is not None:
                ct = pd.crosstab(data[col], data[by], normalize='index').round(3) * 100
                ct['n'] = data[col].value_counts()
                print(f"\n% of each {by} within each {col} (top 20 by size):")
                print(ct.sort_values('n', ascending=False).head(20).to_string())
            return
    
    order = data[col].value_counts().index
    if top_n:
        order = order[:top_n]
        data = data[data[col].isin(order)]

    fig, ax = plt.subplots(figsize=(8, 4))

    if by is None:
        if normalize:
            props = data[col].value_counts(normalize=True).loc[order]
            sns.barplot(x=props.index, y=props.values, ax=ax)
            ax.set_ylabel('Proportion')
        else:
            sns.countplot(data=data, x=col, order=order, ax=ax)
            ax.set_ylabel('Count')
    else:
        if normalize:
            props = (data.groupby(col)[by].value_counts(normalize=True)
                         .rename('proportion').reset_index())
            sns.barplot(data=props, x=col, y='proportion', hue=by, order=order, ax=ax)
            ax.set_ylabel(f'Proportion of {by} within each {col}')
        else:
            sns.countplot(data=data, x=col, hue=by, order=order, ax=ax)
            ax.set_ylabel('Count')

    ax.set_title(f'{col}' + (f' by {by}' if by else ''))
    ax.set_xlabel(col)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()




HEIGHTS = [5, 10, 25, 50, 75, 90, 95]

def load_bp_table(pdf_path):
    records = {}   # (sex, age, height_pct) -> dict of columns
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            sex = 'M' if 'for Boys' in text else 'F'
            age = None
            for line in text.splitlines():
                tokens = line.split()
                idx = next((i for i, t in enumerate(tokens[:2]) if re.fullmatch(r'(50|90|95|99)th', t)), None)
                if idx is None:
                    continue
                if idx == 1:
                    age = 1 if tokens[0] == 'l' else int(tokens[0])   # girls' age 1 is printed as "l"
                pct = int(tokens[idx][:-2])
                nums = [int(x) for x in tokens[idx + 1:]]
                if len(nums) != 14:
                    raise ValueError(f"Unexpected row: {line}")
                for h, sbp, dbp in zip(HEIGHTS, nums[:7], nums[7:]):
                    rec = records.setdefault((sex, age, h), {})
                    rec[f'sbp_p{pct}'] = sbp
                    rec[f'dbp_p{pct}'] = dbp

    table = (pd.DataFrame.from_dict(records, orient='index')
               .rename_axis(['sex', 'age', 'height_pct'])
               .reset_index())
    return table


def inspect_outliers(df, col, group_by=None, k=1.5, context_cols=None, n_show=20, plot=True):
    """
    Flags outliers in `col` using the IQR rule (k=1.5 mild, k=3 extreme).
    If group_by is given (e.g. 'age_group'), the fences are computed inside each group.
    Returns a boolean mask; also prints the flagged rows for inspection.
    """
    s = pd.to_numeric(df[col], errors='coerce')

    if group_by is None:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower = pd.Series(q1 - k * iqr, index=df.index)
        upper = pd.Series(q3 + k * iqr, index=df.index)
    else:
        g = s.groupby(df[group_by], observed=True)
        q1, q3 = g.transform(lambda x: x.quantile(0.25)), g.transform(lambda x: x.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr

    mask = (s < lower) | (s > upper)
    mask = mask.fillna(False)

    # --- summary ---
    print(f"{col}: {mask.sum()} outliers of {s.notna().sum()} values ({mask.sum() / s.notna().sum():.2%})")
    print(f"  below lower fence: {(s < lower).sum()} | above upper fence: {(s > upper).sum()}")

    # --- rows to inspect ---
    if context_cols is None:
        context_cols = [c for c in ['IDADE', 'SEXO', 'Peso', 'Altura', 'IMC', 'FC',
                                    'PA SISTOLICA', 'PA DIASTOLICA', 'NORMAL X ANORMAL']
                        if c in df.columns]
    show_cols = [col] + [c for c in context_cols if c != col]
    if group_by and group_by not in show_cols:
        show_cols.append(group_by)

    flagged = df.loc[mask, show_cols].copy()
    flagged['lower_fence'] = lower[mask].round(2)
    flagged['upper_fence'] = upper[mask].round(2)
    # most extreme first (distance from the nearest fence)
    flagged['distance'] = np.where(s[mask] > upper[mask], s[mask] - upper[mask], lower[mask] - s[mask])
    flagged = flagged.sort_values('distance', ascending=False)

    print(f"\nMost extreme {min(n_show, len(flagged))} rows:")
    print(flagged.head(n_show).to_string())

    # --- target balance among outliers ---
    if 'NORMAL X ANORMAL' in df.columns and mask.any():
        print("\nTarget among outliers vs overall:")
        print(pd.DataFrame({
            'outliers': df.loc[mask, 'NORMAL X ANORMAL'].value_counts(normalize=True),
            'overall':  df['NORMAL X ANORMAL'].value_counts(normalize=True),
        }).round(3))

    # --- plot ---
    if plot:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        if group_by is None:
            sns.boxplot(x=s.dropna(), ax=ax, color='lightgray')
            sns.stripplot(x=s[mask], ax=ax, color='red', size=3)
        else:
            sns.boxplot(data=df.assign(_v=s), x='_v', y=group_by, orient='h', ax=ax, color='lightgray', fliersize=2)
        ax.set_title(f"{col}" + (f" by {group_by}" if group_by else "") + f" (k={k})")
        ax.set_xlabel(col)
        plt.tight_layout()
        plt.show()

    return mask



def build_scatter_plot(dataset, target_x, target_y,  title, color=None):

    fig, ax = plt.subplots(figsize=(7,5))

    if color is None:
        sns.scatterplot(x=target_x, y=target_y, data=dataset, ax=ax)

    else:
        sns.scatterplot(x=target_x, y=target_y, data=dataset, color=color, ax=ax)

    ax.set_title(title)

    plt.tight_layout()
    plt.show()

    return ax
