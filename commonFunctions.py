'''
In this file will be functions that can be used in every part of the project and in any section 
'''
import re
import numpy as np
import pdfplumber
import datetime
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score


def get_categorical_variables():
    categorical_variables = [
        'Convenio', 'PULSOS', 'PPA', 'NORMAL X ANORMAL',
        'B2', 'SOPRO', 'HDA 1', 'HDA2', 'SEXO', 'MOTIVO1',
        'MOTIVO2', 'Grau_Obesidade'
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
        'IMC':           (dataset['IMC'] <= 7) | (dataset['IMC'] >= 70),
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

import re
import datetime

def _rescue_date(s):
    parts = re.findall(r'\d+', str(s))
    if len(parts) != 3:
        return pd.NaT                       # '11/0503', '8anos/e/3/m', '4/anos'
    d, m, y = parts
    d, m = int(d), int(m)                   # '010' -> 10
    if not (1 <= d <= 31 and 1 <= m <= 12):
        return pd.NaT                       # '229/29/00'
    if len(y) == 3 and y.startswith('0'):
        y = y[1:]                          # '096' -> '96'
    elif len(y) not in (2, 4):
        return pd.NaT                       # '996', '200' stay ambiguous
    fmt = '%d/%m/%Y' if len(y) == 4 else '%d/%m/%y'
    return pd.to_datetime(f'{d}/{m}/{y}', format=fmt, errors='coerce')

def parse_dates(col, fmts=('%d/%m/%Y', '%d/%m/%y'), rescue=True):
    out = pd.Series(pd.NaT, index=col.index, dtype='datetime64[ns]')

    is_ts  = col.map(lambda v: isinstance(v, (pd.Timestamp, datetime.datetime, datetime.date)))
    is_num = col.map(lambda v: pd.api.types.is_number(v) and not isinstance(v, bool) and not pd.isna(v))
    is_str = col.map(lambda v: isinstance(v, str))

    out[is_ts] = pd.to_datetime(col[is_ts], errors='coerce')
    out[is_num] = pd.to_datetime(col[is_num].astype(float), unit='D',
                                 origin='1899-12-30', errors='coerce')

    s = col[is_str].str.strip()
    parsed = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')
    for f in fmts:
        todo = parsed.isna()
        parsed[todo] = pd.to_datetime(s[todo], format=f, errors='coerce')

    if rescue:
        todo = parsed.isna() & (s != '')
        parsed[todo] = pd.to_datetime(s[todo].apply(_rescue_date), errors='coerce')

    out[is_str] = parsed
    return out

def check_date_format(col, n_show=15):
    """Classifies how each raw value was written. Run it on the RAW column, e.g. df['DN']."""
    def kind(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return 'missing'
        if isinstance(v, (pd.Timestamp, datetime.datetime, datetime.date)):
            return 'real date cell'
        if pd.api.types.is_number(v) and not isinstance(v, bool):
            return 'number (Excel serial?)'
        s = str(v).strip()
        for pat, fmt, label in [(r'\d{1,2}/\d{1,2}/\d{4}', '%d/%m/%Y', 'dd/mm/yyyy'),
                                (r'\d{1,2}/\d{1,2}/\d{2}',  '%d/%m/%y',  'dd/mm/yy')]:
            if re.fullmatch(pat, s):
                ok = pd.notna(pd.to_datetime(s, format=fmt, errors='coerce'))
                return label if ok else 'right shape, impossible date (e.g. 31/02)'
        return 'malformed text'

    kinds = col.map(kind)
    print(f"{col.name}: how the values were written")
    print(kinds.value_counts().to_string())

    bad = kinds.isin(['malformed text', 'right shape, impossible date (e.g. 31/02)'])
    if bad.any():
        print(f"\nExamples of the {bad.sum()} badly written values:")
        print(col[bad].astype(str).value_counts().head(n_show).to_string())
    return kinds

def get_variable_histogram(df, col, bins=30):
    if col not in df.columns:
        print(f"{col} not in dataframe, skipping")
        return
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
    if col not in df.columns:
        print(f"{col} not in dataframe, skipping")
        return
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
    if col not in df.columns:
        print(f"{col} not in dataframe, skipping")
        return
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



def build_scatter_plot(dataset, target_x, target_y,  title, hue=None,  color=None):

    fig, ax = plt.subplots(figsize=(7,5))

    if hue is None:
        sns.scatterplot(x=target_x, y=target_y, data=dataset, color=color,ax=ax)

    else:
        sns.scatterplot(x=target_x, y=target_y, data=dataset, hue=hue, ax=ax)

    ax.set_title(title)

    plt.tight_layout()
    plt.show()

    return ax



def cramers_v(x, y):
    contingency_table = pd.crosstab(x, y)
    chi2_statistic, _, _, _ = chi2_contingency(contingency_table)
    
    n = contingency_table.sum().sum()
    phi2 = chi2_statistic / n
    r, k = contingency_table.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    k_corr = k - (k - 1) * (k - 2) / (n - 1)
    r_corr = r - (r - 1) * (r - 2) / (n - 1)
    v = np.sqrt(phi2corr / min(k_corr - 1, r_corr - 1))
    
    return v


def build_cramer_matrix(categorical_df):
    categorical_vars = categorical_df.columns

    cramers_v_matrix = pd.DataFrame(index=categorical_vars, columns=categorical_vars)

    for var1 in categorical_vars:
        for var2 in categorical_vars:
            cramers_v_matrix.loc[var1, var2] = cramers_v(categorical_df[var1], categorical_df[var2])

    return cramers_v_matrix


def build_heatmap(data, title, labelx, labely):
    plt.figure(figsize=(6, 4))
    sns.heatmap(data, annot=True, fmt='.2f', cmap='Blues')
    plt.title(title)
    plt.xlabel(labelx)
    plt.ylabel(labely)
    plt.tight_layout()
    plt.show()


def load_bmi_reference(folder='/docs'):
    """
    Merges files named <sex>_<startAge>_<endAge>.xlsx (e.g. girls_0_2.xlsx, boys_2_19.xlsx)
    into one long table with columns Sex, Month, L, M, S, P01 ... P999.
    """
    frames = []
    for path in Path(folder).glob('*_*_*.xlsx'):
        m = re.fullmatch(r'(girls|boys)_(\d+)_(\d+)', path.stem)
        if not m:
            continue
        sex = 'F' if m.group(1) == 'girls' else 'M'
        start_age = int(m.group(2))
        df = pd.read_excel(path)
        df.insert(0, 'Sex', sex)
        df['_start'] = start_age                      # used to resolve overlaps
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No girls_*/boys_* files found in {folder}")

    ref = pd.concat(frames, ignore_index=True)

    # Month 24 appears in the 0-2 and 2-5 files. Keep the one from the file that
    # starts later (standing height from age 2), not the lying-length one.
    ref = (ref.sort_values(['Sex', 'Month', '_start'])
              .drop_duplicates(['Sex', 'Month'], keep='last')
              .drop(columns='_start')
              .reset_index(drop=True))

    # sanity checks
    assert ref.isna().sum().sum() == 0, "missing values in the reference tables"
    for sex, g in ref.groupby('Sex'):
        gaps = g['Month'].diff().dropna()
        assert (gaps == 1).all(), f"{sex}: months are not consecutive"
        print(f"{sex}: months {g['Month'].min()}-{g['Month'].max()}, {len(g)} rows")

    return ref



def metrics(y_true, y_pred, prob):
    return {
        "accuracy": accuracy_score(y_true,y_pred),
        "sensibilidade": recall_score(y_true,y_pred),
        "especificidade": recall_score(y_true,y_pred, pos_label=0),
        "precisão": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true,prob)
    }