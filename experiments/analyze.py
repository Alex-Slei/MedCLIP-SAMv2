"""
Analyze the prompt sensitivity experiments.
Reads the per-image scores and writes summary tables to results/analysis/.

Run from the repo's main folder:
    python experiments/analyze.py
"""
import os
import pandas as pd

RESULTS = 'results'
OUT = os.path.join(RESULTS, 'analysis')
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 0. Load: one table with every score + the prompt's word and template
# ---------------------------------------------------------------

val = pd.read_csv('results/val_scores.csv')
test = pd.read_csv('results/test_scores.csv')
prompts = pd.read_csv('experiments/prompt_library.csv')


val["split"] = "val"
test["split"] = "test"

scores = pd.concat([val, test], ignore_index=True)
scores = scores.merge(prompts[['prompt_id', 'batch', 'target_term', 'prompt']], on='prompt_id')
for col in ['DSC', 'NSD', 'IoU']:
    scores[col] = scores[col] * 100
print(scores['split'].value_counts())
print(scores.head())

# ---------------------------------------------------------------
# 1. Per prompt: mean DSC / NSD / IoU and number of misses (DSC == 0)
# ---------------------------------------------------------------
groups = scores.groupby(['split', 'prompt_id', 'batch', 'target_term', 'prompt'])
per_prompt = groups.agg(
    DSC = ('DSC', 'mean'),
    DSC_std = ('DSC', 'std'),
    NSD = ('NSD', 'mean'),
    IoU = ('IoU', 'mean'),
    misses = ('DSC', lambda x: (x == 0).sum())
).reset_index()

per_prompt = per_prompt.round(2)
per_prompt.to_csv(os.path.join(OUT, 'prompt_summary.csv'), index=False)

test_view = per_prompt[per_prompt['split'] == 'test'].sort_values('DSC', ascending=False)
print(test_view[['prompt_id', 'prompt', 'DSC', 'misses']].head(5))   # best 5
print(test_view[['prompt_id', 'prompt', 'DSC', 'misses']].tail(5))   # worst 5

# ---------------------------------------------------------------
# 2. By word: average over the 9 templates
# ---------------------------------------------------------------
word_group = scores.groupby(['split', 'target_term'])
by_word = word_group.agg(
    DSC = ('DSC', 'mean'),
    DSC_std = ('DSC', 'std'),
    NSD = ('NSD', 'mean'),
    IoU = ('IoU', 'mean'),
    misses = ('DSC', lambda x: (x == 0).sum()/9)
).reset_index()

by_word = by_word.round(2)
by_word.to_csv(os.path.join(OUT, 'by_word.csv'), index=False)
print(by_word[by_word['split'] == 'test'].sort_values('DSC', ascending=False))
# ---------------------------------------------------------------
# 3. By template: average over the 9 words
# ---------------------------------------------------------------
template_group = scores.groupby(['split', 'batch'])
by_template = template_group.agg(
    DSC = ('DSC', 'mean'),
    DSC_std = ('DSC', 'std'),
    NSD = ('NSD', 'mean'),
    IoU = ('IoU', 'mean'),
    misses = ('DSC', lambda x: (x == 0).sum()/9)
).reset_index()

by_template = by_template.round(2)
by_template.to_csv(os.path.join(OUT, 'by_template.csv'), index=False)
print(by_template[by_template['split'] == 'test'].sort_values('DSC', ascending=False))
# ---------------------------------------------------------------
# 4. Grid: words x templates, test DSC (for the heatmap)
# ---------------------------------------------------------------
test_prompts = per_prompt[per_prompt['split'] == 'test']
grid = test_prompts.pivot(index='target_term', columns='batch', values='DSC')

# sort the words from best to worst (by each row's average)
grid = grid.loc[grid.mean(axis=1).sort_values(ascending=False).index]

grid = grid.round(1)
grid.to_csv(os.path.join(OUT, 'grid_test.csv'))
print(grid)

# ---------------------------------------------------------------
# 5. Paired comparisons
# ---------------------------------------------------------------
pairs = [
    # (what changes,                      template before, template after)
    ("add 'in an image'",                  'A', 'C'),
    ("add 'ultrasound' (phrase)",          'C', 'D'),
    ("add 'ultrasound' (sentence)",        'E', 'F'),
    ("'ultrasound' -> 'sonographic'",      'F', 'H'),
    ("word order (short)",                 'A', 'B'),
    ("word order (ultrasound sentence)",   'F', 'G'),
    ("phrase -> full sentence",            'B', 'E'),
]

rows = []
for split in ['val', 'test']:
    g = per_prompt[per_prompt['split'] == split].pivot(index='target_term', columns='batch', values='DSC')

    # template pairs: compare two columns, one difference per word (9 words)
    for name, before, after in pairs:
        diff = g[after] - g[before]
        rows.append({'split': split, 'change': name, 'from': before, 'to': after,
                     'mean_change': diff.mean(),
                     'n_better': (diff > 0).sum(),
                     'n_worse': (diff < 0).sum()})

    # spelling: compare two rows, one difference per template (9 templates)
    diff = g.loc['tumour'] - g.loc['tumor']
    rows.append({'split': split, 'change': "'tumor' -> 'tumour'", 'from': 'tumor', 'to': 'tumour',
                 'mean_change': diff.mean(),
                 'n_better': (diff > 0).sum(),
                 'n_worse': (diff < 0).sum()})

pairs_table = pd.DataFrame(rows).round(2)
pairs_table.to_csv(os.path.join(OUT, 'pairs.csv'), index=False)
print(pairs_table[pairs_table['split'] == 'test'])
print(pairs_table[pairs_table['split'] == 'val'])

# ---------------------------------------------------------------
# 6. Sensitivity: spread across prompts, and per image
# ---------------------------------------------------------------
# 6a. Across prompts: how far apart are the 81 prompt averages?
rows = []
for split in ['val', 'test']:
    p = per_prompt[per_prompt['split'] == split]
    best = p.loc[p['DSC'].idxmax()]
    worst = p.loc[p['DSC'].idxmin()]
    rows.append({'split': split,
                 'mean_DSC': p['DSC'].mean(),
                 'std_across_prompts': p['DSC'].std(),
                 'best_prompt': best['prompt_id'], 'best_DSC': best['DSC'],
                 'worst_prompt': worst['prompt_id'], 'worst_DSC': worst['DSC'],
                 'range': best['DSC'] - worst['DSC'],
                 'fewest_misses': p['misses'].min(), 'most_misses': p['misses'].max()})
sensitivity = pd.DataFrame(rows).round(2)
sensitivity.to_csv(os.path.join(OUT, 'sensitivity.csv'), index=False)
print(sensitivity.T)

# 6b. Per image: how much does ONE image's score move across the 81 prompts?
per_image = scores.groupby(['split', 'Name']).agg(
    mean_DSC=('DSC', 'mean'),
    std_DSC=('DSC', 'std'),
    min_DSC=('DSC', 'min'),
    max_DSC=('DSC', 'max'),
    n_missed=('DSC', lambda x: (x == 0).sum()),   # out of 81 prompts
).reset_index()
per_image['range'] = per_image['max_DSC'] - per_image['min_DSC']
per_image = per_image.round(2)
per_image.to_csv(os.path.join(OUT, 'per_image.csv'), index=False)

n_prompts = scores['prompt_id'].nunique()
for split in ['val', 'test']:
    im = per_image[per_image['split'] == split]
    print(f"\n{split}: {len(im)} images")
    print(f"  average per-image std of DSC across prompts: {im['std_DSC'].mean():.1f}")
    print(f"  never missed by any prompt:  {(im['n_missed'] == 0).sum()}")
    print(f"  missed by every prompt:      {(im['n_missed'] == n_prompts).sum()}")
    print(f"  missed by some prompts only: {((im['n_missed'] > 0) & (im['n_missed'] < n_prompts)).sum()}")

# ---------------------------------------------------------------
# 7. Best prompt: choose on val, report on test vs. baseline
# ---------------------------------------------------------------
from scipy.stats import wilcoxon

val_p = per_prompt[per_prompt['split'] == 'val'].set_index('prompt_id')
test_p = per_prompt[per_prompt['split'] == 'test'].set_index('prompt_id')

best_id = val_p['DSC'].idxmax()                      # chosen using validation ONLY
test_rank = (test_p['DSC'] > test_p.loc[best_id, 'DSC']).sum() + 1

baseline = pd.read_csv(os.path.join(RESULTS, 'baseline_test_scores.csv'))
for col in ['DSC', 'NSD', 'IoU']:
    baseline[col] = baseline[col] * 100

def test_row(method, pid):
    r = test_p.loc[pid]
    return {'method': method, 'prompt': r['prompt'],
            'val_DSC': val_p.loc[pid, 'DSC'], 'test_DSC': r['DSC'],
            'test_NSD': r['NSD'], 'test_IoU': r['IoU'], 'test_misses': r['misses']}

comparison = pd.DataFrame([
    {'method': "Baseline: authors' per-image prompts", 'prompt': '(one per image, includes diagnosis)',
     'val_DSC': None, 'test_DSC': baseline['DSC'].mean(), 'test_NSD': baseline['NSD'].mean(),
     'test_IoU': baseline['IoU'].mean(), 'test_misses': (baseline['DSC'] == 0).sum()},
    test_row('Best prompt chosen on validation', best_id),
    test_row("A01 'breast tumor' (paper's P0)", 'A01'),
    {'method': 'Average of all 81 prompts', 'prompt': '',
     'val_DSC': val_p['DSC'].mean(), 'test_DSC': test_p['DSC'].mean(), 'test_NSD': test_p['NSD'].mean(),
     'test_IoU': test_p['IoU'].mean(), 'test_misses': test_p['misses'].mean()},
    test_row('Worst prompt on test', test_p['DSC'].idxmin()),
]).round(2)
comparison.to_csv(os.path.join(OUT, 'best_prompt.csv'), index=False)

print(f"\nBest prompt on validation: {best_id} ({val_p.loc[best_id, 'prompt']})")
print(f"Its rank on test: {test_rank} of {len(test_p)}")
print(comparison[['method', 'val_DSC', 'test_DSC', 'test_NSD', 'test_IoU', 'test_misses']].to_string(index=False))

# Are the differences real? Wilcoxon signed-rank test (paired: same 113 images)
best_imgs = scores[(scores['split'] == 'test') & (scores['prompt_id'] == best_id)][['Name', 'DSC']]
for name, other in [('baseline', baseline[['Name', 'DSC']]),
                    ('A01', scores[(scores['split'] == 'test') & (scores['prompt_id'] == 'A01')][['Name', 'DSC']])]:
    paired = best_imgs.merge(other, on='Name', suffixes=('_best', '_other'))
    stat, p_value = wilcoxon(paired['DSC_best'], paired['DSC_other'])
    print(f"Best ({best_id}) vs {name}: {len(paired)} paired images, "
          f"mean difference {(paired['DSC_best'] - paired['DSC_other']).mean():+.1f} DSC, p = {p_value:.4f}")