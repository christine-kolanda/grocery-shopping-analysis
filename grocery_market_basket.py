"""
Finding which grocery products sell together
Christine Kolanda
Term project, DAAN 545 Data Mining, Penn State World Campus, Fall 2026

Data: the public Instacart online grocery dataset (orders.csv,
order_products__prior.csv, products.csv, aisles.csv, departments.csv).
The data files are not included here. Download them from the public source
and put them in the same folder as this script.

What this script does:
  1. Loads and merges the five tables into one table of items ordered
  2. Checks for missing values and adds a few helper columns
  3. Summarizes the data and saves four charts
  4. Normalizes key columns and checks for outliers
  5. Builds a sample of orders and finds products bought together
     (Apriori and FP-Growth)
  6. Compares the two methods on results, speed and memory

How to run:
  pip install pandas matplotlib mlxtend
  python grocery_market_basket.py
"""

import time
import tracemalloc

import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)


# ---------------------------------------------------------------
# 1. Load and merge the tables
# ---------------------------------------------------------------

orders = pd.read_csv('orders.csv')
order_products = pd.read_csv('order_products__prior.csv')
products = pd.read_csv('products.csv')
aisles = pd.read_csv('aisles.csv')
departments = pd.read_csv('departments.csv')

print("orders:", orders.shape)
print("order_products:", order_products.shape)
print("products:", products.shape)
print("aisles:", aisles.shape)
print("departments:", departments.shape)
print(orders.head())
print(order_products.head())

merged = order_products.merge(orders, on='order_id', how='inner')
merged = merged.merge(products, on='product_id', how='left')

print("merged with products:", merged.shape)
print(merged.head())

merged = merged.merge(aisles, on='aisle_id', how='left')
merged = merged.merge(departments, on='department_id', how='left')

print("merged with aisles + departments:", merged.shape)
print(merged.head())


# ---------------------------------------------------------------
# 2. Missing values and helper columns
# ---------------------------------------------------------------

missing_counts = merged.isna().sum()
missing_pct = (merged.isna().sum() / len(merged)) * 100

missing_summary = pd.DataFrame({
    'missing_count': missing_counts,
    'missing_pct': missing_pct.round(2)
})

print(missing_summary[missing_summary['missing_count'] > 0])

# A blank days_since_prior_order means it was the customer's first order
merged['is_first_order'] = merged['days_since_prior_order'].isna().astype(int)
print(merged['is_first_order'].value_counts())


# ---------------------------------------------------------------
# 3. Summaries and charts
# ---------------------------------------------------------------

# Meaningful numeric variables
print(merged[['add_to_cart_order', 'order_dow', 'order_hour_of_day',
              'days_since_prior_order', 'order_number']].describe())

# Binary variables — proportions are more meaningful than mean/std here
print("\nreordered rate:", merged['reordered'].mean())
print("is_first_order rate:", merged['is_first_order'].mean())

merged['long_gap_flag'] = (merged['days_since_prior_order'] >= 30).astype(int)
print(merged['long_gap_flag'].value_counts())

# Categorical — frequency counts
print("\nTop 10 departments by order volume:")
print(merged['department'].value_counts().head(10))

print("\nTop 15 aisles by order volume:")
print(merged['aisle'].value_counts().head(15))

print("\nTop 15 products by order volume:")
print(merged['product_name'].value_counts().head(15))

# Orders by hour of day
plt.figure(figsize=(10, 5))
merged['order_hour_of_day'].hist(bins=24)
plt.title('Orders by Hour of Day')
plt.xlabel('Hour (0-23)')
plt.ylabel('Number of Orders')
plt.savefig('order_hour_histogram.png', dpi=150, bbox_inches='tight')
plt.show()

print("Skew of order hour:", merged['order_hour_of_day'].skew())

# Days since prior order
plt.figure(figsize=(10, 5))
merged['days_since_prior_order'].hist(bins=30)
plt.title('Days Since Prior Order')
plt.xlabel('Days')
plt.ylabel('Number of Orders')
plt.savefig('days_since_prior_histogram.png', dpi=150, bbox_inches='tight')
plt.show()

# Top departments
plt.figure(figsize=(10, 6))
merged['department'].value_counts().head(10).plot(kind='barh')
plt.title('Top 10 Departments by Order Volume')
plt.xlabel('Number of Items Ordered')
plt.gca().invert_yaxis()
plt.savefig('top_departments_bar.png', dpi=150, bbox_inches='tight')
plt.show()

# Orders by day of week
print(merged['order_dow'].value_counts().sort_index())
plt.figure(figsize=(10, 5))
merged['order_dow'].value_counts().sort_index().plot(kind='bar')
plt.title('Orders by Day of Week (0-6, exact day mapping not officially documented)')
plt.xlabel('Day Code (0-6)')
plt.ylabel('Number of Orders')
plt.savefig('order_dow_bar.png', dpi=300, bbox_inches='tight')
plt.show()

# Number of different products in each department
print(merged.groupby('department')['product_name'].nunique().sort_values(ascending=False))

# A closer look at produce
produce_only = merged[merged['department'] == 'produce']

print("Top aisles within produce:")
print(produce_only['aisle'].value_counts())

# Organic vs non-organic within produce (simple text search)
produce_only_copy = produce_only.copy()
produce_only_copy['is_organic'] = produce_only_copy['product_name'].str.contains(
    'Organic', case=False, na=False)

print("\nOrganic vs non-organic share within produce:")
print(produce_only_copy['is_organic'].value_counts(normalize=True) * 100)


# ---------------------------------------------------------------
# 4. Normalizing and checking for outliers
# ---------------------------------------------------------------

# Min-max normalize a few key numeric columns to 0-1 range
for col in ['order_hour_of_day', 'days_since_prior_order', 'add_to_cart_order']:
    min_val = merged[col].min()
    max_val = merged[col].max()
    merged[col + '_norm'] = (merged[col] - min_val) / (max_val - min_val)

print(merged[['order_hour_of_day', 'order_hour_of_day_norm',
              'days_since_prior_order', 'days_since_prior_order_norm',
              'add_to_cart_order', 'add_to_cart_order_norm']].head())

# IQR check on how far down the cart an item was added
Q1 = merged['add_to_cart_order'].quantile(0.25)
Q3 = merged['add_to_cart_order'].quantile(0.75)
IQR = Q3 - Q1
upper_fence = Q3 + 1.5 * IQR

outlier_count = (merged['add_to_cart_order'] > upper_fence).sum()
outlier_pct = (outlier_count / len(merged)) * 100

print(f"Q1: {Q1}, Q3: {Q3}, IQR: {IQR}, upper fence: {upper_fence}")
print(f"Rows above fence: {outlier_count} ({outlier_pct:.2f}%)")


# ---------------------------------------------------------------
# 5. Products bought together
# ---------------------------------------------------------------

# Sample 50,000 orders and keep the 100 most-ordered products
top_100_products = merged['product_name'].value_counts().head(100).index.tolist()
sample_order_ids = merged['order_id'].drop_duplicates().sample(n=50000, random_state=42)
sample_data = merged[
    merged['order_id'].isin(sample_order_ids) &
    merged['product_name'].isin(top_100_products)
]

print("Sample data shape:", sample_data.shape)
print("Unique orders in sample:", sample_data['order_id'].nunique())
print("Unique products in sample:", sample_data['product_name'].nunique())

# One row per order, one column per product, True if it was in the basket
basket = pd.crosstab(sample_data['order_id'], sample_data['product_name'])
basket = basket.astype(bool)

print("\nTransaction matrix shape:", basket.shape)
print(basket.head())

# Apriori
frequent_itemsets = apriori(basket, min_support=0.02, use_colnames=True)
print("Number of frequent itemsets found:", len(frequent_itemsets))
print(frequent_itemsets.sort_values('support', ascending=False).head(10))

rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
print("\nNumber of rules found:", len(rules))
print(rules.sort_values('lift', ascending=False)[
    ['antecedents', 'consequents', 'support', 'confidence', 'lift']
])

# How the number of itemsets and rules changes with the support level
for support_level in [0.01, 0.02, 0.05, 0.1]:
    itemsets = apriori(basket, min_support=support_level, use_colnames=True)
    rules_test = association_rules(itemsets, metric="lift", min_threshold=1.0)
    print(f"min_support={support_level}: {len(itemsets)} itemsets, {len(rules_test)} rules")

# FP-Growth
fp_itemsets = fpgrowth(basket, min_support=0.02, use_colnames=True)
print("FP-Growth itemsets found:", len(fp_itemsets))
print(fp_itemsets.sort_values('support', ascending=False).head(10))


# ---------------------------------------------------------------
# 6. Comparing Apriori and FP-Growth
# ---------------------------------------------------------------

apriori_sorted = frequent_itemsets.sort_values('support', ascending=False).reset_index(drop=True)
fpgrowth_sorted = fp_itemsets.sort_values('support', ascending=False).reset_index(drop=True)

print("Apriori itemsets:", len(apriori_sorted))
print("FP-Growth itemsets:", len(fpgrowth_sorted))

# Do the support values match once both are sorted the same way?
print("Support values identical:",
      (apriori_sorted['support'].values == fpgrowth_sorted['support'].values).all())

# Do they contain the exact same itemsets (order-independent)?
apriori_sets = set(apriori_sorted['itemsets'].apply(frozenset))
fpgrowth_sets = set(fpgrowth_sorted['itemsets'].apply(frozenset))
print("Same itemsets found:", apriori_sets == fpgrowth_sets)

# Time both to show the real performance difference
start = time.time()
apriori(basket, min_support=0.02, use_colnames=True)
apriori_time = time.time() - start

start = time.time()
fpgrowth(basket, min_support=0.02, use_colnames=True)
fpgrowth_time = time.time() - start

print(f"\nApriori time: {apriori_time:.4f}s")
print(f"FP-Growth time: {fpgrowth_time:.4f}s")

# Memory used by each
tracemalloc.start()
apriori(basket, min_support=0.02, use_colnames=True)
apriori_current, apriori_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()

tracemalloc.start()
fpgrowth(basket, min_support=0.02, use_colnames=True)
fpgrowth_current, fpgrowth_peak = tracemalloc.get_traced_memory()
tracemalloc.stop()

print(f"Apriori peak memory: {apriori_peak / 1024:.2f} KB")
print(f"FP-Growth peak memory: {fpgrowth_peak / 1024:.2f} KB")
