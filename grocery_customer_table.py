"""
Building a customer table from grocery orders
Christine Kolanda
Term project, DAAN 545 Data Mining, Penn State World Campus, Fall 2026

Data: the public Instacart online grocery dataset (orders.csv,
order_products__prior.csv, products.csv, aisles.csv, departments.csv).
The data files are not included here. Download them from the public source
and put them in the same folder as this script.

What this script does:
Turns millions of order lines into one row per customer, ready for
clustering. Each customer gets:
  - Num_Orders: how many orders they placed
  - Ave_Items_Order: average items per order
  - Reorder_Share: share of items that were reorders
  - one column per department: share of their items from that department
The result is saved as customer_table.csv.

How to run:
  pip install pandas
  python grocery_customer_table.py
"""

import pandas as pd


# ---------------------------------------------------------------
# 1. Load the tables
# ---------------------------------------------------------------

orders = pd.read_csv('orders.csv')
order_products = pd.read_csv('order_products__prior.csv')
products = pd.read_csv('products.csv')
aisles = pd.read_csv('aisles.csv')
departments = pd.read_csv('departments.csv')

# Print the first 5 rows of each table
print(orders.head())
print(order_products.head())
print(products.head())
print(aisles.head())
print(departments.head())


# ---------------------------------------------------------------
# 2. Orders per customer
# ---------------------------------------------------------------

# Keep only prior orders so the counts match the order_products_prior file
prior = orders[orders['eval_set'] == 'prior']
print(prior.head())

# Count the number of orders for each customer
num_orders = prior.groupby('user_id')['order_id'].count()
print(num_orders.head())

# Merge on order_id so every item is tied to the customer's order it came from
order_products_prior = order_products.merge(prior, on='order_id')
print(order_products_prior.head())
print(len(order_products), len(order_products_prior))  # check the number of rows is the same


# ---------------------------------------------------------------
# 3. Basket size and reorders
# ---------------------------------------------------------------

# Basket size (items in each order)
basket = order_products_prior.groupby('order_id')['product_id'].count()
print(basket.head())

# Total items per customer
basket_by_customer = order_products_prior.groupby('user_id')['order_id'].count()
print(basket_by_customer.head())

# Average basket size = total items / number of orders
avg_basket = basket_by_customer / num_orders
print(avg_basket.head())

# Share of reordered items per customer
reorder_share = order_products_prior.groupby('user_id')['reordered'].mean()
print(reorder_share.head())


# ---------------------------------------------------------------
# 4. Department mix
# ---------------------------------------------------------------

# Merge to get each product's department
items_dept = order_products_prior.merge(products[['product_id', 'department_id']], on='product_id')
print(items_dept.head())
print(len(order_products), len(items_dept))  # check the number of rows is the same

# Items per department per customer
dept_counts = items_dept.groupby(['user_id', 'department_id'])['product_id'].count()
print(dept_counts.head())

# Share of each customer's items that came from each department
dept_share = pd.crosstab(items_dept['user_id'], items_dept['department_id'], normalize='index')
print(dept_share.head())


# ---------------------------------------------------------------
# 5. Build and save the customer table
# ---------------------------------------------------------------

customer_table = pd.concat([num_orders, avg_basket, reorder_share, dept_share], axis=1)
print(customer_table.head())

# Relabel the columns with department names
dept_names = dict(zip(departments['department_id'], departments['department']))
customer_table.columns = (['Num_Orders', 'Ave_Items_Order', 'Reorder_Share'] +
                          [dept_names[c].replace(' ', '_') for c in customer_table.columns[3:]])
print(customer_table.head())

print(customer_table.shape)
customer_table.to_csv('customer_table.csv')
print(customer_table.isna().sum().sum())  # check for any missing values

# Items sold by department
print(items_dept['department_id'].map(dept_names).value_counts())
