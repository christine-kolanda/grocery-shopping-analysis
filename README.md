# Finding which grocery products sell together to target promotions

**Christine Kolanda** · Term project, DAAN 545 Data Mining, Penn State World Campus, Fall 2026

## At a glance

- **Question:** How can an online grocer use its own order data to aim promotions at the right shoppers, and how far can those findings be trusted?
- **What I did:** Analyzed about 3.4 million Instacart orders two ways: which products are bought together, and how different groups of customers shop.
- **Result:** Produce, especially bananas, connects the two. All 6 strong product pairs included bananas, and customers fell into five overlapping groups.
- **Recommendation:** Aim offers by customer group (produce bundles for produce-heavy shoppers, auto-order lists for frequent repeat shoppers, "spend a little more and save" offers for small baskets), and test each one with an A/B test before rolling it out.

## The data

The public [Instacart Online Grocery Basket Analysis](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset) dataset on Kaggle (Yasser H, 2021): about 3.4 million orders from more than 200,000 customers, in five files (`orders.csv`, `order_products__prior.csv`, `products.csv`, `aisles.csv`, `departments.csv`). Merged, it comes to 32.4 million item rows.

The data files are not included in this repository. Download them from Kaggle.

## What's in this repository

| File | What it does |
| --- | --- |
| `grocery_market_basket.py` | Merges and cleans the data, summarizes it with charts, and finds products bought together with Apriori and FP-Growth, then compares the two methods |
| `grocery_customer_table.py` | Turns the item rows into one row per customer (206,209 customers): orders, basket size, reorder share and department mix. Saves `customer_table.csv` |
| `MidReport2_Customers.knwf` | KNIME workflow that groups customers with K-Means (5 groups), checks the groups with DBSCAN, PCA, t-SNE and outlier detection, and includes my charts |

## Approach

1. **Products bought together:** a sample of 50,000 orders, limited to the top 100 products, turned into a yes/no table of orders by products. Apriori and FP-Growth found the same 69 item groups at 2% support. FP-Growth was faster and used far less memory.
2. **Customer groups:** one row per customer, then K-Means on a 10,000-customer sample, checked with DBSCAN, PCA and outlier detection.

## Results

- The strongest pair was Bag of Organic Bananas and Organic Hass Avocado: together in about 2.7% of orders, with a lift of 1.825 (almost twice as often as chance).
- Five customer groups: pantry and freezer shoppers, produce-heavy shoppers, frequent repeat shoppers, beverage and snack shoppers, and household and personal care shoppers.
- The groups blend into each other, so they're tendencies rather than hard categories. The "outliers" were mostly the heaviest shoppers, likely the most valuable customers, not errors.

## What this can't tell us

The data has no prices, quantities or customer demographics, so it can't show whether an offer would make money. The rules come from the top 100 products in a sample, the customer groups from a 4.85% sample, and the groups overlap. These findings point to what's worth testing; they don't prove an offer will work.

## How to run it

```
pip install pandas matplotlib mlxtend
python grocery_market_basket.py
python grocery_customer_table.py
```

Put the five Kaggle files in the same folder as the scripts. For the KNIME workflow, import `MidReport2_Customers.knwf` into KNIME, then copy the `customer_table.csv` made by the second script into the workflow's `data` folder.

**Tools:** Python (pandas, mlxtend, matplotlib), KNIME
